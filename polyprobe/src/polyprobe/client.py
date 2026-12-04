"""Cliente OpenAI-compatível com retry, execução paralela e cache em JSONL (retomável)."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from .config import Endpoint

log = logging.getLogger("polyprobe")


class Client:
    def __init__(self, ep: Endpoint):
        self.ep = ep
        self.api = OpenAI(base_url=ep.base_url, api_key=ep.api_key, timeout=ep.timeout)

    def chat(self, prompt: str, system: str | None = None, max_tokens: int | None = None,
             temperature: float | None = None, retries: int = 4) -> dict:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        t0, err = time.time(), None
        for attempt in range(retries):
            try:
                r = self.api.chat.completions.create(
                    model=self.ep.model, messages=msgs,
                    max_tokens=max_tokens or self.ep.max_tokens,
                    temperature=self.ep.temperature if temperature is None else temperature,
                )
                u = r.usage
                return {"text": r.choices[0].message.content or "", "error": None,
                        "latency": round(time.time() - t0, 3),
                        "prompt_tokens": getattr(u, "prompt_tokens", None),
                        "completion_tokens": getattr(u, "completion_tokens", None)}
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                # erro de contexto estourado não adianta repetir
                if "maximum context" in str(e).lower() or "context length" in str(e).lower():
                    break
                time.sleep(2 ** attempt)
        return {"text": "", "error": err, "latency": round(time.time() - t0, 3),
                "prompt_tokens": None, "completion_tokens": None}


def parse_json(text: str) -> dict | None:
    """Extrai o primeiro objeto JSON de uma resposta de LLM."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_cached(jobs: list[dict], fn, out_path: Path, workers: int, label: str) -> list[dict]:
    """Roda fn(job)->dict em paralelo, anexando ao JSONL; pula jobs cuja 'key' já está no arquivo."""
    done = {r["key"]: r for r in read_jsonl(out_path)}
    todo = [j for j in jobs if j["key"] not in done]
    log.info(f"{label}: {len(jobs)} jobs, {len(done)} em cache, {len(todo)} a executar")
    lock = threading.Lock()
    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j for j in todo}
        for n, f in enumerate(as_completed(futs), 1):
            rec = {"key": futs[f]["key"], **f.result()}
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done[rec["key"]] = rec
            if n % 25 == 0 or n == len(todo):
                log.info(f"{label}: {n}/{len(todo)}")
    return [done[j["key"]] for j in jobs if j["key"] in done]
