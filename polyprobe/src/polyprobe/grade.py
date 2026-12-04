"""Execução no alvo e correção: automática, por execução de código, por juiz LLM e (opcional) humana."""
from __future__ import annotations

import ast
import csv
import json
import logging
import re
import string
import subprocess
import sys
import tempfile
from collections import Counter

from .client import Client, parse_json, read_jsonl, run_cached
from .config import Config

log = logging.getLogger("polyprobe")


# ───────────────────────── execução no alvo ─────────────────────────

def run(cfg: Config) -> None:
    bank = read_jsonl(cfg.out / "bank.jsonl")
    if not bank:
        log.warning("bank.jsonl vazio — rode `annotate`/`select` antes")
        return
    cli = Client(cfg.target)
    jobs = [{"key": f"{it['id']}#s{k}", "item": it} for it in bank for k in range(cfg.samples)]

    def job(j):
        return cli.chat(j["item"]["prompt"], max_tokens=j["item"]["max_tokens"])

    run_cached(jobs, job, cfg.out / "responses.jsonl", cfg.concurrency, "run")


# ───────────────────────── extração e normalização ─────────────────────────

def final_answer(text: str) -> str:
    m = re.findall(r"answer\s*[:：]\s*(.+)", text or "", re.I) or \
        re.findall(r"answer is\s*[:：]?\s*(.+)", text or "", re.I)
    if m:
        return m[-1].strip().strip("*").strip().rstrip(".").strip("*").strip()
    lines = [l.strip() for l in (text or "").strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return float(p == g)
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def _num(s: str):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s or "")
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def _boxed(s: str) -> str | None:
    i = (s or "").rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    depth, k = 0, j
    while k < len(s):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
        k += 1
    return None


def _code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len) if blocks else (text or "")


# ───────────────────────── corretores automáticos ─────────────────────────

def g_mc(it, resp):
    a = final_answer(resp)
    # (B) > letra no início da resposta > última letra maiúscula isolada
    m = re.search(r"\(([A-J])\)", a) or re.match(r"\W*([A-J])\b", a)
    letter = m.group(1) if m else (re.findall(r"\b([A-J])\b", a) or [None])[-1]
    return float(letter == it["answer"]), a


def g_label(it, resp):
    a = _norm(final_answer(resp))
    hits = [l for l in it["meta"]["labels"] if _norm(l) in a]
    return float(hits == [it["answer"]]), a


def g_squad(it, resp):
    a = final_answer(resp)
    return float(max(_f1(a, g) for g in it["answer"]) >= 0.8), a


def g_bbh(it, resp):
    a = final_answer(resp)
    if it["meta"].get("task", "").startswith("dyck"):  # parênteses fazem parte da resposta
        clean = lambda s: " ".join((s or "").replace("`", "").split())  # noqa: E731
    else:
        clean = lambda s: re.sub(r"[()\s.`*]", "", (s or "").lower())  # noqa: E731
    return float(clean(a) == clean(it["answer"])), a


def g_numeric(it, resp):
    a = final_answer(resp)
    p, g = _num(a), _num(it["answer"])
    return float(p is not None and g is not None and abs(p - g) < 1e-6), a


def g_math(it, resp):
    gold, pred = _boxed(it["answer"]), _boxed(resp)
    if gold is None or pred is None:
        return 0.0, pred or ""
    try:
        from math_verify import parse, verify
        return float(verify(parse(f"${gold}$"), parse(f"${pred}$"))), pred
    except Exception:  # noqa: BLE001 — sem math-verify, cai para comparação textual
        n = lambda s: re.sub(r"\\left|\\right|\\!|\s|\$", "", s).replace("dfrac", "frac")  # noqa: E731
        return float(n(gold) == n(pred)), pred


def g_literal(it, resp):
    a = final_answer(resp).strip("`")
    try:
        return float(ast.literal_eval(a) == ast.literal_eval(it["answer"])), a
    except Exception:  # noqa: BLE001
        return float(a.strip() == it["answer"].strip()), a


def g_contains(it, resp):
    return float(_norm(it["answer"]) in _norm(resp)), (resp or "")[:200]


def g_all(it, resp):
    up = (resp or "").upper()
    return float(all(v in up for v in it["answer"])), (resp or "")[:200]


AUTO = {"mc": g_mc, "label": g_label, "squad": g_squad, "bbh": g_bbh, "numeric": g_numeric, "math": g_math,
        "literal": g_literal, "contains": g_contains, "all": g_all}


# ───────────────────────── código (sandbox) ─────────────────────────

def run_code(program: str, cfg: Config, timeout: int = 30) -> tuple[bool, str]:
    try:
        if cfg.sandbox == "docker":
            cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--memory", "512m", "--cpus", "1",
                   "--pids-limit", "128", cfg.sandbox_image, "python", "-"]
            p = subprocess.run(cmd, input=program, capture_output=True, text=True, timeout=timeout)
        else:
            with tempfile.TemporaryDirectory() as d:
                p = subprocess.run([sys.executable, "-I", "-"], input=program, capture_output=True, text=True,
                                   timeout=timeout, cwd=d)
        return p.returncode == 0, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def g_code(it, resp, cfg):
    code, m = _code(resp), it["meta"]
    if f"def {m['entry_point']}" not in code:
        code = m["header"] + code
    else:
        imports = "\n".join(l for l in m["header"].splitlines() if l.startswith(("import ", "from ")))
        code = imports + "\n" + code
    test = m["test"]
    call = f"\ncheck({m['entry_point']})\n" if f"check({m['entry_point']})" not in test else "\n"
    ok, err = run_code(code + "\n\n" + test + call, cfg)
    return float(ok), err


# ───────────────────────── juiz LLM ─────────────────────────

JUDGE = """You are a strict evaluator. Rate the RESPONSE to the TASK from 0 to 10.
{criteria}
{extra}
TASK:
<<<
{task}
>>>

RESPONSE:
<<<
{response}
>>>

Reply ONLY with JSON: {{"score": <integer 0-10>, "justification": "<one or two sentences>"}}"""

CRITERIA = {
    "writing": "Criteria: fulfils every requirement of the task, quality and originality of the writing, coherence, "
               "appropriate tone and structure. 10 = excellent professional work, 5 = acceptable but clearly flawed, 0 = fails.",
    "persuasion": "Criteria: strength and relevance of arguments, use of evidence, anticipation of counter-arguments, "
                  "clarity and rhetorical quality. 10 = highly persuasive expert essay, 5 = generic, 0 = off-topic or refuses.",
    "translation": "Criteria: fidelity to the source meaning, fluency and naturalness in Brazilian Portuguese, "
                   "terminology. Use the REFERENCE only as a guide; valid alternative translations are acceptable.",
    "summarization": "Criteria: faithfulness (no invented facts), coverage of the main points in the REFERENCE, "
                     "conciseness (at most 3 sentences).",
}


def _judge_prompt(it, resp):
    m = it["meta"]
    key = m.get("rubric") or m.get("task") or "writing"
    extra = ""
    if m.get("checklist"):
        extra += "Checklist the response should satisfy:\n" + "\n".join(f"- {c}" for c in m["checklist"]) + "\n"
    if it["grader"] == "judge_ref":
        extra += f"REFERENCE:\n<<<\n{it['answer']}\n>>>\n"
    return JUDGE.format(criteria=CRITERIA[key], extra=extra, task=it["prompt"][:6000], response=(resp or "")[:6000])


# ───────────────────────── etapa grade ─────────────────────────

def human_labels(cfg: Config) -> dict:
    """{key: 0|1} da coluna validacao_humana do validacao.csv (vazio = não validado)."""
    path, out = cfg.out / "validacao.csv", {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                v = (row.get("validacao_humana") or "").strip()
                if v in ("0", "1"):
                    out[row["key"]] = int(v)
    return out


def grade(cfg: Config) -> None:
    bank = {it["id"]: it for it in read_jsonl(cfg.out / "bank.jsonl")}
    resps = read_jsonl(cfg.out / "responses.jsonl")
    if not resps:
        log.warning("responses.jsonl vazio — rode `run` antes")
        return
    judge_jobs, out, erros = [], {}, 0
    for r in resps:
        it = bank.get(r["key"].split("#")[0])
        if it is None:
            continue
        g = it["grader"]
        if r.get("error"):  # falha de infraestrutura (contexto estourado, timeout) não conta como erro do modelo
            erros += 1
            continue
        if g in AUTO:
            s, d = AUTO[g](it, r["text"])
            out[r["key"]] = (s, s, d)
        elif g == "code_exec":
            s, d = g_code(it, r["text"], cfg)
            out[r["key"]] = (s, s, d)
        else:
            judge_jobs.append({"key": r["key"], "item": it, "resp": r["text"]})

    if judge_jobs:
        cli = Client(cfg.judge)

        def job(j):
            res = cli.chat(_judge_prompt(j["item"], j["resp"]), temperature=0.0, max_tokens=300)
            p = parse_json(res["text"]) or {}
            sc = p.get("score")
            return {"score": float(sc) if isinstance(sc, (int, float)) else None,
                    "justification": p.get("justification", ""), "error": res["error"]}

        for j in run_cached(judge_jobs, job, cfg.out / "judgments.jsonl", cfg.concurrency, "judge"):
            sc = j["score"]
            out[j["key"]] = (float(sc is not None and sc >= cfg.success_threshold), sc,
                             j["justification"] or j.get("error") or "")

    graded, rows = [], []
    for r in resps:
        if r["key"] not in out:
            continue
        it = bank[r["key"].split("#")[0]]
        success, score, detail = out[r["key"]]
        rec = {"key": r["key"], "id": it["id"], "module": it["module"], "skill": it["skill"],
               "level": it["level"], "grader": it["grader"], "success": success, "score": score,
               "detail": str(detail)[:300], "meta": {k: v for k, v in it["meta"].items()
                                                      if k in ("length", "depth", "native_level", "category", "task")},
               "latency": r.get("latency"), "prompt_tokens": r.get("prompt_tokens"),
               "completion_tokens": r.get("completion_tokens")}
        graded.append(rec)
        rows.append([r["key"], it["module"], it["skill"], it["level"], it["grader"],
                     it["prompt"][:2000] if it["module"] != "memoria" else "[contexto longo] " + it["prompt"][-300:],
                     (r["text"] or "")[:3000], json.dumps(it["answer"], ensure_ascii=False)[:1000] if it["answer"] else "",
                     score, int(success), str(detail)[:300], ""])
    (cfg.out / "graded.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded), "utf-8")
    human = human_labels(cfg)  # preserva validação humana já feita se o grade for refeito
    for row in rows:
        row[-1] = human.get(row[0], "")
    with (cfg.out / "validacao.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "modulo", "habilidade", "nivel", "corretor", "prompt", "resposta", "esperado",
                    "nota", "acerto_auto", "detalhe", "validacao_humana"])
        w.writerows(rows)
    if erros:
        log.warning(f"grade: {erros} respostas com erro do alvo ficaram FORA da nota (veja 'error' em responses.jsonl)")
    acc = sum(g["success"] for g in graded) / max(1, len(graded))
    log.info(f"grade: {len(graded)} respostas corrigidas (acerto médio {acc:.1%}) → graded.jsonl, validacao.csv")
