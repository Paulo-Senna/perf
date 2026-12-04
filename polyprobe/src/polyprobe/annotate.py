"""Anotação de nível de demanda (0-5) no estilo ADeLe + corte estratificado por nível.

As rubricas abaixo são versões condensadas das escalas do ADeLe (Zhou et al., 2025, arXiv 2503.06378).
PR (programação) não existe no ADeLe: é uma extensão nossa no mesmo formato.
Para o artigo, substituir pelas rubricas oficiais do ADeLe.
"""
from __future__ import annotations

import csv
import json
import logging
import zlib
from collections import defaultdict

from .client import Client, parse_json, read_jsonl, run_cached
from .config import Config

log = logging.getLogger("polyprobe")

RUBRICS = {
    "CEc": ("Verbal comprehension", [
        "No text to understand.",
        "Very short, simple, explicit text; literal everyday vocabulary.",
        "Short text; common vocabulary; answer stated explicitly or with one obvious inference.",
        "Paragraph-level text; some uncommon vocabulary or structure; requires combining 2-3 statements or a simple inference.",
        "Long or dense text; technical or literary language; requires several inferences, implicit meaning or resolving ambiguity.",
        "Highly complex text (legal, scientific, literary); subtle implicature, irony or deep integration across the whole text."]),
    "CEe": ("Verbal expression", [
        "No text production required.",
        "One word or a short fixed phrase.",
        "A few simple sentences with plain vocabulary and no structural constraints.",
        "A coherent paragraph or short text with some structure, tone or audience requirements.",
        "A long structured text with specific style, rhetoric or multiple constraints to satisfy at once.",
        "Expert-level writing: sophisticated rhetoric, original creative form, or professional genre conventions under tight constraints."]),
    "KN": ("Domain knowledge", [
        "No specific knowledge needed.",
        "Everyday common knowledge that almost any adult has.",
        "Knowledge taught in primary or middle school.",
        "High-school or introductory undergraduate knowledge.",
        "Advanced undergraduate or professional knowledge of the field.",
        "Graduate / specialist expert knowledge, obscure facts or cutting-edge research."]),
    "KNc": ("Customary everyday knowledge", [
        "No everyday knowledge needed.",
        "Universal basic facts about daily life (eating, sleeping, weather).",
        "Common routines and social situations most people experience.",
        "Less frequent everyday situations or activities needing practical experience.",
        "Specific practical know-how of particular activities, hobbies or cultural contexts.",
        "Rare, highly specific practical or cultural know-how few people have."]),
    "QLl": ("Logical reasoning", [
        "No reasoning needed.",
        "A single direct inference or rule application.",
        "Two or three simple deductive steps with explicit premises.",
        "Several chained steps, simple quantifiers, negations or conditionals to track.",
        "Long chains of deduction, nested conditionals, multiple constraints to satisfy simultaneously.",
        "Very complex formal reasoning: many interacting constraints, proofs, or subtle logical fallacies."]),
    "QLq": ("Quantitative reasoning", [
        "No numbers or quantities involved.",
        "Single basic arithmetic operation with small numbers.",
        "A few arithmetic steps, percentages or simple word problems.",
        "Multi-step problems with algebra, fractions, rates or basic probability.",
        "Advanced high-school / competition math: non-trivial algebra, combinatorics, geometry.",
        "Olympiad or university-level mathematics requiring creative insight or long derivations."]),
    "CL": ("Conceptualisation and abstraction", [
        "No abstraction needed.",
        "Recognise a very simple, explicit pattern.",
        "Apply a familiar pattern or rule to a new simple case.",
        "Track an evolving state or induce a rule from several examples.",
        "Manipulate abstract structures (nested symbols, spatial descriptions) over many steps.",
        "Invent or discover novel abstractions; highly unusual structures with no familiar template."]),
    "PR": ("Programming (polyprobe extension)", [
        "No code involved.",
        "Read or write one or two trivial lines (print, assignment).",
        "Short function with a simple loop or condition; standard library basics.",
        "Function combining several constructs (nested loops, data structures, string/list manipulation, edge cases).",
        "Non-trivial algorithm or subtle behaviour (recursion, tricky edge cases, precise semantics of built-ins).",
        "Complex algorithms or deep language semantics requiring expert-level programming insight."]),
}

PROMPT = """You annotate the cognitive DEMAND of a task on one scale, following the ADeLe methodology.
Rate how much of the ability below the task requires (not how good any answer is).

Scale: {name}
{levels}

Task:
<<<
{task}
>>>

Reply ONLY with JSON: {{"level": <integer 0-5>, "reason": "<one short sentence>"}}"""


def _prompt(item: dict) -> str:
    name, levels = RUBRICS[item["dim"]]
    lv = "\n".join(f"Level {i}: {d}" for i, d in enumerate(levels))
    return PROMPT.format(name=name, levels=lv, task=item["prompt"][:6000])


def annotate(cfg: Config) -> None:
    pool = read_jsonl(cfg.out / "pool.jsonl")
    if not pool:
        log.warning("pool.jsonl vazio — rode `build` antes")
        return
    cli = Client(cfg.annotator_ep)

    def job(j):
        r = cli.chat(_prompt(j["item"]), temperature=0.0, max_tokens=200)
        parsed = parse_json(r["text"]) or {}
        lvl = parsed.get("level")
        ok = isinstance(lvl, (int, float)) and 0 <= lvl <= 5
        return {"level": int(lvl) if ok else None, "reason": parsed.get("reason", ""), "error": r["error"],
                "raw": r["text"] if not ok else ""}

    jobs = [{"key": it["id"], "item": it} for it in pool]
    res = {r["key"]: r for r in run_cached(jobs, job, cfg.out / "annotations.jsonl", cfg.concurrency, "annotate")}
    falhas = sum(1 for r in res.values() if r["level"] is None)
    if falhas:
        log.warning(f"annotate: {falhas} itens sem nível válido (ficam fora do corte)")
    # CSV para validação humana da anotação
    path = cfg.out / "anotacao.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "modulo", "habilidade", "dimensao", "nivel_llm", "justificativa", "nivel_nativo",
                    "prompt", "nivel_humano"])
        for it in pool:
            r = res.get(it["id"], {})
            w.writerow([it["id"], it["module"], it["skill"], it["dim"], r.get("level"), r.get("reason", ""),
                        it["meta"].get("native_level", ""), it["prompt"][:1500], ""])
    log.info(f"anotacao.csv escrito ({len(pool)} linhas) — preencha nivel_humano numa amostra e rode `select`")
    select(cfg)


def _levels(cfg: Config) -> dict:
    """Nível final por item: humano (se preenchido no CSV) > LLM."""
    lv = {r["key"]: r["level"] for r in read_jsonl(cfg.out / "annotations.jsonl")}
    path = cfg.out / "anotacao.csv"
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                h = (row.get("nivel_humano") or "").strip()
                if h.isdigit():
                    lv[row["id"]] = int(h)
    return lv


def select(cfg: Config) -> None:
    """Corte estratificado: items_per_level itens por nível (1..5) em cada habilidade. Nível 0 conta como 1."""
    pool, lv = read_jsonl(cfg.out / "pool.jsonl"), _levels(cfg)
    by = defaultdict(lambda: defaultdict(list))
    for it in pool:
        l = lv.get(it["id"])
        if l is None:
            continue
        it["level"] = max(1, min(5, l))
        by[(it["module"], it["skill"])][it["level"]].append(it)
    bank = []
    for (mod, skill), levels in sorted(by.items()):
        picked = []
        for l in range(1, 6):
            cand = sorted(levels.get(l, []), key=lambda x: zlib.crc32(f"{cfg.seed}{x['id']}".encode()))
            picked += cand[:cfg.items_per_level]
        dist = {l: min(len(levels.get(l, [])), cfg.items_per_level) for l in range(1, 6)}
        log.info(f"select {mod}.{skill}: {len(picked)} itens  por nível {dist}")
        bank += picked
    bank += read_jsonl(cfg.out / "memoria.jsonl")
    bank = [b for b in bank if b["module"] in cfg.modules]
    (cfg.out / "bank.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in bank), "utf-8")
    log.info(f"bank.jsonl: {len(bank)} itens finais")
