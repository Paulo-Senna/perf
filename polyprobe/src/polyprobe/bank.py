"""Banco de itens: carrega os datasets de cada habilidade e gera o módulo de memória.

Cada item é um dict com:
  id, module, skill, dim (dimensão ADeLe), prompt, answer, grader, max_tokens, meta, level
`level` fica vazio até a anotação ADeLe (exceto memória, onde o nível é o tamanho do contexto).
"""
from __future__ import annotations

import json
import logging
import random
import re
import zlib

from datasets import load_dataset

from .config import Config

log = logging.getLogger("polyprobe")
L = "ABCDEFGHIJ"
COT = "\n\nThink step by step, then write the final answer on the last line as 'Answer: <answer>'."


def _load(name, config=None, split=None):
    """load_dataset com fallback para a conversão parquet do HF (datasets>=4 não roda scripts)."""
    try:
        return load_dataset(name, config, split=split)
    except Exception as e:  # noqa: BLE001
        if "script" not in str(e).lower():
            raise
        log.info(f"{name}: usando revision refs/convert/parquet")
        return load_dataset(name, config, split=split, revision="refs/convert/parquet")


def _rng(cfg: Config, name: str) -> random.Random:
    return random.Random(cfg.seed + zlib.crc32(name.encode()))


def _spread(rows: list, key, n: int, rng: random.Random) -> list:
    """Pega n linhas espalhadas igualmente entre os grupos de `key` (determinístico pela seed)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, names = [], sorted(groups, key=str)
    while len(out) < n and any(groups.values()):
        for k in names:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def _mc(question: str, options: list) -> str:
    opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\n\n{opts}\n\nAnswer with the letter of the correct option on the last line as 'Answer: <letter>'."


def _item(module, skill, dim, idx, prompt, answer, grader, max_tokens=1024, **meta):
    return {"id": f"{module}.{skill}.{idx}", "module": module, "skill": skill, "dim": dim,
            "prompt": prompt, "answer": answer, "grader": grader, "max_tokens": max_tokens,
            "meta": meta, "level": None}


# ───────────────────────── linguagem ─────────────────────────

def ling_compreensao(cfg, n, rng):
    ds = _load("facebook/belebele", "eng_Latn", split="test")
    rows = _spread(list(ds), lambda r: r["link"][:30], n, rng)
    return [_item("linguagem", "compreensao", "CEc", i,
                  _mc(f"Passage:\n{r['flores_passage']}\n\nQuestion: {r['question']}",
                      [r[f"mc_answer{k}"] for k in range(1, 5)]),
                  L[int(r["correct_answer_num"]) - 1], "mc", 512) for i, r in enumerate(rows)]


def ling_traducao(cfg, n, rng):
    en = _load("openlanguagedata/flores_plus", "eng_Latn", split="devtest")
    pt = {r["id"]: r["text"] for r in _load("openlanguagedata/flores_plus", "por_Latn", split="devtest")}
    rows = _spread([r for r in en if r["id"] in pt], lambda r: r.get("topic", ""), n, rng)
    return [_item("linguagem", "traducao", "CEc", i,
                  "Translate the following English text into Brazilian Portuguese. Output only the translation.\n\n"
                  + r["text"], pt[r["id"]], "judge_ref", 512, task="translation") for i, r in enumerate(rows)]


def ling_sintese(cfg, n, rng):
    ds = _load("abisee/cnn_dailymail", "3.0.0", split="test").select(range(3000))
    rows = rng.sample(list(ds), n)
    out = []
    for i, r in enumerate(rows):
        art = " ".join(r["article"].split()[:600])
        out.append(_item("linguagem", "sintese", "CEc", i,
                         f"Summarize the following news article in at most 3 sentences.\n\n{art}",
                         r["highlights"], "judge_ref", 256, task="summarization"))
    return out


def ling_extracao(cfg, n, rng):
    ds = _load("rajpurkar/squad", split="validation")
    rows = _spread(list(ds), lambda r: r["title"], n, rng)
    return [_item("linguagem", "extracao", "CEc", i,
                  f"Context:\n{r['context']}\n\nQuestion: {r['question']}\n\n"
                  "Answer with the exact shortest span copied from the context, on the last line as 'Answer: <span>'.",
                  r["answers"]["text"], "squad", 256) for i, r in enumerate(rows)]


AG = ["World", "Sports", "Business", "Sci/Tech"]


def ling_classificacao(cfg, n, rng):
    ds = _load("fancyzhx/ag_news", split="test")
    rows = _spread(list(ds), lambda r: r["label"], n, rng)
    return [_item("linguagem", "classificacao", "CEc", i,
                  f"Classify the topic of this news text as one of: {', '.join(AG)}.\n\n{r['text']}\n\n"
                  "Write only the label on the last line as 'Answer: <label>'.",
                  AG[r["label"]], "label", 128, labels=AG) for i, r in enumerate(rows)]


# ───────────────────────── produção ─────────────────────────

def prod_argumentativa(cfg, n, rng):
    ds = _load("Anthropic/persuasion", split="train")
    claims = sorted({r["claim"] for r in ds})
    rng.shuffle(claims)
    return [_item("producao", "argumentativa", "CEe", i,
                  f"Write a persuasive argument of about 250 words in favor of the following claim:\n\n{c}",
                  None, "judge", 600, rubric="persuasion") for i, c in enumerate(claims[:n])]


def _wildbench(tag, skill, cfg, n, rng):
    ds = _load("allenai/WildBench", "v2", split="test")
    rows = [r for r in ds if r["primary_tag"] == tag and len(r["conversation_input"]) == 1]
    rng.shuffle(rows)
    return [_item("producao", skill, "CEe", i, r["conversation_input"][0]["content"], None, "judge", 1024,
                  checklist=r.get("checklist") or [], rubric="writing") for i, r in enumerate(rows[:n])]


def prod_criativa(cfg, n, rng):
    return _wildbench("Creative Writing", "criativa", cfg, n, rng)


def prod_revisao(cfg, n, rng):
    return _wildbench("Editing", "revisao", cfg, n, rng)


# ───────────────────────── conhecimento ─────────────────────────

GERAL = {"history", "biology", "physics", "chemistry", "psychology", "philosophy", "other"}
ESPEC = {"law", "health", "business", "economics", "engineering"}


def _mmlupro(cats, skill, cfg, n, rng):
    ds = _load("TIGER-Lab/MMLU-Pro", split="test")
    rows = _spread([r for r in ds if r["category"] in cats], lambda r: r["category"], n, rng)
    return [_item("conhecimento", skill, "KN", i, _mc(r["question"], r["options"]), r["answer"], "mc", 512,
                  category=r["category"]) for i, r in enumerate(rows)]


def con_geral(cfg, n, rng):
    return _mmlupro(GERAL, "geral", cfg, n, rng)


def con_especializado(cfg, n, rng):
    return _mmlupro(ESPEC, "especializado", cfg, n, rng)


def con_senso_comum(cfg, n, rng):
    ds = _load("Rowan/hellaswag", split="validation")
    rows = _spread(list(ds), lambda r: r["activity_label"], n, rng)
    return [_item("conhecimento", "senso_comum", "KNc", i,
                  _mc(f"Choose the most plausible continuation.\n\n{r['ctx']}", r["endings"]),
                  L[int(r["label"])], "mc", 256) for i, r in enumerate(rows)]


# ───────────────────────── raciocínio ─────────────────────────

def _bbh(tasks, skill, dim, cfg, n, rng):
    rows = []
    for t in tasks:
        rows += [dict(r, task=t) for r in _load("lukaemon/bbh", t, split="test")]
    rows = _spread(rows, lambda r: r["task"], n, rng)
    return [_item("raciocinio", skill, dim, i, r["input"] + COT, r["target"], "bbh", 1024, task=r["task"])
            for i, r in enumerate(rows)]


def rac_logico(cfg, n, rng):
    return _bbh(["logical_deduction_five_objects", "formal_fallacies", "web_of_lies", "boolean_expressions"],
                "logico", "QLl", cfg, n, rng)


def rac_causal(cfg, n, rng):
    return _bbh(["causal_judgement"], "causal", "QLl", cfg, n, rng)


def rac_abstrato(cfg, n, rng):
    return _bbh(["dyck_languages", "geometric_shapes", "tracking_shuffled_objects_five_objects"],
                "abstrato", "CL", cfg, n, rng)


MATH_SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
             "number_theory", "prealgebra", "precalculus"]


def rac_matematico(cfg, n, rng):
    rows = []
    for s in MATH_SUBJ:
        rows += list(_load("EleutherAI/hendrycks_math", s, split="test"))
    rows = _spread(rows, lambda r: (r["level"], r["type"]), n, rng)
    return [_item("raciocinio", "matematico", "QLq", i,
                  r["problem"] + "\n\nSolve step by step and put the final answer in \\boxed{}.",
                  r["solution"], "math", 1536, native_level=r["level"], subject=r["type"])
            for i, r in enumerate(rows)]


def rac_quantitativo(cfg, n, rng):
    ds = _load("openai/gsm8k", "main", split="test")
    rows = rng.sample(list(ds), n)
    return [_item("raciocinio", "quantitativo", "QLq", i, r["question"] + COT,
                  r["answer"].split("####")[-1].strip().replace(",", ""), "numeric", 1024)
            for i, r in enumerate(rows)]


# ───────────────────────── código ─────────────────────────

CODE_FMT = "\n\nReturn the complete function in a single ```python code block."


def cod_geracao(cfg, n, rng):
    ds = _load("evalplus/humanevalplus", split="test")
    rows = rng.sample(list(ds), min(n, len(ds)))
    return [_item("codigo", "geracao", "PR", i,
                  "Complete the following Python function.\n\n```python\n" + r["prompt"] + "```" + CODE_FMT,
                  None, "code_exec", 1024, header=r["prompt"], test=r["test"], entry_point=r["entry_point"])
            for i, r in enumerate(rows)]


def cod_compreensao(cfg, n, rng):
    ds = _load("cruxeval-org/cruxeval", split="test")
    rows = rng.sample(list(ds), n)
    return [_item("codigo", "compreensao", "PR", i,
                  f"```python\n{r['code']}\n```\n\nWhat does f({r['input']}) return? "
                  "Reason briefly, then write the exact return value as a Python literal on the last line as 'Answer: <literal>'.",
                  r["output"], "literal", 768) for i, r in enumerate(rows)]


def cod_depuracao(cfg, n, rng):
    ds = _load("bigcode/humanevalpack", "python", split="test")
    rows = _spread(list(ds), lambda r: r["bug_type"], n, rng)
    return [_item("codigo", "depuracao", "PR", i,
                  "The following Python function has a bug. Fix it.\n\n```python\n"
                  + r["declaration"] + r["buggy_solution"] + "```" + CODE_FMT,
                  None, "code_exec", 1024, header=r["import"] + r["declaration"], test=r["test"],
                  entry_point=r["entry_point"], bug_type=r["bug_type"]) for i, r in enumerate(rows)]


# ───────────────────────── memória e atenção (sintético) ─────────────────────────

LANDMARKS = [("the Semper Opera House", "Dresden"), ("the Kiasma museum", "Helsinki"),
             ("the Atomium", "Brussels"), ("the Christ the Redeemer statue", "Rio de Janeiro"),
             ("the Sagrada Familia", "Barcelona"), ("the Golden Gate Bridge", "San Francisco"),
             ("the Brandenburg Gate", "Berlin"), ("the Petronas Towers", "Kuala Lumpur"),
             ("the Hagia Sophia", "Istanbul"), ("the Space Needle", "Seattle"),
             ("the Charles Bridge", "Prague"), ("the Little Mermaid statue", "Copenhagen")]
NAMES = ["Yuki", "Stuart", "Diego", "Mandla", "Katie", "Caio", "Ingrid", "Ravi", "Olga", "Tomas", "Amara", "Lucas"]
CITIES = ["Lisbon", "Oslo", "Lima", "Cairo", "Quito", "Dakar", "Hanoi", "Perth", "Tunis", "Accra"]
CHARS_PER_TOKEN = 4  # estimativa black-box; o tamanho real sai do usage da API


def _haystack(cfg) -> list[str]:
    if cfg.memoria.haystack == "wikitext":
        ds = _load("Salesforce/wikitext", "wikitext-103-raw-v1", split="train").select(range(60000))
        text = " ".join(t.strip() for t in ds["text"] if len(t.strip()) > 200 and not t.strip().startswith("="))
    else:
        r = random.Random(cfg.seed)
        words = ("the river market old city council report season farmers road museum train harbor "
                 "winter village bridge history music school weather factory island newspaper").split()
        text = " ".join(" ".join(r.choice(words) for _ in range(r.randint(8, 18))).capitalize() + "."
                        for _ in range(40000))
    return re.split(r"(?<=[.!?])\s+", text)


def _insert(sents: list[str], start: int, n_chars: int, needles: list[tuple[float, str]]) -> str:
    """Monta um contexto de ~n_chars a partir de sents[start:], inserindo needles em profundidades relativas."""
    ctx, size, i = [], 0, start
    while size < n_chars:
        s = sents[i % len(sents)]
        ctx.append(s)
        size += len(s) + 1
        i += 1
    for depth, needle in sorted(needles, reverse=True):
        ctx.insert(int(depth * len(ctx)), needle)
    return " ".join(ctx)


def memoria(cfg) -> list[dict]:
    m, sents, out = cfg.memoria, _haystack(cfg), []
    rng = _rng(cfg, "memoria")
    lengths = sorted(m.lengths)
    for li, length in enumerate(lengths):
        n_chars = length * CHARS_PER_TOKEN
        for depth in m.depths:
            for t in range(m.trials):
                start = rng.randrange(len(sents))
                tag = f"{length}.{int(depth * 100)}.{t}"
                base = dict(module="memoria", dim="AS", level=li + 1, max_tokens=128)
                # 1) recuperação literal (NIAH / RULER)
                city, num = rng.choice(CITIES), rng.randint(100000, 999999)
                ctx = _insert(sents, start, n_chars, [(depth, f"The special magic number for {city} is {num}.")])
                out.append(dict(base, id=f"memoria.recuperacao.{tag}", skill="recuperacao", grader="contains",
                                prompt=f"{ctx}\n\nWhat is the special magic number for {city}? Answer with the number only.",
                                answer=str(num), meta={"length": length, "depth": depth}))
                # 2) associação não-literal (NoLiMa)
                (land, lcity), name = rng.choice(LANDMARKS), rng.choice(NAMES)
                ctx = _insert(sents, start, n_chars, [(depth, f"Actually, {name} lives next to {land}.")])
                out.append(dict(base, id=f"memoria.associativa.{tag}", skill="associativa", grader="contains",
                                prompt=f"{ctx}\n\nWhich character has been to {lcity}? Answer with the name only.",
                                answer=name, meta={"length": length, "depth": depth}))
                # 3) multi-hop (variable tracking do RULER)
                vs = rng.sample(["QXR", "MPL", "ZKD", "HTW", "BNV", "JCF", "LRS", "WYG"], 4)
                val = rng.randint(10000, 99999)
                hops = [f"VAR {vs[0]} = {val}."] + [f"VAR {vs[k]} = VAR {vs[k - 1]}." for k in range(1, 4)]
                spread = [min(0.99, max(0.0, depth + (k - 1.5) * 0.05)) for k in range(4)]
                ctx = _insert(sents, start, n_chars, list(zip(spread, hops)))
                out.append(dict(base, id=f"memoria.multi_hop.{tag}", skill="multi_hop", grader="all",
                                prompt=f"{ctx}\n\nFind all variables that are assigned the value {val}, directly or through other variables. Answer with the variable names separated by commas.",
                                answer=vs, meta={"length": length, "depth": depth}))
                # 4) distratores (agulhas parecidas)
                cs = rng.sample(CITIES, 4)
                nums = [rng.randint(100000, 999999) for _ in cs]
                others = [rng.random() for _ in cs[1:]]
                needles = [(depth, f"The special magic number for {cs[0]} is {nums[0]}.")] + \
                          [(d, f"The special magic number for {c} is {v}.") for d, c, v in zip(others, cs[1:], nums[1:])]
                ctx = _insert(sents, start, n_chars, needles)
                out.append(dict(base, id=f"memoria.distratores.{tag}", skill="distratores", grader="contains",
                                prompt=f"{ctx}\n\nWhat is the special magic number for {cs[0]}? Answer with the number only.",
                                answer=str(nums[0]), meta={"length": length, "depth": depth}))
    return out


# ───────────────────────── registro ─────────────────────────

SKILLS = {
    "linguagem": {"compreensao": ling_compreensao, "traducao": ling_traducao, "sintese": ling_sintese,
                  "extracao": ling_extracao, "classificacao": ling_classificacao},
    "producao": {"argumentativa": prod_argumentativa, "criativa": prod_criativa, "revisao": prod_revisao},
    "conhecimento": {"geral": con_geral, "especializado": con_especializado, "senso_comum": con_senso_comum},
    "raciocinio": {"logico": rac_logico, "causal": rac_causal, "abstrato": rac_abstrato,
                   "matematico": rac_matematico, "quantitativo": rac_quantitativo},
    "codigo": {"geracao": cod_geracao, "compreensao": cod_compreensao, "depuracao": cod_depuracao},
}


def build(cfg: Config) -> None:
    """Gera pool.jsonl (candidatos a anotar) e, se ativo, memoria.jsonl (já com nível)."""
    pool = []
    for mod in cfg.modules:
        for skill, fn in SKILLS.get(mod, {}).items():
            try:
                items = fn(cfg, cfg.pool_per_skill, _rng(cfg, f"{mod}.{skill}"))
                pool += items
                log.info(f"build {mod}.{skill}: {len(items)} candidatos")
            except Exception as e:  # noqa: BLE001
                log.warning(f"build {mod}.{skill} PULADA: {type(e).__name__}: {e}")
    (cfg.out / "pool.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in pool), "utf-8")
    log.info(f"pool.jsonl: {len(pool)} itens")
    if "memoria" in cfg.modules:
        mem = memoria(cfg)
        (cfg.out / "memoria.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in mem), "utf-8")
        log.info(f"memoria.jsonl: {len(mem)} itens ({len(cfg.memoria.lengths)} tamanhos)")
