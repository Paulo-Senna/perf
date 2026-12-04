"""Agregação: acurácia com IC, nível de habilidade ADeLe (ponto de 50%), comprimento efetivo e nota do módulo."""
from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from datetime import datetime

import numpy as np

from .client import read_jsonl
from .config import Config
from .grade import human_labels

log = logging.getLogger("polyprobe")


def wilson(k: float, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def ability(levels: list, success: list) -> float:
    """Nível em que P(acerto)=0,5 numa logística decrescente P = 1/(1+exp(a(x-b))) — como no ADeLe.
    Ajuste por busca em grade (robusto para poucos pontos). Saturado: 0 (erra tudo) ou 6 (acerta tudo)."""
    x, y = np.asarray(levels, float), np.asarray(success, float)
    if len(x) == 0:
        return 0.0
    if y.mean() >= 0.999:
        return 6.0
    if y.mean() <= 0.001:
        return 0.0
    best, bb = math.inf, 0.0
    for a in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        for b in np.arange(0.0, 6.01, 0.05):
            p = np.clip(1 / (1 + np.exp(a * (x - b))), 1e-6, 1 - 1e-6)
            nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
            if nll < best:
                best, bb = nll, float(b)
    return round(bb, 2)


def kappa(a: list, b: list) -> float | None:
    if not a:
        return None
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else 1.0


def effective_length(curve: dict) -> tuple[int | None, float]:
    """Regra do NoLiMa: maior tamanho testado com acurácia >= 85% da base (média dos 2 tamanhos mais curtos)."""
    ls = sorted(curve)
    if not ls:
        return None, 0.0
    base = float(np.mean([curve[l] for l in ls[:min(2, len(ls))]]))
    if base == 0:
        return None, base
    ok = [l for l in ls if curve[l] >= 0.85 * base]
    return (max(ok) if ok else None), round(base, 3)


def score(cfg: Config) -> dict:
    graded = read_jsonl(cfg.out / "graded.jsonl")
    if not graded:
        log.warning("graded.jsonl vazio — rode `grade` antes")
        return {}
    human = human_labels(cfg)
    agree = defaultdict(lambda: ([], []))
    for g in graded:
        if g["key"] in human:
            agree[g["grader"]][0].append(int(g["success"]))
            agree[g["grader"]][1].append(human[g["key"]])
            g["success"] = float(human[g["key"]])  # humano manda

    by_skill = defaultdict(list)
    for g in graded:
        by_skill[(g["module"], g["skill"])].append(g)

    modules = defaultdict(dict)
    for (mod, skill), gs in sorted(by_skill.items()):
        s = [g["success"] for g in gs]
        lv = [g["level"] for g in gs]
        per_level = {}
        for l in sorted(set(lv)):
            v = [g["success"] for g in gs if g["level"] == l]
            per_level[str(l)] = {"acc": round(float(np.mean(v)), 3), "n": len(v)}
        rec = {"n_respostas": len(gs), "n_itens": len({g["id"] for g in gs}),
               "acc": round(float(np.mean(s)), 3), "ic95": wilson(sum(s), len(s)),
               "nivel": ability(lv, s), "por_nivel": per_level}
        if mod == "memoria":
            curve, pos = defaultdict(list), defaultdict(list)
            for g in gs:
                curve[g["meta"]["length"]].append(g["success"])
                pos[g["meta"]["depth"]].append(g["success"])
            curve = {l: round(float(np.mean(v)), 3) for l, v in sorted(curve.items())}
            eff, base = effective_length(curve)
            rec.update(curva={str(k): v for k, v in curve.items()}, comprimento_efetivo=eff, base=base,
                       por_profundidade={str(k): round(float(np.mean(v)), 3) for k, v in sorted(pos.items())})
        modules[mod][skill] = rec

    lengths = sorted(cfg.memoria.lengths)
    out_mod = {}
    for mod, skills in modules.items():
        if mod == "memoria":
            effs = [s["comprimento_efetivo"] or 0 for s in skills.values()]
            e = min(effs) if effs else 0  # o módulo vale pelo pior caso
            sc = 0.0 if not e else 100 * math.log(e / lengths[0] + 1) / math.log(lengths[-1] / lengths[0] + 1)
            out_mod[mod] = {"nota": round(sc, 1), "comprimento_efetivo": e or None,
                            "metrica": "comprimento efetivo (pior habilidade)", "habilidades": skills}
        else:
            lvls = [min(s["nivel"], 5) for s in skills.values()]
            out_mod[mod] = {"nota": round(100 * float(np.mean(lvls)) / 5, 1), "nivel_medio": round(float(np.mean(lvls)), 2),
                            "metrica": "nível ADeLe médio (0-5) → 0-100", "habilidades": skills}

    mean = float(np.mean([m["nota"] for m in out_mod.values()]))
    for m in out_mod.values():
        d = m["nota"] - mean
        m["relativo"] = round(d, 1)
        m["sinal"] = "▲" if d > 10 else "▼" if d < -10 else ""

    ref = None
    if cfg.reference:
        try:
            ref = json.loads(open(cfg.reference, encoding="utf-8").read())
        except OSError as e:
            log.warning(f"referência ignorada: {e}")

    tokens = [g["prompt_tokens"] for g in graded if g.get("prompt_tokens")]
    profile = {
        "alvo": cfg.target.model, "juiz": cfg.judge.model, "anotador": cfg.annotator_ep.model,
        "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "config": {"samples": cfg.samples, "items_per_level": cfg.items_per_level, "seed": cfg.seed,
                   "temperatura": cfg.target.temperature},
        "chamadas_alvo": len(graded), "tokens_prompt_total": int(sum(tokens)),
        "validacao_humana": {k: {"n": len(v[0]), "kappa": kappa(v[0], v[1]),
                                 "concordancia": round(float(np.mean(np.asarray(v[0]) == np.asarray(v[1]))), 3)}
                             for k, v in agree.items()},
        "modulos": out_mod,
        "referencia": {"alvo": ref["alvo"], "notas": {k: v["nota"] for k, v in ref["modulos"].items()}} if ref else None,
    }
    (cfg.out / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), "utf-8")
    log.info("profile.json: " + ", ".join(f"{k}={v['nota']}{v['sinal']}" for k, v in out_mod.items()))
    return profile
