"""Configuração do polyprobe (um único YAML por perfil)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

ALL_MODULES = ["linguagem", "producao", "conhecimento", "raciocinio", "codigo", "memoria"]


@dataclass
class Endpoint:
    """Qualquer servidor compatível com a API da OpenAI (vLLM, OpenRouter, Maritaca...)."""
    model: str = ""
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: int = 300


@dataclass
class MemoriaCfg:
    lengths: list = field(default_factory=lambda: [1000, 4000, 8000, 16000, 32000])
    depths: list = field(default_factory=lambda: [0.1, 0.5, 0.9])
    trials: int = 3
    haystack: str = "wikitext"  # wikitext | builtin


@dataclass
class Config:
    target: Endpoint = field(default_factory=Endpoint)
    judge: Endpoint = field(default_factory=Endpoint)
    annotator: Endpoint | None = None  # se vazio, usa o judge
    modules: list = field(default_factory=lambda: list(ALL_MODULES))
    pool_per_skill: int = 60      # candidatos por habilidade antes da anotação
    items_per_level: int = 4      # itens escolhidos por nível ADeLe (1..5)
    samples: int = 3              # amostras por item no alvo
    success_threshold: int = 7    # nota mínima do juiz (0-10) para contar como acerto
    seed: int = 42
    concurrency: int = 8
    sandbox: str = "docker"       # docker | subprocess
    sandbox_image: str = "polyprobe-sandbox"
    memoria: MemoriaCfg = field(default_factory=MemoriaCfg)
    out_dir: str = "results/perfil"
    reference: str | None = None  # profile.json de outro modelo para comparação

    @property
    def out(self) -> Path:
        p = Path(self.out_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def annotator_ep(self) -> Endpoint:
        return self.annotator or self.judge


def _build(cls, data: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"campos desconhecidos em {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in ("target", "judge", "annotator"):
        if raw.get(key):
            raw[key] = _build(Endpoint, raw[key])
    if raw.get("memoria"):
        raw["memoria"] = _build(MemoriaCfg, raw["memoria"])
    cfg = _build(Config, raw)
    bad = set(cfg.modules) - set(ALL_MODULES)
    if bad:
        raise ValueError(f"módulos desconhecidos: {sorted(bad)} (válidos: {ALL_MODULES})")
    return cfg
