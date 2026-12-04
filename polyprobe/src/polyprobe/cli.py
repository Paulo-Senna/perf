"""CLI: polyprobe -c config.yaml <etapa>

Etapas (cada uma lê/escreve arquivos em out_dir e pode ser refeita isoladamente):
  build     baixa os datasets e monta pool.jsonl (+ memoria.jsonl)
  annotate  anota nível ADeLe com o anotador e faz o corte estratificado → bank.jsonl, anotacao.csv
  select    refaz só o corte (use depois de preencher nivel_humano em anotacao.csv)
  run       roda o banco no modelo-alvo → responses.jsonl (retomável)
  grade     corrige (auto, código, juiz) → graded.jsonl, validacao.csv
  report    agrega e gera profile.json + perfil.html (usa validacao_humana se preenchida)
  all       build → annotate → run → grade → report (exige anotador, alvo e juiz no ar ao mesmo tempo)
"""
from __future__ import annotations

import argparse
import logging
import sys

from .annotate import annotate, select
from .bank import build
from .config import load_config
from .grade import grade, run
from .report import report

STEPS = {"build": build, "annotate": annotate, "select": select, "run": run, "grade": grade, "report": report}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="polyprobe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s [polyprobe] %(levelname)s: %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stderr),
                                  logging.FileHandler(cfg.out / "polyprobe.log", encoding="utf-8")])
    for h in logging.getLogger().handlers:  # só logs do polyprobe (e avisos/erros de bibliotecas)
        h.addFilter(lambda r: r.name.startswith("polyprobe") or r.levelno >= logging.WARNING)
    for name in (["build", "annotate", "run", "grade", "report"] if a.step == "all" else [a.step]):
        logging.getLogger("polyprobe").info(f"── {name} ──")
        STEPS[name](cfg)


if __name__ == "__main__":
    main()
