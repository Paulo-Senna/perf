# polyprobe

Perfilamento modular de capacidades de LLMs, black-box, via qualquer endpoint OpenAI-compatível.
Cada módulo vira um vértice do polígono no relatório HTML.

**v0.1: 6 módulos, 24 habilidades**

| Módulo | Habilidades | Fonte (EN) | Correção |
|---|---|---|---|
| linguagem | compreensao, traducao, sintese, extracao, classificacao | Belebele, FLORES+, CNN/DM, SQuAD, AG News | auto + juiz |
| producao | argumentativa, criativa, revisao | Anthropic/persuasion, WildBench | juiz (rubrica + checklist) |
| conhecimento | geral, especializado, senso_comum | MMLU-Pro, HellaSwag | auto |
| raciocinio | logico, causal, abstrato, matematico, quantitativo | BBH, MATH, GSM8K | auto (math-verify) |
| codigo | geracao, compreensao, depuracao | HumanEval+, CRUXEval, HumanEvalPack | execução em sandbox |
| memoria | recuperacao, associativa, multi_hop, distratores | sintético (RULER / NoLiMa) | auto |

**Método**
- **Nível ADeLe**: um LLM anotador dá a cada candidato um nível de demanda de 0 a 5. As rubricas estão em `annotate.py`.
- **Corte**: estratificado, `items_per_level` itens por nível.
- **Nota da habilidade**: o nível em que o modelo acerta 50% (curva logística).
- **Memória**: o nível é o tamanho do contexto. A nota é o comprimento efetivo, pela regra do NoLiMa: maior tamanho com acurácia ≥ 85% da base.
- **Nota do módulo**: vai de 0 a 100. ▲▼ marcam módulos ±10 pontos acima ou abaixo da média do próprio modelo.

## Etapas

```
polyprobe -c cfg.yaml build      # pool.jsonl (+ memoria.jsonl)
polyprobe -c cfg.yaml annotate   # usa o anotador → annotations.jsonl, anotacao.csv, bank.jsonl
polyprobe -c cfg.yaml select     # refaz o corte após preencher nivel_humano em anotacao.csv
polyprobe -c cfg.yaml run        # usa o alvo → responses.jsonl (retomável)
polyprobe -c cfg.yaml grade      # usa o juiz → graded.jsonl, validacao.csv
polyprobe -c cfg.yaml report     # profile.json + perfil.html
```

Toda etapa é retomável: o que já está nos `.jsonl` não é refeito.

**Validação humana**
- `anotacao.csv`: preencha a coluna `nivel_humano` e rode `select`. O nível humano substitui o do LLM.
- `validacao.csv`: preencha `validacao_humana` com 1 (acertou) ou 0 (errou) e rode `report`. O valor humano substitui a correção automática, e o relatório mostra concordância e kappa por tipo de corretor.

## Primeiro teste (configs/primeiro_teste.yaml)

Conhecimento + Raciocínio + Memória, correção 100% automática (sem juiz).
Alvo: Llama-3.1-8B-Instruct. Anotador ADeLe: Qwen2.5-7B-Instruct. Ambos via vLLM, um de cada vez.
`build/annotate` com o anotador no ar → `run` com o alvo no ar → `grade/report` sem nenhum modelo.

## Rodando na Chineque (24 GB: um modelo por vez)

```bash
tmux new -s polyprobe
python3 -m venv venv && source venv/bin/activate
pip install -e . vllm
export HF_TOKEN=...                     # Llama e FLORES+ são gated no HF (aceite os termos antes)

# sandbox de código (uma vez)
docker build -t polyprobe-sandbox - <<'EOF'
FROM python:3.11-slim
RUN pip install --no-cache-dir numpy
EOF

cp configs/example.yaml configs/llama31_8b.yaml   # ajuste modelos/portas

# 1) juiz/anotador no ar → build + annotate
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001 --max-model-len 16384 &> logs_juiz.txt &
polyprobe -c configs/llama31_8b.yaml build
polyprobe -c configs/llama31_8b.yaml annotate
kill %1

# 2) alvo no ar → run   (max-model-len acima do maior tamanho de memória)
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 40960 &> logs_alvo.txt &
polyprobe -c configs/llama31_8b.yaml run
kill %1

# 3) juiz de novo → grade + report
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001 --max-model-len 16384 &> logs_juiz.txt &
polyprobe -c configs/llama31_8b.yaml grade
polyprobe -c configs/llama31_8b.yaml report
kill %1
```

Espere o `vllm serve` mostrar `Application startup complete` antes de rodar cada etapa.

## Estrutura

```
src/polyprobe/
  config.py    YAML → dataclasses
  client.py    cliente OpenAI-compatível, retry, cache JSONL retomável
  bank.py      loaders dos datasets por habilidade + gerador sintético de memória
  annotate.py  rubricas ADeLe, anotação e corte estratificado
  grade.py     execução no alvo, corretores automáticos, sandbox de código, juiz LLM
  score.py     IC de Wilson, nível ADeLe (50%), comprimento efetivo, notas dos módulos
  report.py    HTML autocontido com o polígono
  cli.py       subcomandos
```

Para adicionar uma habilidade, escreva um loader em `bank.py` que devolva itens com `prompt`/`answer`/`grader`/`dim` e registre em `SKILLS`.
