#!/usr/bin/env bash
# Optional from-weight replay. Run in the CPU environment described in METHODS.md.
set -euo pipefail
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -c 'from followup.download import fetch; fetch("model"); fetch("smol")'
(cd .venv/weights && sha256sum --check ../../research/models.sha256)
work=$(mktemp -d .venv/pilot.XXXXXX)
cp research/*.py "$work/"
curl -fsSL --retry 5 --retry-all-errors https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o "$work/mbpp.jsonl"
curl -fsSL --retry 5 --retry-all-errors https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz -o "$work/HumanEval.jsonl.gz"
curl -fsSL --retry 5 --retry-all-errors https://codeload.github.com/rjust/defects4j/zip/8c16da8230843cdc918eaf4ddb449637f02b83c6 -o "$work/defects4j.zip"
for m in model smol; do
  for a in mbpp controls syntax; do
    python "$work/$a.py" ".venv/weights/$m" "$m"
  done
  for a in patches polarity; do
    python "$work/$a.py" ".venv/weights/$m" "$m" "$work/defects4j.zip"
  done
done
printf 'Replay complete in %s\n' "$work"
