#!/usr/bin/env bash
# Optional from-weight reconstruction on Linux CPU. Use a disposable checkout.
# Install the pinned CPU stack in METHODS.md and activate it first.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m followup.collect dev
python -m followup.collect validation
python -c 'from followup.download import fetch; fetch("llama"); fetch("gemma")'
grep -E '/(llama|gemma)/' followup/weights.sha256 | sha256sum -c -
for key in llama gemma; do
  OMP_NUM_THREADS=9 MKL_NUM_THREADS=9 python -u -m followup.torch_cpu "$key"
  OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u -m followup.precision "$key"
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m followup.transfer
python -m followup.pair_check
python -m followup.precision_audit
