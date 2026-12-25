#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -u -m delegation.measure llama > .venv/route_llama.log 2>&1 &
a=$!
python -u -m delegation.measure q15 > .venv/route_q15.log 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
