#!/usr/bin/env bash
# CPU worker, with the environment and sources documented in README.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
if [[ "$1" == supplement ]]; then export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; fi
measure(){
 for m in "${@:2}"; do
   python -u -m crossover.score "$m" "$1" >".venv/$1_$m.log" 2>&1 || { tail -n 15 ".venv/$1_$m.log"; return 1; }
 done
}
measure "$1" llama q05 &
a=$!
measure "$1" gemma little q15 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
