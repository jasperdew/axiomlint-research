#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
panel=${1:-program}
measure(){
 for m in "$@"; do python -u -m attribution.measure "$m" "$panel" >".venv/${panel}_$m.log" 2>&1 || { tail -15 ".venv/${panel}_$m.log"; return 1; }; done
}
measure llama &
a=$!
measure gemma q15 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
