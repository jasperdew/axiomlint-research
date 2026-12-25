#!/usr/bin/env bash
# Run only on a provisioned Linux x86_64 CPU worker with Python 3.12 and glibc >= 2.39.
set -euo pipefail
if ! declare -F msg >/dev/null; then msg(){ printf '%s\n' "$*"; }; fi
if ! declare -F emit >/dev/null; then emit(){ sha256sum "$1"; }; fi
exec 2>&1
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
python3 -m venv .venv/linux
py=.venv/linux/bin/python
trap 'msg "transfer failed $LINENO"; emit transfer.log' ERR
if [ -s results/model_syntax.csv ] && [ -s results/model_patch.csv ] && [ -s results/smol_patch.csv ]; then
 cp results/*.csv followup/replayed/
 if python -m followup.audit >audit.log 2>&1; then
    for f in followup/audit.csv followup/audit_queues.csv followup/drift.csv; do emit "$f"; done
 else
    tail -30 audit.log >auditerror.log
    emit auditerror.log
 fi
fi
{
 "$py" -m pip install -q 'mlx[cpu]==0.33.0' mlx-lm==0.32.2 transformers==5.27.1 tokenizers==0.23.3 numpy==2.3.5
 "$py" -c 'from followup.download import fetch;fetch("llama");fetch("gemma")'
 grep -E '/(llama|gemma)/' followup/weights.sha256 | sha256sum -c -
} >transfer.log 2>&1
msg 'transfer installed'
for key in llama gemma; do
 if "$py" -u -m followup.transfer_score "$key" >"$key".log 2>&1; then
    emit "followup/fixed_$key.csv"
 else
    msg "transfer failed $key"
 fi
 emit "$key.log"
done
if [ -f followup/fixed_llama.csv ] && [ -f followup/fixed_gemma.csv ]; then
 if python -m followup.transfer >fixed.log 2>&1; then
   for f in followup/fixed_{tasks,metrics,pairs}.csv; do emit "$f"; done
 fi
 emit fixed.log
fi
