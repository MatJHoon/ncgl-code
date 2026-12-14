#!/bin/bash
set -uo pipefail
source activate 7net
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-28}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export NLIB_DEVICE=${NLIB_DEVICE:-cpu}
H=$(hostname -s)

for sp in EA1-2-AA3 EA2-5-AA2 EA1-3-AA3 EA3-1-AA3 EA4-5-AA3 EA5-13-AA3 EA5-14-AA3 EA2-1-AA3 EA4-1-AA3 EA3-3-AA3 BCP BPhen; do
  mkdir -p "out/$sp"
  if mkdir "out/$sp/.claim" 2>/dev/null; then
    echo "$H $(date -Is)" > "out/$sp/.claim/host"
    echo "=== $H taking $sp at $(date -Is)"
    python run_cell.py "$sp" >> "out/$sp/run.log" 2>&1
    rc=$?
    echo "=== $H finished $sp rc=$rc at $(date -Is)"
    if [ $rc -ne 0 ]; then
      echo "$H rc=$rc $(date -Is)" >> "out/$sp/fail.log"
      rm -rf "out/$sp/.claim"
      echo "=== $H released $sp for retry"
    fi
  fi
done
echo "=== $H: nothing left to claim, exiting $(date -Is)"
