#!/bin/bash
# PCQ 重转完成后自动验证：anchor 曲线 + 输入契约探针 + Track B 探针
set -uo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python

for i in $(seq 1 60); do
  if grep -q "PCQ RECONVERT DONE" runs/pcq_reconvert.log 2>/dev/null; then break; fi
  if grep -qE "Traceback|Error|RESULT: FAIL" runs/pcq_reconvert.log 2>/dev/null; then
    echo "RECONVERT_FAILED"; tail -20 runs/pcq_reconvert.log; exit 1
  fi
  sleep 30
done
grep -q "PCQ RECONVERT DONE" runs/pcq_reconvert.log || { echo "TIMEOUT"; exit 1; }

echo "===== calib v2 摘要 ====="
grep -E "^\[conj|^\[spsp|^\[sp2sp3|^\[ring|盆地" runs/pcq_reconvert.log | tail -20

echo "===== anchor dist vs tau (PCQ 全量) ====="
$PY scripts/eval/anchor_dist_vs_tau.py --cache data/pcq_pairs_cache \
  --plans data/pcq_pairs_plans --limit 400000

echo "===== 输入契约探针 ====="
$PY scripts/data/probe_pairs_batch.py --cache data/pcq_pairs_cache \
  --plans data/pcq_pairs_plans

echo "===== Track B 探针 ====="
$PY scripts/train/probe_goten_pairs.py

echo "POST_RECONVERT_VERIFY_DONE"
