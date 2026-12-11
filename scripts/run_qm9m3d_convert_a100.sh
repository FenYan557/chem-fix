#!/bin/bash
# A100：QM9 + M3D 用校准后中心表转换 cache+plans（含校验+复校）
set -euo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python

echo "== concat M3D shards =="
cat data/m3d_pairs/train0.jsonl.gz data/m3d_pairs/train1.jsonl.gz \
    data/m3d_pairs/train2.jsonl.gz data/m3d_pairs/train3.jsonl.gz \
    data/m3d_pairs/train4.jsonl.gz data/m3d_pairs/train5.jsonl.gz \
    data/m3d_pairs/train6.jsonl.gz > data/m3d_pairs/m3d_all.jsonl.gz
echo "m3d_all: $(du -h data/m3d_pairs/m3d_all.jsonl.gz | cut -f1)"

echo "== convert QM9 =="
$PY scripts/data/pairs_to_cache.py --pairs data/qm9_pairs/train.jsonl.gz \
  --cache-out data/qm9_pairs_cache --plans-out data/qm9_pairs_plans \
  --gap-unit ha --workers 16
$PY scripts/data/check_pairs_cache.py --cache data/qm9_pairs_cache \
  --plans data/qm9_pairs_plans | tail -1

echo "== convert M3D =="
$PY scripts/data/pairs_to_cache.py --pairs data/m3d_pairs/m3d_all.jsonl.gz \
  --cache-out data/m3d_pairs_cache --plans-out data/m3d_pairs_plans \
  --gap-unit ev --workers 16
$PY scripts/data/check_pairs_cache.py --cache data/m3d_pairs_cache \
  --plans data/m3d_pairs_plans | tail -1

echo "== calib verify =="
$PY scripts/eval/basin_calib.py --plans data/qm9_pairs_plans \
  --out runs/basin_calib_qm9_v2.json | grep -E "^\[|盆地"
$PY scripts/eval/basin_calib.py --plans data/m3d_pairs_plans \
  --out runs/basin_calib_m3d_v2.json | grep -E "^\[|盆地"

echo "== probes =="
$PY scripts/data/probe_pairs_batch.py --cache data/qm9_pairs_cache \
  --plans data/qm9_pairs_plans
$PY scripts/data/probe_pairs_batch.py --cache data/m3d_pairs_cache \
  --plans data/m3d_pairs_plans

echo "A100 QM9+M3D CONVERT ALL DONE"
