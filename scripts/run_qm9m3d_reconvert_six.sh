#!/bin/bash
# 3090：QM9 + M3D 用数据校准后的中心表重转 cache+plans（v2 目录，校验后切换）
set -euo pipefail
cd /home/lichongrong/chem-fix
PY=/mnt/data/yangsensen/envs/yangsensen/bin/python

echo "== convert QM9 v2 =="
$PY scripts/data/pairs_to_cache.py --pairs data/qm9_pairs/train.jsonl.gz \
  --cache-out data/qm9_pairs_cache_v2 --plans-out data/qm9_pairs_plans_v2 \
  --gap-unit ha --workers 12
$PY scripts/data/check_pairs_cache.py --cache data/qm9_pairs_cache_v2 \
  --plans data/qm9_pairs_plans_v2 | tail -1
$PY scripts/eval/basin_calib.py --plans data/qm9_pairs_plans_v2 \
  --out runs/basin_calib_qm9_v2.json | grep -E "^\[conj|^\[spsp|^\[sp2sp3|^\[ring" || true

echo "== convert M3D v2 =="
$PY scripts/data/pairs_to_cache.py --pairs data/m3d_pairs/m3d_all.jsonl.gz \
  --cache-out data/m3d_pairs_cache_v2 --plans-out data/m3d_pairs_plans_v2 \
  --gap-unit ev --workers 12
$PY scripts/data/check_pairs_cache.py --cache data/m3d_pairs_cache_v2 \
  --plans data/m3d_pairs_plans_v2 | tail -1
$PY scripts/eval/basin_calib.py --plans data/m3d_pairs_plans_v2 \
  --out runs/basin_calib_m3d_v2.json | grep -E "^\[conj|^\[spsp|^\[sp2sp3|^\[ring" || true

echo "== swap =="
for d in qm9 m3d; do
  mv data/${d}_pairs_cache data/${d}_pairs_cache_oldcenters
  mv data/${d}_pairs_plans data/${d}_pairs_plans_oldcenters
  mv data/${d}_pairs_cache_v2 data/${d}_pairs_cache
  mv data/${d}_pairs_plans_v2 data/${d}_pairs_plans
  rm -rf data/${d}_pairs_cache_oldcenters data/${d}_pairs_plans_oldcenters
done
echo "QM9+M3D RECONVERT DONE"
