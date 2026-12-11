#!/bin/bash
# PCQ 用数据校准后的中心表重转 cache+plans（v2 目录），校验后切换
set -euo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python

echo "== convert PCQ v2 =="
$PY scripts/data/pairs_to_cache.py --pairs data/pcq_pairs/train.jsonl.gz \
  --cache-out data/pcq_pairs_cache_v2 --plans-out data/pcq_pairs_plans_v2 \
  --gap-unit ev --workers 16

echo "== check =="
$PY scripts/data/check_pairs_cache.py --cache data/pcq_pairs_cache_v2 \
  --plans data/pcq_pairs_plans_v2 | tail -1

echo "== calib verify =="
$PY scripts/eval/basin_calib.py --plans data/pcq_pairs_plans_v2 \
  --out runs/basin_calib_pcq_v2.json | grep -E "^\[conj|^\[spsp|^\[sp2sp3|盆地"

echo "== swap =="
mv data/pcq_pairs_cache data/pcq_pairs_cache_oldcenters
mv data/pcq_pairs_plans data/pcq_pairs_plans_oldcenters
mv data/pcq_pairs_cache_v2 data/pcq_pairs_cache
mv data/pcq_pairs_plans_v2 data/pcq_pairs_plans
rm -rf data/pcq_pairs_cache_oldcenters data/pcq_pairs_plans_oldcenters
echo "PCQ RECONVERT DONE"
