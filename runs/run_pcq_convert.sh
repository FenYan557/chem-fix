#!/bin/bash
# PCQ pairs -> cache + plans（A100，PCQ pairs 构建收工后跑）
# pairs_to_cache.py / check_pairs_cache.py 已于 12-10 晚部署到本仓库。
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python
$PY scripts/data/pairs_to_cache.py \
  --pairs data/pcq_pairs/train.jsonl.gz \
  --cache-out data/pcq_pairs_cache --plans-out data/pcq_pairs_plans \
  --gap-unit ev --workers 24
$PY scripts/data/check_pairs_cache.py \
  --cache data/pcq_pairs_cache --plans data/pcq_pairs_plans
