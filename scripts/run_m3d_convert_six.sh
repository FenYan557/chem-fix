#!/bin/bash
# M3D 七片 -> 单 cache 全链（3090，builder venv，SSSR 确定性红线）
set -euo pipefail
cd /home/lichongrong/chem-fix
PY=/mnt/data/yangsensen/envs/yangsensen/bin/python
echo "==== concat 7 shards ===="
cat data/m3d_pairs/train0.jsonl.gz data/m3d_pairs/train1.jsonl.gz \
    data/m3d_pairs/train2.jsonl.gz data/m3d_pairs/train3.jsonl.gz \
    data/m3d_pairs/train4.jsonl.gz data/m3d_pairs/train5.jsonl.gz \
    data/m3d_pairs/train6.jsonl.gz > data/m3d_pairs/m3d_all.jsonl.gz
ls -la data/m3d_pairs/m3d_all.jsonl.gz
echo "==== convert ===="
$PY scripts/data/pairs_to_cache.py \
    --pairs data/m3d_pairs/m3d_all.jsonl.gz \
    --cache-out data/m3d_pairs_cache --plans-out data/m3d_pairs_plans \
    --gap-unit ev --workers 16
echo "==== check ===="
$PY scripts/data/check_pairs_cache.py \
    --cache data/m3d_pairs_cache --plans data/m3d_pairs_plans
echo "==== probe ===="
$PY scripts/data/probe_pairs_batch.py \
    --cache data/m3d_pairs_cache --plans data/m3d_pairs_plans
echo "==== smoke tiny ===="
$PY scripts/train/smoke_pairs.py \
    --cache data/m3d_pairs_cache --plans data/m3d_pairs_plans \
    --batch-size 16 --steps 20 --num-workers 4 \
    --out-dir runs/smoke_pairs_m3d
echo "==== M3D CHAIN ALL DONE ===="
