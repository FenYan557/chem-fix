#!/usr/bin/env bash
# M3D 全量训练样本构建（阶段 0b）：7 个 parquet 顺序跑，28 workers。
# 用法：tmux new -d -s m3dpairs 'bash ~/yangsensen/chem-fix/runs/run_m3d_pairs.sh'
set -uo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python
mkdir -p data/m3d_pairs
for k in 0 1 2 3 4 5 6; do
  echo "==== train$k $(date) ===="
  $PY scripts/data/build_training_pairs.py \
    --source m3d --parquet data/m3d_parquet/train$k.parquet \
    --pairs-out data/m3d_pairs/train$k.jsonl.gz \
    --stats-out data/m3d_pairs/train${k}_stats.json \
    --n-conf 16 --workers 28
done
echo "ALL DONE $(date)"
