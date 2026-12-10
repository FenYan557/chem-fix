#!/usr/bin/env bash
# PCQ 全量训练样本构建（阶段 0b）：SDF 直读 + canon 标签 join，28 workers。
# 前置：scripts/data/canonize_labels.py 已产出 data/pcq/pcq_labels_canon.csv。
# 用法：tmux new -d -s pcqpairs 'bash ~/yangsensen/chem-fix/runs/run_pcq_pairs.sh'
set -uo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python
PCQ=/home/donghui/yangsensen/chem-lora/demol_qm9/data/pcq
mkdir -p data/pcq_pairs
$PY scripts/data/build_training_pairs.py \
  --source pcq --sdf $PCQ/pcqm4m-v2-train.sdf \
  --labels data/pcq/pcq_labels_canon.csv \
  --pairs-out data/pcq_pairs/train.jsonl.gz \
  --stats-out data/pcq_pairs/train_stats.json \
  --n-conf 16 --workers 28
echo "ALL DONE $(date)"
