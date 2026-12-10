#!/usr/bin/env bash
# QM9 训练样本构建（阶段 0b，排在 PCQ/M3D 主链之后）：13.4 万，~半小时。
# 用法：一般由 run_after_allpairs.sh 等待主链结束后自动启动。
set -uo pipefail
cd ~/yangsensen/chem-fix
PY=~/yangsensen/venvs/demol/bin/python
QM9=/home/donghui/yangsensen/chem-lora/demol_qm9/data/qm9
mkdir -p data/qm9_pairs
$PY scripts/data/build_training_pairs.py \
  --source qm9 --sdf $QM9/qm9.sdf --labels $QM9/qm9.sdf.csv \
  --pairs-out data/qm9_pairs/train.jsonl.gz \
  --stats-out data/qm9_pairs/train_stats.json \
  --n-conf 16 --workers 28
echo "QM9 DONE $(date)"
