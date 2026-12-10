#!/usr/bin/env bash
# QM9 训练样本构建（阶段 0b）——gpu-server-3（frp-six.com，lichongrong 账户）版。
# 复用 yangsensen 的 conda 环境（rdkit 2026.09.2 + numpy + networkx 已验证可用）。
# 用法：tmux new -d -s qm9pairs 'bash ~/chem-fix/runs/run_qm9_pairs_six.sh'
set -uo pipefail
cd ~/chem-fix
PY=/mnt/data/yangsensen/envs/yangsensen/bin/python
mkdir -p data/qm9_pairs
$PY scripts/data/build_training_pairs.py \
  --source qm9 --sdf data/qm9/qm9.sdf --labels data/qm9/qm9.sdf.csv \
  --pairs-out data/qm9_pairs/train.jsonl.gz \
  --stats-out data/qm9_pairs/train_stats.json \
  --n-conf 16 --workers 28
echo "QM9 DONE $(date)"
