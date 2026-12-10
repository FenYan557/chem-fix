#!/usr/bin/env bash
# QM9 训练样本构建（阶段 0b）——3090 服务器（gpu-server-3）版。
# 与 A100 的 run_qm9_pairs.sh 唯一差异：python 解释器与数据路径换到 /mnt/data。
# 用法：tmux new -d -s qm9pairs 'bash /mnt/data/yangsensen/chem-fix/runs/run_qm9_pairs_3090.sh'
set -uo pipefail
cd /mnt/data/yangsensen/chem-fix
PY=/mnt/data/yangsensen/envs/yangsensen/bin/python
mkdir -p data/qm9_pairs
$PY scripts/data/build_training_pairs.py \
  --source qm9 --sdf data/qm9/qm9.sdf --labels data/qm9/qm9.sdf.csv \
  --pairs-out data/qm9_pairs/train.jsonl.gz \
  --stats-out data/qm9_pairs/train_stats.json \
  --n-conf 16 --workers 28
echo "QM9 DONE $(date)"
