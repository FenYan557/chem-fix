#!/usr/bin/env bash
# 阶段 0b 全量顺序链：PCQ 优先（A1 主战场，~11h）-> M3D（~7.5h）。
# 用法：tmux new -d -s allpairs 'bash ~/yangsensen/chem-fix/runs/run_all_pairs.sh'
set -uo pipefail
cd ~/yangsensen/chem-fix
bash runs/run_pcq_pairs.sh
bash runs/run_m3d_pairs.sh
echo "PIPELINE ALL DONE $(date)"
