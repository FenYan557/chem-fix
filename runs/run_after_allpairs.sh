#!/usr/bin/env bash
# 等待主链 tmux 会话 allpairs 结束后自动跑 QM9（避免抢 32 核）。
# 用法：tmux new -d -s qm9wait 'bash ~/yangsensen/chem-fix/runs/run_after_allpairs.sh'
set -uo pipefail
while tmux has-session -t allpairs 2>/dev/null; do
  sleep 300
done
cd ~/yangsensen/chem-fix
bash runs/run_qm9_pairs.sh
echo "FOLLOWUP ALL DONE $(date)"
