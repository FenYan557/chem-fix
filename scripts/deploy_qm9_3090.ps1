# 一键部署 QM9 任务到 3090 服务器（gpu-server-3，frp-fun.com:37392）。
# 前提：3090 的 frp 隧道已恢复（当前 2026-12-10 实测 37392 端口 TCP 拒绝）。
# 用法：powershell -File scripts\deploy_qm9_3090.ps1
$ErrorActionPreference = "Stop"
$HOST_3090 = "frp-fun.com"; $PORT_3090 = 37392; $USER_3090 = "yangsensen"
$RBASE = "/mnt/data/yangsensen"
$PY = "$RBASE/envs/yangsensen/bin/python"
$CF = "$RBASE/chem-fix"
$LOCAL = Split-Path $PSScriptRoot -Parent   # chem-fix 根目录

Write-Host "== 0. 探测隧道 =="
if (-not (Test-NetConnection $HOST_3090 -Port $PORT_3090 -WarningAction SilentlyContinue).TcpTestSucceeded) {
    Write-Host "隧道仍不可达，退出。"; exit 1
}

Write-Host "== 1. 上传代码包 + 数据包 =="
scp -P $PORT_3090 "$LOCAL\data\qm9\chemfix_qm9_code.tar.gz" "${USER_3090}@${HOST_3090}:$RBASE/"
scp -P $PORT_3090 "$LOCAL\data\qm9\qm9_sdf.tar.gz" "${USER_3090}@${HOST_3090}:$RBASE/"

Write-Host "== 2. 远端解包 + 环境检查 =="
ssh -p $PORT_3090 ${USER_3090}@${HOST_3090} @"
mkdir -p $CF/data/qm9 &&
cd $CF &&
tar xzf $RBASE/chemfix_qm9_code.tar.gz &&
tar xzf $RBASE/qm9_sdf.tar.gz -C data/qm9 &&
sed -i 's/\r$//' runs/run_qm9_pairs_3090.sh &&
$PY -c "import rdkit, numpy, networkx; print('env ok', rdkit.__version__)" ||
  $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple networkx
"@

Write-Host "== 3. 冒烟（500 条）=="
ssh -p $PORT_3090 ${USER_3090}@${HOST_3090} @"
cd $CF && $PY scripts/data/build_training_pairs.py \
  --source qm9 --sdf data/qm9/qm9.sdf --labels data/qm9/qm9.sdf.csv \
  --pairs-out data/qm9_pairs/smoke.jsonl.gz --stats-out data/qm9_pairs/smoke_stats.json \
  --n-conf 16 --workers 8 --limit 500 && cat data/qm9_pairs/smoke_stats.json
"@

Write-Host "== 4. tmux 全量起跑 =="
ssh -p $PORT_3090 ${USER_3090}@${HOST_3090} @"
tmux new -d -s qm9pairs 'bash $CF/runs/run_qm9_pairs_3090.sh > $CF/runs/qm9_pairs.log 2>&1' &&
sleep 20 && tmux ls && tail -3 $CF/runs/qm9_pairs.log
"@
Write-Host "== 部署完成。产物：$CF/data/qm9_pairs/train.jsonl.gz + train_stats.json（~0.5h）=="
