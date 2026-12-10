# collect_upload.ps1 —— 阶段 0b pairs 收取 + ModelScope 上传一条龙（goal-f0b5144e）
# 用法（在 E:\deeplearn\创新创业 下）：
#   pwsh chem-fix\scripts\collect_upload.ps1 -Only pcq      # 只收 PCQ
#   pwsh chem-fix\scripts\collect_upload.ps1 -Only m3d      # 只收 M3D
#   pwsh chem-fix\scripts\collect_upload.ps1 -Only verify   # 只验证仓库四方齐全
# 前置：$env:MODELSCOPE_API_TOKEN 已设（ms- 开头，见对话记录）。
# A100 走 m3d/sshx.py（M3D_SSH_PORT=20301，CWD=Chem-dbscan）；
# 3090 走 chem-fix/scripts/six_get.py（frp-six，隧道抖动 -> 自带重试）。
param([ValidateSet("pcq","m3d","verify")] [string]$Only = "pcq")

$ErrorActionPreference = "Stop"
$PY = "E:\anconda\envs\deeplearn\python.exe"
$ROOT = "E:\deeplearn\创新创业"
$CF = Join-Path $ROOT "chem-fix"
$STAGE = Join-Path $CF "data\upload_staging"
$env:M3D_SSH_PORT = "20301"
$env:PYTHONIOENCODING = "utf-8"

function Verify-Repo {
    # 四方齐全判据：README.md + qm9_pairs/ + pcq_pairs/ + m3d_pairs/
    $tree = & $PY -c "import json,urllib.request; print(urllib.request.urlopen('https://www.modelscope.cn/api/v1/datasets/Fenyan557/rdk/repo/tree?Revision=master&Root=/').read().decode())"
    $names = ($tree | ConvertFrom-Json).Data.Files | ForEach-Object { $_.Path }
    foreach ($want in @("README.md", "qm9_pairs", "pcq_pairs", "m3d_pairs")) {
        $hit = $names | Where-Object { $_ -like "*$want*" } | Select-Object -First 1
        if ($hit) { Write-Host "[OK] 仓库存在: $want" } else { Write-Host "[MISS] 仓库缺: $want"; exit 1 }
    }
    Write-Host "[verify] 四方齐全"
}

switch ($Only) {
  "pcq" {
    # ---- A100 PCQ 产物 ----
    Push-Location (Join-Path $ROOT "Chem-dbscan")
    & $PY m3d\sshx.py "tail -3 ~/yangsensen/chem-fix/runs/all_pairs.log; grep -c 'M3D SKIPPED' ~/yangsensen/chem-fix/runs/all_pairs.log"
    New-Item -ItemType Directory -Force (Join-Path $STAGE "pcq_pairs") | Out-Null
    & $PY m3d\sftp_get.py /home/donghui/yangsensen/chem-fix/data/pcq_pairs/train.jsonl.gz (Join-Path $STAGE "pcq_pairs\train.jsonl.gz")
    & $PY m3d\sftp_get.py /home/donghui/yangsensen/chem-fix/data/pcq_pairs/train_stats.json (Join-Path $STAGE "pcq_pairs\train_stats.json")
    Pop-Location
    & $PY (Join-Path $CF "scripts\ms_upload.py") --local-dir (Join-Path $STAGE "pcq_pairs") --path-in-repo pcq_pairs
    Verify-Repo
  }
  "m3d" {
    # ---- 3090 M3D 产物（7 片） ----
    & $PY (Join-Path $CF "scripts\six.py") "tail -3 /home/lichongrong/chem-fix/runs/m3d_pairs.log; ls -la /home/lichongrong/chem-fix/data/m3d_pairs/"
    New-Item -ItemType Directory -Force (Join-Path $STAGE "m3d_pairs") | Out-Null
    foreach ($k in 0..6) {
      & $PY (Join-Path $CF "scripts\six_get.py") "/home/lichongrong/chem-fix/data/m3d_pairs/train$k.jsonl.gz" (Join-Path $STAGE "m3d_pairs\train$k.jsonl.gz")
      & $PY (Join-Path $CF "scripts\six_get.py") "/home/lichongrong/chem-fix/data/m3d_pairs/train$k_stats.json" (Join-Path $STAGE "m3d_pairs\train$k_stats.json")
    }
    & $PY (Join-Path $CF "scripts\ms_upload.py") --local-dir (Join-Path $STAGE "m3d_pairs") --path-in-repo m3d_pairs
    Verify-Repo
  }
  "verify" { Verify-Repo }
}
