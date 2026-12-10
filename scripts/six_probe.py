# -*- coding: utf-8 -*-
"""frp-six.com:35187 (lichongrong) 单次探测：认证 + 硬件/环境盘点。
用法：python six_probe.py [密码]   默认试实验室惯例密码 '1'。
"""
import sys
import time

import paramiko

HOST, PORT, USER = "frp-six.com", 35187, "lichongrong"
PW = sys.argv[1] if len(sys.argv) > 1 else "1"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ok = False
for attempt in range(3):
    try:
        c.connect(HOST, port=PORT, username=USER, password=PW,
                  timeout=30, banner_timeout=60, auth_timeout=30)
        ok = True
        break
    except paramiko.AuthenticationException:
        print(f"[auth] 密码 '{PW}' 不对，需要问用户")
        sys.exit(2)
    except Exception as e:  # noqa: BLE001
        print(f"[try {attempt + 1}] {type(e).__name__}: {e}")
        time.sleep(30)
if not ok:
    sys.exit(1)

CMDS = (
    "hostname; whoami; nproc; "
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null; "
    "free -g | head -2; "
    "df -h / /mnt/data $HOME 2>/dev/null | sort -u; "
    "which tmux python3 pip3 conda 2>/dev/null; "
    "python3 -c 'import rdkit; print(\"rdkit\", rdkit.__version__)' 2>&1 | head -1; "
    "python3 --version 2>&1; "
    "echo HOME=$HOME; ls -la ~ | head -15"
)
_, out, err = c.exec_command(CMDS, timeout=60)
print(out.read().decode("utf-8", "replace"))
e = err.read().decode("utf-8", "replace")
if e.strip():
    print("[stderr]", e)
c.close()
print("SSH_OK")
