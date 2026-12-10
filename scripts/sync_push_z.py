#!/usr/bin/env python
"""把 chem-fix 代码同步到 z 服务器（tar + SFTP + 远端解包）。

  python scripts/sync_push_z.py

只传代码（demol/ scripts/ vendor/gotennet/gotennet/ docs/ README
requirements.txt），不传 .git / runs / data 缓存 / __pycache__。
远端落 ~/yangsensen/chem-fix（家目录 /home/donghui）。
"""
from __future__ import annotations

import io
import os
import sys
import tarfile

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.environ.get("SSHX_DIR",
                                  r"E:\deeplearn\创新创业\Chem-dbscan\m3d"))
import sshx  # noqa: E402

REMOTE_DIR = "~/yangsensen/chem-fix"

PATHS = [
    "demol",
    "scripts",
    os.path.join("vendor", "gotennet", "gotennet"),
    os.path.join("vendor", "gotennet", "pyproject.toml"),
    os.path.join("vendor", "gotennet", "README.md"),
    "docs",
    "README.md",
    "requirements.txt",
]


def _pack() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in PATHS:
            src = os.path.join(ROOT, rel)
            if not os.path.exists(src):
                print(f"[warn] 缺 {rel}，跳过")
                continue
            if os.path.isdir(src):
                for dirpath, dirnames, filenames in os.walk(src):
                    dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                    for fn in filenames:
                        if fn.endswith((".pyc", ".pyo")):
                            continue
                        full = os.path.join(dirpath, fn)
                        tar.add(full, os.path.relpath(full, ROOT))
            else:
                tar.add(src, rel)
    return buf.getvalue()


def main() -> None:
    payload = _pack()
    print(f"[info] tar 包 {len(payload) / 1e6:.1f} MB")
    cli = sshx.client()
    sftp = cli.open_sftp()
    remote_tgz = "/home/donghui/yangsensen/chem-fix_sync.tgz"
    with sftp.open(remote_tgz, "wb") as fh:
        fh.write(payload)
    sftp.close()
    cmd = (f"mkdir -p {REMOTE_DIR} && cd {REMOTE_DIR} && "
           f"tar xzf {remote_tgz} && "
           f"find . -name __pycache__ -type d -exec rm -rf {{}} + 2>/dev/null; "
           f"echo SYNC_OK && ls")
    _, out, err = cli.exec_command(cmd, timeout=120)
    print(out.read().decode("utf-8", "replace"))
    e = err.read().decode("utf-8", "replace")
    if e.strip():
        print("[stderr]", e, file=sys.stderr)
    cli.close()


if __name__ == "__main__":
    main()
