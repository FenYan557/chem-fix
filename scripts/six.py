# -*- coding: utf-8 -*-
"""3090 小服务器（gpu-server-3，frp-six.com:35187 lichongrong）SSH runner。

  python scripts/six.py "<remote command>"

仿 m3d/sshx.py：长命令、实时输出、无 exec 超时。
"""
import sys
import time

import paramiko

HOST, PORT, USER, PW = "frp-six.com", 35187, "lichongrong", "1"


def client():
    """隧道不稳定（实测 ~50% 首连被拒），重试 6 次、间隔 10s。"""
    last = None
    for attempt in range(6):
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            cli.connect(HOST, port=PORT, username=USER, password=PW,
                        timeout=30, banner_timeout=60, auth_timeout=30)
            return cli
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"[conn {attempt + 1}/6] {type(e).__name__}", flush=True)
            time.sleep(10)
    raise last


def main() -> None:
    cli = client()
    _, out, err = cli.exec_command(sys.argv[1], get_pty=False)
    t0 = time.time()
    for line in iter(out.readline, ""):
        print("[%6.0fs] %s" % (time.time() - t0, line), end="", flush=True)
    rc = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    if e.strip():
        print("[stderr]\n" + e, file=sys.stderr)
    print("[rc=%d]" % rc)
    cli.close()


if __name__ == "__main__":
    main()
