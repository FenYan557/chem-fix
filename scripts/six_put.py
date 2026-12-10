# -*- coding: utf-8 -*-
"""SFTP upload helper for gpu-server-3 (frp-six.com:35187 lichongrong)。

  python scripts/six_put.py <local_file> <remote_abs_path>
"""
import os
import sys

import paramiko

HOST, PORT, USER, PW = "frp-six.com", 35187, "lichongrong", "1"


def main() -> None:
    local, remote = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from six import client
    cli = client()
    sftp = cli.open_sftp()
    sftp.put(local, remote)
    sftp.close()
    cli.close()
    print(f"uploaded {local} -> {remote} ({os.path.getsize(local)} bytes)")


if __name__ == "__main__":
    main()
