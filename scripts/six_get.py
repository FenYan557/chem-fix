# -*- coding: utf-8 -*-
"""SFTP download helper for gpu-server-3 (frp-six.com:35187 lichongrong)。

  python scripts/six_get.py <remote_abs_path> <local_file>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from six import client  # noqa: E402


def main() -> None:
    remote, local = sys.argv[1], sys.argv[2]
    cli = client()
    sftp = cli.open_sftp()
    sftp.get(remote, local)
    sftp.close()
    cli.close()
    print(f"downloaded {remote} -> {local} ({os.path.getsize(local)} bytes)")


if __name__ == "__main__":
    main()
