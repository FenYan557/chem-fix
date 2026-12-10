# -*- coding: utf-8 -*-
"""chem-fix pairs 产物上传 ModelScope 数据集仓库（轻量直传，无 DeMol 缓存预检）。

  set MODELSCOPE_API_TOKEN=ms-xxxx
  python scripts/ms_upload.py --local-dir data/upload_staging/qm9_pairs --path-in-repo qm9_pairs

token 只走环境变量或 --token 参数，不写进任何文件。
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--repo-id", default="Fenyan557/rdk")
    ap.add_argument("--path-in-repo", default="")
    ap.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN"))
    ap.add_argument("--commit-message", default=None)
    args = ap.parse_args()
    if not args.token:
        raise SystemExit("需要 --token 或环境变量 MODELSCOPE_API_TOKEN")
    if not os.path.isdir(args.local_dir):
        raise SystemExit(f"目录不存在：{args.local_dir}")

    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(args.token)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=args.local_dir,
        repo_type="dataset",
        path_in_repo=args.path_in_repo,
        commit_message=args.commit_message
        or f"upload {args.path_in_repo or os.path.basename(args.local_dir)}",
    )
    print("UPLOAD_OK")


if __name__ == "__main__":
    main()
