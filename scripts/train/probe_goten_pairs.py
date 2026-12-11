# -*- coding: utf-8 -*-
"""Track B（GotenTrack）× 真实 pairs batch 输入匹配探针（A100 上跑）。

检查：
  1. torch_geometric / vendor gotennet 可导入
  2. pairs batch 的键满足 GotenTrack 契约
     （pos/atom_mask/atom_class 或 z/bond_idx/bond_mask + plan quads/quad_mask/...）
  3. tiny GotenTrack 闭环前向：prop 有限、zero-init dtau≡0、坐标恒等
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.getcwd())  # 从 chem-fix 根目录运行

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_pairs_cache")
    ap.add_argument("--plans", default="data/pcq_pairs_plans")
    args = ap.parse_args()

    from demol.gotenet_track import vendor_importable
    if not vendor_importable():
        print("[SKIP] torch_geometric 不可用")
        return 2
    print("[PASS] torch_geometric + vendor gotennet 可导入")

    from demol.pairs import build_pairs_loaders
    datasets, loaders = build_pairs_loaders(
        args.cache, args.plans, batch_size=4, num_workers=0)
    batch = next(iter(loaders["val"]))
    plan = batch["plan"]
    need_b = ["pos", "atom_mask", "bond_idx", "bond_mask"]
    need_b += ["z"] if "z" in batch else ["atom_class"]
    miss = [k for k in need_b if k not in batch]
    assert not miss, f"batch 缺 GotenTrack 键: {miss}"
    miss = [k for k in ("quads", "quad_mask", "quad_type", "quad_basin",
                        "quad_delta", "quad_ring") if k not in plan]
    assert not miss, f"plan 缺键: {miss}"
    print("[PASS] pairs batch 键满足 GotenTrack 契约 "
          f"({'z' if 'z' in batch else 'atom_class'} 路径)")

    from demol.gotenet_track import (
        GotenTrack, GotenTrackConfig, _fresh_backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from demol.icfeat import ATOM_IC_WIDTH
    backbone = _fresh_backbone(n_atom_basis=64, n_interactions=2,
                               n_ic_feats=ATOM_IC_WIDTH(16),
                               max_num_neighbors=16)
    track = GotenTrack(backbone, GotenTrackConfig(
        head_hidden=64, n_classes=3)).to(device)
    batch = {k: v.to(device) if hasattr(v, "to") else v
             for k, v in batch.items()}
    plan = {k: v.to(device) if hasattr(v, "to") else v
            for k, v in plan.items()}

    out = track(batch, plan, n_rounds=2)
    assert torch.isfinite(out["prop"]).all(), "prop 非有限"
    dtau_max = max((float(d.abs().max()) for d in out["dtau_rounds"]),
                   default=0.0)
    drift = float((out["pos_final"] - batch["pos"]).abs().max())
    assert dtau_max < 1e-6, f"zero-init dtau 非零: {dtau_max:.2e}"
    assert drift < 1e-5, f"zero-init 坐标漂移: {drift:.2e}"
    print(f"[PASS] 真实 pairs batch 闭环前向: prop {tuple(out['prop'].shape)} "
          f"有限, zero-init dtau={dtau_max:.1e}, drift={drift:.1e}")
    print("GOTEN_PROBE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
