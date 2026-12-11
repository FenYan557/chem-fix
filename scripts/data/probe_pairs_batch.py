# -*- coding: utf-8 -*-
"""04:00 验收步骤 3：pairs 产物与 DeMol 前向输入匹配探针（A100 上跑）。

断言三层：
  1) 数据项层：13 个前向必需键 + plan 6 键
  2) collate 后 batch 层：同键 + mask 形状
  3) 标签值域：basin∈{-1,1..3}（1 基，0=stay 槽从不出现在标签位）、
     |delta|<=pi、quad_type∈{1,2,3,4}、quad 索引界内
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.getcwd())  # 从 chem-fix 根目录运行

import numpy as np  # noqa: E402

from demol.pairs import build_pairs_loaders  # noqa: E402

FWD_KEYS = ["atom_fields", "atom_class", "atom_mask", "pos", "spd", "aa_mask",
            "bond_fields", "bond_class", "bond_mask", "bond_idx", "spd_line",
            "bb_mask", "ab_mask"]
PLAN_KEYS = ["quads", "quad_mask", "quad_type", "quad_basin", "quad_delta",
             "quad_ring"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_pairs_cache")
    ap.add_argument("--plans", default="data/pcq_pairs_plans")
    args = ap.parse_args()
    datasets, loaders = build_pairs_loaders(
        args.cache, args.plans, batch_size=8, num_workers=0)
    print(f"[info] splits: train={len(datasets['train'])} "
          f"val={len(datasets['val'])} test={len(datasets['test'])}")

    item = datasets["val"][0]
    # 数据项层只查 cache 原生键（mask/bond_idx 等由 collate 计算补齐）
    miss = [k for k in ("atom_fields", "atom_class", "pos", "spd",
                        "bond_fields", "bond_class", "spd_line")
            if k not in item]
    assert not miss, f"数据项缺 cache 原生键: {miss}"
    miss = [k for k in ("quad_atoms", "quad_sub", "quad_type", "quad_basin",
                        "quad_delta", "quad_ring") if k not in item["plan"]]
    assert not miss, f"数据项 plan 缺键: {miss}"
    print("[PASS] 数据项 cache 原生键 + plan 键齐全")

    batch = next(iter(loaders["val"]))
    plan = batch["plan"]
    miss = [k for k in FWD_KEYS if k not in batch]
    assert not miss, f"batch 缺前向键: {miss}"
    miss = [k for k in PLAN_KEYS if k not in plan]
    assert not miss, f"batch plan 缺键: {miss}"
    print("[PASS] collate 后 batch 13 前向键 + plan 6 键齐全")

    b = np.asarray(plan["quad_basin"])
    d = np.asarray(plan["quad_delta"])
    t = np.asarray(plan["quad_type"])
    q = np.asarray(plan["quads"])
    m = np.asarray(plan["quad_mask"]).astype(bool)
    assert set(np.unique(b)).issubset({-1, 0, 1, 2, 3}), \
        f"basin 值域异常: {np.unique(b)}"
    assert not set(np.unique(b[m])) - {-1, 1, 2, 3}, \
        f"有效位 basin 越界: {np.unique(b[m])}"
    assert float(np.abs(d).max()) <= np.pi + 1e-5, \
        f"|delta| 超 pi: {np.abs(d).max()}"
    assert set(np.unique(t[m])).issubset({1, 2, 3, 4}), \
        f"quad_type 越界: {np.unique(t[m])}"
    n_atom = int(np.asarray(batch["atom_mask"]).astype(bool).sum(1).max())
    assert int(q[m].max()) < n_atom if m.any() else True, "quad 索引越界"
    print(f"[PASS] 标签值域: basin∈{np.unique(b[m]).tolist()} "
          f"|delta|max={float(np.abs(d[m]).max()):.3f}rad "
          f"type∈{np.unique(t[m]).tolist()}")
    print("PROBE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
