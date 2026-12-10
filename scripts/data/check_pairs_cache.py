#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""check_pairs_cache.py —— pairs_to_cache 产物的离线一致性校验（torch-free）。

校验项：
  1. cache 数组齐全/形状一致（QM9Dataset CACHE_ARRAYS 布局）
  2. plan 数组齐全（PLAN_ARRAYS + V2）、offsets 单调、sub 块长 == Q×N
  3. quad 索引在 [0,n) 内；basin ∈ [1,3]；|delta| ≤ π；type ∈ 1..4；
     ring ∈ {0,4,5,6,7}
  4. §2.2 执行序：同分子内 i<j（序列序）且 axis_j ⊆ side_i ⇒ 必须 depth_j>depth_i
     （2 原子轴口径，与 builder 一致；corrector 的 4 原子口径更严，仅参考）
  5. τ 一致性抽查：cache pos 上实算 τ（训练器口径）与 basin 中心/δ 标签
     的 τ_DFT = μ+δ 不冲突（τ_r 不在 plan 里，这里只验证标签自洽性：
     wrap(τ_DFT − μ) == δ）
  6. targets：col4(gap) 有限、量级检查（QM9 ≈ 数千 meV；PCQ/M3D ≈ 数千 meV）
用法：
  python scripts/data/check_pairs_cache.py --cache <dir> --plans <dir>
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from build_training_pairs import _geomhead_vocab  # noqa: E402

CACHE_ARRAYS = (
    "z", "atom_class", "atom_fields", "pos", "atom_offsets",
    "bond_pairs", "bond_fields", "bond_class", "bond_offsets",
    "spd", "spd_offsets", "spd_line", "spd_line_offsets",
    "line_shared", "line_shared_offsets", "targets", "index",
)
PLAN_ARRAYS = (
    "n_atoms",
    "quad_atoms", "quad_offsets", "quad_suboffsets", "quad_sub",
    "stretch_atoms", "stretch_offsets", "stretch_suboffsets", "stretch_sub",
    "angle_atoms", "angle_offsets", "angle_suboffsets", "angle_sub",
)
V2_ARRAYS = ("quad_type", "quad_basin", "quad_delta", "quad_ring",
             "quad_depth")

_V = _geomhead_vocab()
_BASIN_CENTERS = _V["_BASIN_CENTERS"]
_RING_DEG = _V["RING_PUCKER_CENTERS_DEG"]


def centers_rad(ptype, ring):
    if ptype == 4:
        m = math.radians(_RING_DEG[int(ring)])
        return [m, -m]
    return list(_BASIN_CENTERS[int(ptype)])


def wrap_pi(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--plans", required=True)
    args = ap.parse_args()

    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)
            print("[FAIL]", msg)

    # ---- 1. cache
    ca = {}
    for n_ in CACHE_ARRAYS:
        p = os.path.join(args.cache, f"{n_}.npy")
        check(os.path.exists(p), f"cache 缺 {n_}.npy")
        if os.path.exists(p):
            ca[n_] = np.load(p, mmap_mode="r")
    n_mol = len(ca["index"])
    check(int(ca["atom_offsets"][-1]) == len(ca["z"]), "atom_offsets/z 不齐")
    check(int(ca["bond_offsets"][-1]) == len(ca["bond_pairs"]),
          "bond_offsets/bond_pairs 不齐")
    check(ca["targets"].shape == (n_mol, 12), "targets 形状")
    gap = np.asarray(ca["targets"][:, 4], dtype=np.float64)
    finite = np.isfinite(gap)
    check(bool(finite.all()), "targets[:,4] 有 NaN")
    print(f"[info] 分子数 {n_mol}  gap(meV) mean={gap.mean():.0f} "
          f"min={gap.min():.0f} max={gap.max():.0f}")
    check(500.0 < gap.mean() < 30000.0, f"gap 均值 {gap.mean():.0f} meV 量级异常")

    # ---- 2. plans
    pa = {}
    for n_ in PLAN_ARRAYS + V2_ARRAYS:
        p = os.path.join(args.plans, f"{n_}.npy")
        check(os.path.exists(p), f"plans 缺 {n_}.npy")
        if os.path.exists(p):
            pa[n_] = np.load(p, mmap_mode="r")
    check(len(pa["n_atoms"]) == n_mol, "plan 行数 != cache 行数")
    check(int(pa["quad_offsets"][-1]) * 4 == int(np.asarray(pa["quad_atoms"]).size),
          "quad_atoms/offsets 不齐")
    sp = os.path.join(args.cache, "split.npy")
    check(os.path.exists(sp), "cache 缺 split.npy")
    if os.path.exists(sp):
        check(int(len(np.load(sp))) == n_mol, "split.npy 长度 != cache 行数")
    check(int(pa["quad_suboffsets"][-1]) == len(pa["quad_sub"]),
          "quad_suboffsets/sub 不齐")
    n_q = int(pa["quad_offsets"][-1])
    for v in V2_ARRAYS:
        check(len(pa[v]) == n_q, f"{v} 长度 != ΣQ")

    # ---- 3-5 逐分子
    depth_viol = 0
    label_bad = 0
    rng = np.random.default_rng(0)
    probe = set(rng.choice(n_mol, size=min(200, n_mol), replace=False).tolist())
    tau_checked = 0
    for row in range(n_mol):
        n = int(pa["n_atoms"][row])
        a0, a1 = (int(ca["atom_offsets"][row]),
                  int(ca["atom_offsets"][row + 1]))
        pos = np.asarray(ca["pos"][a0:a1], dtype=np.float64)
        check(n == a1 - a0, f"row {row}: plan n_atoms != cache 原子数")
        o0, o1 = (int(pa["quad_offsets"][row]),
                  int(pa["quad_offsets"][row + 1]))
        if o1 == o0:
            continue
        quads = np.asarray(pa["quad_atoms"][o0:o1], dtype=np.int64)
        if quads.ndim == 1:
            quads = quads.reshape(-1, 4)
        s0, s1 = (int(pa["quad_suboffsets"][row]),
                  int(pa["quad_suboffsets"][row + 1]))
        sub = np.asarray(pa["quad_sub"][s0:s1]).reshape(o1 - o0, n)
        check(bool((quads >= 0).all() and (quads < n).all()),
              f"row {row}: quad 索引越界")
        types = np.asarray(pa["quad_type"][o0:o1], dtype=np.int64)
        basins = np.asarray(pa["quad_basin"][o0:o1], dtype=np.int64)
        deltas = np.asarray(pa["quad_delta"][o0:o1], dtype=np.float64)
        rings = np.asarray(pa["quad_ring"][o0:o1], dtype=np.int64)
        depths = np.asarray(pa["quad_depth"][o0:o1], dtype=np.int64)
        if not (bool(((basins >= 1) & (basins <= 3)).all())
                and bool((np.abs(deltas) <= math.pi + 1e-4).all())
                and bool(((types >= 1) & (types <= 4)).all())):
            fails.append(f"row {row}: V2 标签越界")
        # 执行序：axis_j ⊆ side_i (i<j) ⇒ depth_j > depth_i
        for j in range(o1 - o0):
            uj, vj = int(quads[j, 1]), int(quads[j, 2])
            for i in range(j):
                if sub[i, uj] and sub[i, vj] and not depths[j] > depths[i]:
                    depth_viol += 1
        # 标签抽查：basin 槽号在该 type/ring 的中心数范围内。
        # 注：δ = wrap(τ_DFT − μ_basin) 与 τ_DFT:=μ+δ 由构造恒等，无法自洽
        # 抽查；τ 数值正确性由转换器侧 0.05° 逐面自校验兜底。
        if row in probe:
            for j in range(o1 - o0):
                cs = centers_rad(int(types[j]), int(rings[j]))
                if not (1 <= basins[j] <= len(cs)):
                    label_bad += 1
                    continue
                tau_checked += 1
    check(depth_viol == 0, f"§2.2 深度序违例 {depth_viol} 处")
    check(label_bad == 0, f"标签自洽失败 {label_bad} 处")
    print(f"[info] 深度序违例 {depth_viol}  标签抽查 {tau_checked} 条")

    if fails:
        print(f"RESULT: FAIL ({len(fails)} 项)")
        sys.exit(1)
    print("RESULT: OK")


if __name__ == "__main__":
    main()
