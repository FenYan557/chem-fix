# -*- coding: utf-8 -*-
"""anchor_dist_vs_tau.py —— 实测 τ 的几何意义：锚原子距离 |a···d| 随
扭转角 τ（训练器/corrector 口径）的变化曲线。

回答的问题：我们的约定里 0° 到底是两端近还是远？DFT 偏好近还是远？
  - RDKit 侧：cache pos 直接量每个平面的 (τ, |a−d|)
  - DFT 侧：τ_DFT = μ[basin−1]+δ（plans 精确重建），看 DFT 质量堆在
    曲线的哪一段

用法：
  python scripts/eval/anchor_dist_vs_tau.py --cache data/pcq_pairs_cache \
      --plans data/pcq_pairs_plans [--limit 200000]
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


def wrap_deg(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--limit", type=int, default=None, help="最多看多少分子")
    args = ap.parse_args()

    import torch  # 本地/服务器均有
    from demol.corrector import batch_torsion_cossin

    # --- load cache/plans (mmap) ---
    pos = np.load(os.path.join(args.cache, "pos.npy"), mmap_mode="r")
    aoff = np.load(os.path.join(args.cache, "atom_offsets.npy"), mmap_mode="r")
    quads = np.load(os.path.join(args.plans, "quad_atoms.npy"), mmap_mode="r")
    qoff = np.load(os.path.join(args.plans, "quad_offsets.npy"), mmap_mode="r")
    qtype = np.load(os.path.join(args.plans, "quad_type.npy"), mmap_mode="r")
    qbasin = np.load(os.path.join(args.plans, "quad_basin.npy"), mmap_mode="r")
    qdelta = np.load(os.path.join(args.plans, "quad_delta.npy"), mmap_mode="r")

    import ast
    tree = ast.parse(open(os.path.join(_ROOT, "demol", "geomhead.py"),
                         encoding="utf-8").read())
    tables = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(
                node.targets[0], ast.Name) \
                and node.targets[0].id in ("_BASIN_CENTERS",
                                           "RING_PUCKER_CENTERS_DEG"):
            tables[node.targets[0].id] = eval(compile(
                ast.Expression(node.value), "<gh>", "eval"),
                {"math": math, "PLANE_CONJ": 1, "PLANE_SPSP": 2,
                 "PLANE_SP2SP3": 3, "PLANE_RING": 4})
    centers = tables["_BASIN_CENTERS"]

    n_mol = len(aoff) - 1
    if args.limit:
        n_mol = min(n_mol, args.limit)

    # --- collect per-plane (tau_rdkit, dist, tau_dft, type) ---
    recs = {t: [[], [], []] for t in (1, 2, 3)}
    for row in range(n_mol):
        a0, a1 = int(aoff[row]), int(aoff[row + 1])
        q0, q1 = int(qoff[row]), int(qoff[row + 1])
        if q1 == q0:
            continue
        p = torch.from_numpy(np.asarray(pos[a0:a1], dtype=np.float32))
        q = torch.from_numpy(np.asarray(quads[q0:q1], dtype=np.int64))
        cos_t, sin_t = batch_torsion_cossin(p.unsqueeze(0), q.unsqueeze(0))
        tau = np.degrees(np.arctan2(sin_t[0].numpy(), cos_t[0].numpy()))
        pa = p.numpy()[q[:, 0].numpy()]
        pd_ = p.numpy()[q[:, 3].numpy()]
        dist = np.linalg.norm(pa - pd_, axis=-1)
        tt = np.asarray(qtype[q0:q1], dtype=np.int64)
        bb = np.asarray(qbasin[q0:q1], dtype=np.int64)
        dd = np.degrees(np.asarray(qdelta[q0:q1], dtype=np.float64))
        for t in (1, 2, 3):
            m = tt == t
            if not m.any():
                continue
            cs = np.degrees(np.asarray(centers[t], dtype=np.float64))
            tau_dft = np.full(m.sum(), np.nan)
            has = bb[m] > 0
            tau_dft[has] = wrap_deg(cs[bb[m][has] - 1] + dd[m][has])
            recs[t][0].append(tau[m]); recs[t][1].append(dist[m])
            recs[t][2].append(tau_dft)
        if (row + 1) % 200000 == 0:
            print(f"[info] {row+1}/{n_mol}", flush=True)

    bins = np.arange(-180, 181, 30)     # 30° 桶
    centers_b = (bins[:-1] + 15)
    names = {1: "conj", 2: "spsp", 3: "sp2sp3"}
    for t in (1, 2, 3):
        tau = np.concatenate(recs[t][0]); dist = np.concatenate(recs[t][1])
        tau_dft = np.concatenate(recs[t][2])
        print(f"\n== {names[t]} (n={len(tau)}) ==")
        print("τ(训练器口径)  |a···d|均值(RDKit实测)  RDKit样本占比  DFT质量占比")
        idx = np.digitize(tau, bins) - 1
        idx_dft = np.digitize(tau_dft[np.isfinite(tau_dft)], bins) - 1
        for k in range(len(bins) - 1):
            m = idx == k
            md = idx_dft == k
            if m.sum() < 5:
                continue
            print(f"  {centers_b[k]:+6.0f}deg  {dist[m].mean():6.2f} A"
                  f"            {m.mean():6.1%}       {md.mean():6.1%}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
