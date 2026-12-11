# -*- coding: utf-8 -*-
"""basin_calib.py —— 用 pairs plans 里的 (type, basin, delta) 统计经验
τ_DFT 分布，校准 geomhead 的盆地中心先验。

原理：标签生成时 cls = argmin|wrap(τ_DFT − μ_c)|、δ = wrap(τ_DFT − μ_cls)，
故 τ_DFT ≡ wrap(μ[basin−1] + δ) 被精确保留（转换器自校验红线 0.05°）。
对每类面：
  - 画 τ_DFT 圆周直方图（1° 桶），看经验峰位 vs 先验中心
  - 每盆地报 δ 的均值/标准差：均值系统性偏离 0 ⇒ 中心该往那边挪
    建议中心 = wrap(μ_c + mean δ)（Voronoi 截断造成的偏差在边缘，均值法
    对主峰仍是有用的一阶校准信号）
  - ④ 环按环尺寸分开，校准皱褶半角 |τ| 均值
纯 numpy + AST 读 geomhead 词表（免 torch）。

用法：
  python scripts/eval/basin_calib.py --plans data/pcq_pairs_plans \
      --out runs/basin_calib_pcq.json
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_GEOMHEAD = os.path.join(_ROOT, "demol", "geomhead.py")

_TYPE_NAME = {1: "conj", 2: "spsp", 3: "sp2sp3", 4: "ring"}


def _geomhead_tables():
    """AST 解析 geomhead.py 的 _BASIN_CENTERS / RING_PUCKER_CENTERS_DEG
    （单一权威源，避免拷贝漂移）。"""
    tree = ast.parse(open(_GEOMHEAD, encoding="utf-8").read())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("_BASIN_CENTERS", "RING_PUCKER_CENTERS_DEG"):
                # 词表含 math.pi 表达式：带 math 命名空间求值（自家源码，安全）
                expr = ast.Expression(node.value)
                out[name] = eval(compile(expr, "<geomhead>", "eval"),
                                 {"math": math, "PLANE_CONJ": 1,
                                  "PLANE_SPSP": 2, "PLANE_SP2SP3": 3,
                                  "PLANE_RING": 4})
    return out["_BASIN_CENTERS"], out["RING_PUCKER_CENTERS_DEG"]


def wrap_deg(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def circ_mean_deg(angles_deg):
    r = np.deg2rad(angles_deg)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    centers_rad, ring_mag = _geomhead_tables()
    centers_deg = {t: [float(np.degrees(c)) for c in cs]
                   for t, cs in centers_rad.items()}

    qtype = np.load(os.path.join(args.plans, "quad_type.npy"), mmap_mode="r")
    qbasin = np.load(os.path.join(args.plans, "quad_basin.npy"), mmap_mode="r")
    qdelta = np.load(os.path.join(args.plans, "quad_delta.npy"), mmap_mode="r")
    qring = np.load(os.path.join(args.plans, "quad_ring.npy"), mmap_mode="r")

    report = {}
    print(f"[info] plans={args.plans} 总平面 {len(qtype)}", flush=True)

    for t in (1, 2, 3):
        m = (np.asarray(qtype) == t) & (np.asarray(qbasin) > 0)
        b = np.asarray(qbasin)[m].astype(np.int64)
        d = np.degrees(np.asarray(qdelta)[m].astype(np.float64))
        cs = centers_deg[t]
        tau = wrap_deg(np.asarray(cs)[b - 1] + d)
        hist, edges = np.histogram(tau, bins=360, range=(-180.0, 180.0))
        peak_deg = float((edges[:-1] + 0.5)[hist.argmax()])
        classes = {}
        for ci, c in enumerate(cs, start=1):
            mc = b == ci
            if not mc.any():
                continue
            dd = d[mc]
            classes[str(ci)] = {
                "center_prior_deg": c,
                "frac": round(float(mc.mean()), 4),
                "delta_mean_deg": round(float(dd.mean()), 2),
                "delta_std_deg": round(float(dd.std()), 2),
                "suggested_center_deg": round(
                    float(wrap_deg(c + dd.mean())), 2),
            }
        report[_TYPE_NAME[t]] = {
            "n": int(m.sum()), "prior_centers_deg": cs,
            "hist_peak_deg": peak_deg, "classes": classes}
        print(f"[{_TYPE_NAME[t]}] n={int(m.sum())} 先验={cs} "
              f"直方图峰={peak_deg:.0f}°", flush=True)
        for ci, s in classes.items():
            print(f"  盆地{ci}: 占比 {s['frac']:.1%} "
                  f"δ={s['delta_mean_deg']:+.2f}±{s['delta_std_deg']:.2f}° "
                  f"建议中心 {s['suggested_center_deg']:+.1f}°", flush=True)

    # ④ 环：按尺寸校准皱褶半角
    m = (np.asarray(qtype) == 4) & (np.asarray(qbasin) > 0)
    if m.any():
        b = np.asarray(qbasin)[m].astype(np.int64)
        d = np.degrees(np.asarray(qdelta)[m].astype(np.float64))
        rs = np.asarray(qring)[m].astype(np.int64)
        ring_rep = {}
        for size, mag_prior in sorted(ring_mag.items()):
            ms = rs == size
            if not ms.any():
                continue
            # basin 1→+mag, 2→−mag；τ 幅度 = |mag·sign + δ|
            sign = np.where(b[ms] == 1, 1.0, -1.0)
            amp = np.abs(wrap_deg(sign * mag_prior + d[ms]))
            ring_rep[str(size)] = {
                "prior_mag_deg": mag_prior, "n": int(ms.sum()),
                "empirical_mag_mean_deg": round(float(amp.mean()), 2),
                "empirical_mag_p50_deg": round(float(np.median(amp)), 2),
            }
            print(f"[ring{size}] n={int(ms.sum())} 先验半角 {mag_prior}° "
                  f"经验 |τ| 均值 {amp.mean():.1f}° 中位 "
                  f"{np.median(amp):.1f}°", flush=True)
        report["ring"] = ring_rep

    out = args.out or f"runs/basin_calib_{os.path.basename(args.plans.rstrip('/'))}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"[info] 报告 -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
