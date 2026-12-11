# -*- coding: utf-8 -*-
"""basin_calib_jsonl.py —— 直接从 pairs jsonl 统计经验 τ_DFT 分布
（不依赖 plans，不依赖服务器；与 basin_calib.py 的 plans 版互为交叉验证）。

口径：jsonl 是 builder 约定（τ_pairs），训练器是 corrector 约定
（τ_trainer ≡ −τ_pairs）。本脚本输出统一转成**训练器口径**
（取负），与 basin_calib.py（plans 版）数字可直接对比。

τ_DFT = wrap(tau_r + d_tau)（记录内字段；d_tau 已 wrap）。
type: 1=conj 2=spsp 3=sp2sp3 4=ring；ring 另按 ring_size 分桶。

用法：
  python scripts/eval/basin_calib_jsonl.py --pairs data/.../train.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict

import numpy as np

_TYPE_NAME = {1: "conj", 2: "spsp", 3: "sp2sp3", 4: "ring"}


def wrap_deg(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # 训练器口径 τ_DFT（度），按类型收集；ring 另按尺寸
    tau_by_type = defaultdict(list)
    tau_ring = defaultdict(list)
    op = gzip.open if args.pairs.endswith(".gz") else open
    n_rec = n_plane = 0
    with op(args.pairs, "rt", encoding="utf-8") as fh:
        for line in fh:
            n_rec += 1
            if args.limit and n_rec > args.limit:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for p in rec.get("planes", []):
                t = int(p.get("type", 0))
                tau_d = p.get("tau_d", None)
                if tau_d is None and p.get("tau_r") is not None \
                        and p.get("d_tau") is not None:
                    tau_d = float(wrap_deg(
                        np.float64(p["tau_r"]) + np.float64(p["d_tau"])))
                if tau_d is None or t not in (1, 2, 3, 4):
                    continue
                tau = float(-np.float64(tau_d))       # -> 训练器口径
                tau = float(wrap_deg(np.float64(tau)))
                tau_by_type[t].append(tau)
                if t == 4:
                    tau_ring[int(p.get("ring_size", 0))].append(tau)
                n_plane += 1
            if n_rec % 200000 == 0:
                print(f"[info] {n_rec} 条 {n_plane} 平面", flush=True)

    print(f"[info] 共 {n_rec} 分子 {n_plane} 平面", flush=True)
    for t in (1, 2, 3):
        arr = np.asarray(tau_by_type.get(t, []))
        if not len(arr):
            continue
        hist, edges = np.histogram(arr, bins=360, range=(-180.0, 180.0))
        top = np.argsort(hist)[-6:][::-1]
        peaks = sorted(float(edges[i] + 0.5) for i in top if hist[i] > 0)
        print(f"[{_TYPE_NAME[t]}] n={len(arr)} 主峰(度): "
              f"{[f'{p:+.0f}' for p in peaks]}", flush=True)
        # 与各候选中心的贴近度（±15° 内占比）
        for c in (-180, -120, -90, -66, -60, -45, 0, 45, 60, 66, 90, 120, 180):
            frac = float((np.abs(wrap_deg(arr - c)) <= 15).mean())
            if frac > 0.02:
                print(f"    |τ-{c:+d}|≤15°: {frac:.1%}", flush=True)
    for size in sorted(tau_ring):
        arr = np.abs(np.asarray(tau_ring[size]))
        print(f"[ring{size}] n={len(arr)} |τ| 均值 {arr.mean():.1f}° "
              f"中位 {np.median(arr):.1f}° "
              f"幅度(|180|-|τ|口径) 均值 {float(180.0 - arr.mean()):.1f}°",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
