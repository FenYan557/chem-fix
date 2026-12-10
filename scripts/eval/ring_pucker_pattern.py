#!/usr/bin/env python
"""环褶皱"模式"差显式统计（12-09 用户"椅式/船式翻转的模式差，显式统计"）。
幅度差小≠模式差小：椅式翻转=离面位移向量 d→−d（幅度不变模式反）。逐饱和环
Kabsch 对齐 RDKit→DFT 环原子，投到 DFT 面法向得离面位移 d_R/d_D，算：
① 模式相关 corr(d_R,d_D)（+1同模式/−1翻转/0异模式）② 模式RMSD ③ 翻转/异模式占比
④ 按环尺寸分。回答"环褶皱模式差多不多"。
用法：python scripts/eval/ring_pucker_pattern.py --limit 2643 --out data/pcq/ring_pucker_pattern.json
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_audit import F_AROMATIC, fit_plane
from plane_census import find_rings


def kabsch(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return Pc @ R.T + Q.mean(0)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float((a @ b) / (na * nb))


def pct(x):
    x = np.asarray(x)
    if not len(x):
        return {}
    return {"mean": round(float(x.mean()), 4),
            "p50": round(float(np.percentile(x, 50)), 4),
            "p90": round(float(np.percentile(x, 90)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=2643)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--out", default="data/pcq/ring_pucker_pattern.json")
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "pos", "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    d_off = np.concatenate([[0], np.cumsum(side["n_atoms"])]).astype(np.int64)
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1
    rows = [r for r in range(n_rows) if r % args.val_mod == 1]
    if args.limit:
        rows = rows[:args.limit]

    by_size = {}     # size -> dict of lists
    all_corr, all_prmsd = [], []
    n_sat = n_flip = n_diff = n_same = 0

    for idx, row in enumerate(rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        pos_r = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64)
        n = len(z)
        arom = af[:, F_AROMATIC] == 2
        adj = [[] for _ in range(n)]
        for a, b in bp:
            adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
        for cyc in find_rings(adj, n):
            sz = len(cyc)
            if sz < 4 or all(bool(arom[c]) for c in cyc):
                continue    # 跳过芳香（平面）与3元环
            cyc = np.asarray(cyc)
            pr = kabsch(pos_r[cyc], pos_d[cyc])   # 对齐环
            n_D, rms_D, _ = fit_plane(pos_d, cyc)
            c_D = pos_d[cyc].mean(0)
            d_D = (pos_d[cyc] - c_D) @ n_D
            d_R = (pr - c_D) @ n_D
            cc = corr(d_R, d_D)
            prmsd = float(np.sqrt(np.mean((d_R - d_D) ** 2)))
            n_sat += 1
            all_corr.append(cc); all_prmsd.append(prmsd)
            if cc < -0.7:
                n_flip += 1; tag = "flip"
            elif cc > 0.7:
                n_same += 1; tag = "same"
            else:
                n_diff += 1; tag = "diff"
            st = by_size.setdefault(sz, {"corr": [], "prmsd": [],
                                         "n": 0, "flip": 0, "diff": 0, "same": 0})
            st["corr"].append(cc); st["prmsd"].append(prmsd)
            st["n"] += 1; st[tag] += 1
        if (idx + 1) % 500 == 0:
            print(f"[pucker] {idx+1}/{len(rows)}", flush=True)

    size_sum = {}
    for sz, st in sorted(by_size.items()):
        size_sum[sz] = {
            "n": st["n"],
            "flip_frac": round(st["flip"] / max(st["n"], 1), 3),
            "diff_frac": round(st["diff"] / max(st["n"], 1), 3),
            "same_frac": round(st["same"] / max(st["n"], 1), 3),
            "corr": pct(st["corr"]), "pattern_rmsd_A": pct(st["prmsd"]),
        }
    summary = {
        "molecules": len(rows), "saturated_rings_ge4": n_sat,
        "flip_frac(corr<-0.7)": round(n_flip / max(n_sat, 1), 3),
        "diff_frac(|corr|<=0.7)": round(n_diff / max(n_sat, 1), 3),
        "same_frac(corr>0.7)": round(n_same / max(n_sat, 1), 3),
        "pattern_corr_all": pct(all_corr),
        "pattern_rmsd_A_all": pct(all_prmsd),
        "by_size": size_sum,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()