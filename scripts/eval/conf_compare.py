#!/usr/bin/env python
"""RDKit vs DFT 两构象完整几何差距对比（12-09 用户"对比两种构象差距有多少"）。
逐分子算：① Kabsch 全局 RMSD（重原子/全原子）② 键长差 ③ 键角差 ④ 扭转差
（wrap180，按杂化分组）⑤ 环褶皱离面 RMS 差。补 §61 欠的键长键角误差。
用法：python scripts/eval/conf_compare.py --limit 2643 --out data/pcq/conf_compare.json
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_audit import (F_HYBRID, B_RING, HYBRID_SP, HYBRID_SP2, HYBRID_SP3,
                         fit_plane, quad_tau, wrap180)
from plane_census import find_rings

_HNAME = {HYBRID_SP: "sp", HYBRID_SP2: "sp2", HYBRID_SP3: "sp3"}


def kabsch_rmsd(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    Pr = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((Pr - Qc) ** 2, axis=1))))


def bond_len(pos, i, j):
    return float(np.linalg.norm(pos[i] - pos[j]))


def bond_ang(pos, i, j, k):
    u = pos[i] - pos[j]; v = pos[k] - pos[j]
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return None
    c = float(np.clip((u @ v) / (nu * nv), -1, 1))
    return float(np.degrees(np.arccos(c)))


def pct(x):
    x = np.asarray(x)
    if not len(x):
        return {}
    return {"mean": round(float(x.mean()), 4),
            "p50": round(float(np.percentile(x, 50)), 4),
            "p90": round(float(np.percentile(x, 90)), 4),
            "p99": round(float(np.percentile(x, 99)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--limit", type=int, default=2643)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--out", default="data/pcq/conf_compare.json")
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    d_off = np.concatenate([[0], np.cumsum(side["n_atoms"])]).astype(np.int64)
    atom_off = arr["atom_offsets"]
    n_rows = len(atom_off) - 1
    rows = [r for r in range(n_rows) if r % args.val_mod == 1]
    if args.limit:
        rows = rows[:args.limit]

    sa = np.load(os.path.join(args.plans, "stretch_atoms.npy"))
    soff = np.load(os.path.join(args.plans, "stretch_offsets.npy"))
    aa = np.load(os.path.join(args.plans, "angle_atoms.npy"))
    aoff = np.load(os.path.join(args.plans, "angle_offsets.npy"))
    qa = np.load(os.path.join(args.plans, "quad_atoms.npy"))
    qoff = np.load(os.path.join(args.plans, "quad_offsets.npy"))

    rmsd_h, rmsd_a = [], []
    dl_all, dl_hh = [], []
    da_all = []
    dt_all = {}
    puck_r, puck_d, puck_diff = [], [], []

    for idx, row in enumerate(rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        pos_r = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64)
        n = len(z)
        heavy = z > 1
        hybrid = af[:, F_HYBRID]
        if heavy.sum() >= 3:
            rmsd_h.append(kabsch_rmsd(pos_r[heavy], pos_d[heavy]))
        if n >= 3:
            rmsd_a.append(kabsch_rmsd(pos_r, pos_d))

        for si in range(int(soff[row]), int(soff[row + 1])):
            i, j = int(sa[si, 0]), int(sa[si, 1])
            if max(i, j) >= n:
                continue
            dl = abs(bond_len(pos_r, i, j) - bond_len(pos_d, i, j))
            dl_all.append(dl)
            if z[i] > 1 and z[j] > 1:
                dl_hh.append(dl)
        for ai in range(int(aoff[row]), int(aoff[row + 1])):
            i, j, k = (int(x) for x in aa[ai])
            if max(i, j, k) >= n:
                continue
            ar, ad = bond_ang(pos_r, i, j, k), bond_ang(pos_d, i, j, k)
            if ar is not None and ad is not None:
                da_all.append(abs(ar - ad))
        for qi in range(int(qoff[row]), int(qoff[row + 1])):
            a, f, r, d = (int(x) for x in qa[qi])
            if max(a, f, r, d) >= n:
                continue
            tr, td = quad_tau(pos_r, (a, f, r, d)), quad_tau(pos_d, (a, f, r, d))
            if tr is None or td is None:
                continue
            hf = _HNAME.get(int(hybrid[f]), "?")
            hr = _HNAME.get(int(hybrid[r]), "?")
            key = "-".join(sorted([hf, hr]))
            dt_all.setdefault(key, []).append(abs(wrap180(td - tr)))

        adj = [[] for _ in range(n)]
        bp = np.asarray(arr["bond_pairs"][int(arr["bond_offsets"][row]):
                                        int(arr["bond_offsets"][row + 1])])
        for a, b in bp:
            adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
        for cyc in find_rings(adj, n):
            if len(cyc) < 4:
                continue
            _n, rr, _ip = fit_plane(pos_r, cyc)
            _nd, rd, _ipd = fit_plane(pos_d, cyc)
            puck_r.append(rr); puck_d.append(rd)
            puck_diff.append(abs(rd - rr))
        if (idx + 1) % 500 == 0:
            print(f"[compare] {idx+1}/{len(rows)}", flush=True)

    dt_sum = {k: {"n": len(v), **pct(v)} for k, v in
              sorted(dt_all.items(), key=lambda kv: -len(kv[1]))}
    summary = {
        "molecules": len(rows),
        "rmsd_heavy_A": pct(rmsd_h),
        "rmsd_all_A": pct(rmsd_a),
        "bond_len_diff_A": {"all": pct(dl_all), "heavy_heavy": pct(dl_hh)},
        "bond_angle_diff_deg": pct(da_all),
        "torsion_diff_deg_by_hybrid": dt_sum,
        "torsion_diff_deg_all": pct([x for v in dt_all.values() for x in v]),
        "ring_offplane_rms_A": {"rdkit": pct(puck_r), "dft": pct(puck_d),
                                "abs_diff": pct(puck_diff)},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()