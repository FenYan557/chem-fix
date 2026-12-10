#!/usr/bin/env python
"""两构象差逐项全分解（12-09 用户"把两个构象差什么找出来逐个统计"）。
一次遍历算全部内坐标差并逐项分组：
① RMSD 重/全 ② 键长（按元素对/键级/重-重/X-H）③ 键角（按中心杂化/含H数HH/HX/XX）
④ 扭转（按杂化对，非环）⑤ OOP面外/金字塔化（按中心杂化，中心偏离邻居面）
⑥ 环褶皱（幅度+模式corr按尺寸）⑦ H取向（X-H扭转按O/N/C）。
用法：python scripts/eval/conf_decompose.py --limit 2643 --out data/pcq/conf_decompose.json
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_audit import (F_HYBRID, F_AROMATIC, B_TYPE, B_RING,
                         HYBRID_SP, HYBRID_SP2, HYBRID_SP3,
                         fit_plane, quad_tau, wrap180)
from plane_census import find_rings

_HNAME = {HYBRID_SP: "sp", HYBRID_SP2: "sp2", HYBRID_SP3: "sp3"}
_SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 16: "S", 17: "Cl", 35: "Br"}
_ORD = {1: "single", 2: "double", 3: "triple", 4: "aromatic"}


def kabsch_rmsd(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, 1))))


def kabsch_align(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return Pc @ R.T + Q.mean(0)


def bond_ang(pos, i, j, k):
    u = pos[i] - pos[j]; v = pos[k] - pos[j]
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip((u @ v) / (nu * nv), -1, 1))))


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a @ b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


def pct(x):
    x = np.asarray(x)
    if not len(x):
        return {}
    return {"n": len(x), "mean": round(float(x.mean()), 4),
            "p50": round(float(np.percentile(x, 50)), 4),
            "p90": round(float(np.percentile(x, 90)), 4)}


def grp(d, key, val):
    d.setdefault(key, []).append(val)


def summarize(d):
    return {k: pct(v) for k, v in sorted(d.items(), key=lambda kv: -len(kv[1]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--limit", type=int, default=2643)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--out", default="data/pcq/conf_decompose.json")
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    d_off = np.concatenate([[0], np.cumsum(side["n_atoms"])]).astype(np.int64)
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1
    rows = [r for r in range(n_rows) if r % args.val_mod == 1][:args.limit]

    sa = np.load(os.path.join(args.plans, "stretch_atoms.npy"))
    soff = np.load(os.path.join(args.plans, "stretch_offsets.npy"))
    aa = np.load(os.path.join(args.plans, "angle_atoms.npy"))
    aoff = np.load(os.path.join(args.plans, "angle_offsets.npy"))
    qa = np.load(os.path.join(args.plans, "quad_atoms.npy"))
    qoff = np.load(os.path.join(args.plans, "quad_offsets.npy"))

    rmsd_h, rmsd_a = [], []
    dl_elem, dl_ord, dl_hh, dl_xh = {}, {}, [], []
    da_hyb, da_hcnt = {}, {}
    dt_hyb = {}
    oop_hyb = {}
    puck_amp, puck_corr = {}, {}
    xh_tors = {}

    for idx, row in enumerate(rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        pr = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pd = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64)
        n = len(z)
        heavy = z > 1
        hybrid = af[:, F_HYBRID]
        if heavy.sum() >= 3:
            rmsd_h.append(kabsch_rmsd(pr[heavy], pd[heavy]))
        if n >= 3:
            rmsd_a.append(kabsch_rmsd(pr, pd))

        # 键长：按元素对/键级
        bond_order = {}
        for bi in range(len(bp)):
            i, j = int(bp[bi, 0]), int(bp[bi, 1])
            bond_order[(min(i, j), max(i, j))] = int(bf[bi, B_TYPE])
        for si in range(int(soff[row]), int(soff[row + 1])):
            i, j = int(sa[si, 0]), int(sa[si, 1])
            if max(i, j) >= n:
                continue
            dl = abs(np.linalg.norm(pr[i] - pr[j]) - np.linalg.norm(pd[i] - pd[j]))
            ep = "-".join(sorted([_SYM.get(int(z[i]), "?"), _SYM.get(int(z[j]), "?")]))
            grp(dl_elem, ep, dl)
            grp(dl_ord, _ORD.get(bond_order.get((min(i, j), max(i, j)), 0), "?"), dl)
            (dl_hh if z[i] > 1 and z[j] > 1 else dl_xh).append(dl)

        # 键角：按中心杂化/含H数
        for ai in range(int(aoff[row]), int(aoff[row + 1])):
            i, j, k = (int(x) for x in aa[ai])
            if max(i, j, k) >= n:
                continue
            ar, ad = bond_ang(pr, i, j, k), bond_ang(pd, i, j, k)
            if ar is None or ad is None:
                continue
            da = abs(ar - ad)
            grp(da_hyb, _HNAME.get(int(hybrid[j]), "oth"), da)
            nh = int(z[i] == 1) + int(z[k] == 1)
            grp(da_hcnt, {0: "XX", 1: "HX", 2: "HH"}[nh], da)

        # 扭转：按杂化对（非环 plan）
        for qi in range(int(qoff[row]), int(qoff[row + 1])):
            a, f, r, d = (int(x) for x in qa[qi])
            if max(a, f, r, d) >= n:
                continue
            tr, td = quad_tau(pr, (a, f, r, d)), quad_tau(pd, (a, f, r, d))
            if tr is None or td is None:
                continue
            key = "-".join(sorted([_HNAME.get(int(hybrid[f]), "?"),
                                   _HNAME.get(int(hybrid[r]), "?")]))
            grp(dt_hyb, key, abs(wrap180(td - tr)))

        adj = [[] for _ in range(n)]
        for a, b in bp:
            adj[int(a)].append(int(b)); adj[int(b)].append(int(a))

        # OOP 面外：中心偏离三邻居面（sp2 金字塔化）
        for c in range(n):
            nb = [x for x in adj[c] if z[x] > 1]
            if len(nb) != 3 or z[c] == 1:
                continue
            _nr, rr, _ = fit_plane(pr, nb)
            _nd, rd, _ = fit_plane(pd, nb)
            cr = pr[c] - pr[nb].mean(0)
            cd = pd[c] - pd[nb].mean(0)
            # 中心到邻居面距离（用各自面法向）
            nr, _, _ = fit_plane(pr, nb)
            nd, _, _ = fit_plane(pd, nb)
            dr = abs(float(cr @ nr)); dd = abs(float(cd @ nd))
            grp(oop_hyb, _HNAME.get(int(hybrid[c]), "oth"), abs(dd - dr))

        # 环褶皱：幅度+模式按尺寸
        for cyc in find_rings(adj, n):
            sz = len(cyc)
            if sz < 4:
                continue
            cyc_a = np.asarray(cyc)
            arom = all(bool(af[c, F_AROMATIC] == 2) for c in cyc)
            tag = f"{sz}{'arom' if arom else 'sat'}"
            _nr, rr, _ = fit_plane(pr, cyc_a)
            _nd, rd, _ = fit_plane(pd, cyc_a)
            grp(puck_amp, tag, abs(rd - rr))
            if not arom:
                pa = kabsch_align(pr[cyc_a], pd[cyc_a])
                nd, _, _ = fit_plane(pd, cyc_a)
                cD = pd[cyc_a].mean(0)
                dD = (pd[cyc_a] - cD) @ nd
                dR = (pa - cD) @ nd
                grp(puck_corr, tag, corr(dR, dD))

        # H 取向：X-H 扭转
        for h in range(n):
            if z[h] != 1:
                continue
            xs = [x for x in adj[h] if z[x] > 1]
            if not xs:
                continue
            x = xs[0]
            typ = {8: "O-H", 7: "N-H", 6: "C-H"}.get(int(z[x]), "X-H")
            ys = [y for y in adj[x] if z[y] > 1 and y != h]
            if not ys:
                continue
            y = sorted(ys)[0]
            zs = [zz for zz in adj[y] if z[zz] > 1 and zz != x]
            if not zs:
                continue
            zz = sorted(zs)[0]
            tr, td = quad_tau(pr, (h, x, y, zz)), quad_tau(pd, (h, x, y, zz))
            if tr is not None and td is not None:
                grp(xh_tors, typ, abs(wrap180(td - tr)))

        if (idx + 1) % 500 == 0:
            print(f"[decompose] {idx+1}/{len(rows)}", flush=True)

    summary = {
        "molecules": len(rows),
        "rmsd_A": {"heavy": pct(rmsd_h), "all": pct(rmsd_a)},
        "bond_len_A": {"by_element": summarize(dl_elem), "by_order": summarize(dl_ord),
                       "heavy_heavy": pct(dl_hh), "X_H": pct(dl_xh)},
        "bond_angle_deg": {"by_center_hybrid": summarize(da_hyb),
                           "by_H_count": summarize(da_hcnt)},
        "torsion_deg_by_hybrid": summarize(dt_hyb),
        "oop_center_offplane_diff_A": summarize(oop_hyb),
        "ring_pucker_amp_diff_A": summarize(puck_amp),
        "ring_pucker_pattern_corr": summarize(puck_corr),
        "XH_torsion_deg": summarize(xh_tors),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()