#!/usr/bin/env python
"""普适面普查 + 环褶皱统计（12-09 用户"先统计，环褶皱也统计看多不多"）。
Part1 普适面：每根可转键(quad)按中心键杂化对(sp3-sp3/sp3-sp2/sp2-sp2…)×环内/外
分类，统计数量/占比/完整有向残差(wrap180)/basin分布。把"什么可以是面"落成数据。
Part2 环褶皱：生成树基本环检测每个环，fit_plane 离面RMS=褶皱度，按尺寸/芳香/饱和
分类，统计褶皱环占比/幅度/每分子褶皱环数。回答"环褶皱多不多"。
用法：python scripts/eval/plane_census.py --limit 2643 --out data/pcq/plane_census.json
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import deque
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_audit import (F_HYBRID, F_AROMATIC, B_TYPE, B_RING, SINGLE, AROMATIC,
                         HYBRID_SP, HYBRID_SP2, HYBRID_SP3, fit_plane, quad_tau,
                         wrap180)

_HNAME = {HYBRID_SP: "sp", HYBRID_SP2: "sp2", HYBRID_SP3: "sp3"}


def find_rings(adj, n):
    """生成树基本环（cycle basis）。返回 list[list[int]] 环原子。"""
    parent = [-1] * n
    visited = [False] * n
    tree = set()
    for s in range(n):
        if visited[s]:
            continue
        visited[s] = True
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    tree.add((min(u, v), max(u, v)))
                    q.append(v)
    rings, seen = [], set()
    for u in range(n):
        for v in adj[u]:
            e = (min(u, v), max(u, v))
            if e in tree or e in seen:
                continue
            seen.add(e)
            pu, x = [], u
            while x != -1:
                pu.append(x); x = parent[x]
            setu = set(pu)
            lca, pv, x = None, [], v
            while x != -1:
                pv.append(x)
                if x in setu and lca is None:
                    lca = x
                x = parent[x]
            if lca is None:
                continue
            cyc, x = [], u
            while x != lca:
                cyc.append(x); x = parent[x]
            cyc.append(lca)
            tmp, x = [], v
            while x != lca:
                tmp.append(x); x = parent[x]
            cyc += tmp[::-1]
            if len(cyc) >= 3:
                rings.append(cyc)
    return rings


def basin_of(deg):
    a = abs(deg)
    if a >= 120:
        return 0   # anti
    if deg >= 0:
        return 1   # gauche+
    return 2       # gauche-


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--limit", type=int, default=2643)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--out", default="data/pcq/plane_census.json")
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
    # val 切片（行位次 1/val_mod）
    rows = [r for r in range(n_rows) if r % args.val_mod == 1]
    if args.limit:
        rows = rows[:args.limit]

    qa = np.load(os.path.join(args.plans, "quad_atoms.npy"))
    qoff = np.load(os.path.join(args.plans, "quad_offsets.npy"))

    # Part1 容器：key=(杂化对, 环内/外)
    plane_rec = {}      # key -> list of |residual|
    plane_basin = {}    # key -> [n_anti, n_g+, n_g-]（DFT basin）
    # Part2 环容器
    ring_size = {}      # size -> [n_total, n_puckered, sum_rms]
    ring_arom = {"aromatic": [0, 0, 0.0], "saturated": [0, 0, 0.0]}
    mol_pucker = []     # 每分子褶皱环数
    n_mol_with_ring = 0
    rms_all_sat = []

    for idx, row in enumerate(rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        pos_r = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64)
        n = len(z)
        hybrid = af[:, F_HYBRID]
        arom = af[:, F_AROMATIC] == 2
        adj = [[] for _ in range(n)]
        bond_lookup = {}
        for k, (a, b) in enumerate(bp):
            a, b = int(a), int(b)
            adj[a].append(b); adj[b].append(a)
            bond_lookup[(min(a, b), max(a, b))] = k

        # Part1：quad 普查
        for qi in range(int(qoff[row]), int(qoff[row + 1])):
            a, f, r, d = (int(x) for x in qa[qi])
            if max(a, f, r, d) >= n:
                continue
            hf = _HNAME.get(int(hybrid[f]), "?")
            hr = _HNAME.get(int(hybrid[r]), "?")
            pair = "-".join(sorted([hf, hr]))
            bk = bond_lookup.get((min(f, r), max(f, r)))
            inring = bk is not None and int(bf[bk, B_RING]) == 2
            key = (pair, "ring" if inring else "nonring")
            t_r = quad_tau(pos_r, (a, f, r, d))
            t_d = quad_tau(pos_d, (a, f, r, d))
            if t_r is None or t_d is None:
                continue
            res = abs(wrap180(t_d - t_r))
            plane_rec.setdefault(key, []).append(res)
            bb = plane_basin.setdefault(key, [0, 0, 0])
            bb[basin_of(t_d)] += 1

        # Part2：环褶皱
        rings = find_rings(adj, n)
        n_puck = 0
        if rings:
            n_mol_with_ring += 1
        for cyc in rings:
            sz = len(cyc)
            is_arom = all(bool(arom[c]) for c in cyc)
            _n, rms_d, _ip = fit_plane(pos_d, cyc)
            _nr, rms_r, _ipr = fit_plane(pos_r, cyc)
            rms = max(rms_d, rms_r)
            puck = rms > 0.10
            cat = "aromatic" if is_arom else "saturated"
            ring_arom[cat][0] += 1
            ring_arom[cat][1] += int(puck)
            ring_arom[cat][2] += rms
            st = ring_size.setdefault(sz, [0, 0, 0.0])
            st[0] += 1; st[1] += int(puck); st[2] += rms
            if not is_arom:
                rms_all_sat.append(rms)
            if puck:
                n_puck += 1
        mol_pucker.append(n_puck)
        if (idx + 1) % 500 == 0:
            print(f"[census] {idx+1}/{len(rows)}", flush=True)

    # 汇总
    plane_summary = {}
    total_q = sum(len(v) for v in plane_rec.values())
    for key, vals in sorted(plane_rec.items(), key=lambda kv: -len(kv[1])):
        v = np.asarray(vals)
        bb = plane_basin[key]
        bt = sum(bb)
        plane_summary[f"{key[0]}|{key[1]}"] = {
            "n": len(v), "frac": round(len(v) / max(total_q, 1), 4),
            "res_mean": round(float(v.mean()), 2),
            "res_median": round(float(np.median(v)), 2),
            "frac_gt60": round(float((v > 60).mean()), 3),
            "dft_basin_anti_g+_-": [round(x / max(bt, 1), 3) for x in bb],
        }
    ring_summary = {}
    for cat, (nt, np_, sr) in ring_arom.items():
        ring_summary[cat] = {"n": nt, "n_puckered": np_,
                             "puck_frac": round(np_ / max(nt, 1), 3),
                             "rms_mean": round(sr / max(nt, 1), 4)}
    size_summary = {}
    for sz, (nt, np_, sr) in sorted(ring_size.items()):
        size_summary[sz] = {"n": nt, "n_puckered": np_,
                            "puck_frac": round(np_ / max(nt, 1), 3),
                            "rms_mean": round(sr / max(nt, 1), 4)}
    mp = np.asarray(mol_pucker)
    rms_sat = np.asarray(rms_all_sat)
    summary = {
        "molecules": len(rows), "total_quads": total_q,
        "universal_plane_census": plane_summary,
        "rings_total": sum(v[0] for v in ring_arom.values()),
        "mols_with_ring_frac": round(n_mol_with_ring / max(len(rows), 1), 3),
        "ring_by_aromaticity": ring_summary,
        "ring_by_size": size_summary,
        "puckered_rings_per_mol_mean": round(float(mp.mean()), 3),
        "mols_with_puckered_ring_frac": round(float((mp > 0).mean()), 3),
        "saturated_ring_rms_off": {
            "mean": round(float(rms_sat.mean()), 4) if len(rms_sat) else None,
            "p50": round(float(np.percentile(rms_sat, 50)), 4) if len(rms_sat) else None,
            "p90": round(float(np.percentile(rms_sat, 90)), 4) if len(rms_sat) else None,
            "frac_gt0.1": round(float((rms_sat > 0.1).mean()), 3) if len(rms_sat) else None,
            "frac_gt0.25": round(float((rms_sat > 0.25).mean()), 3) if len(rms_sat) else None,
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()