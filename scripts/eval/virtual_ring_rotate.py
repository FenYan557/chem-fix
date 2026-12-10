#!/usr/bin/env python
"""虚拟键旋转解褶皱验证统计（12-09 用户"把这个作为统计，看褶皱是否可被旋转面解决"）。
对每个饱和环造 N-3 根虚拟对角键，绕虚拟轴刚性旋转环路径（Rodrigues 可微），
优化旋转角拟合 DFT 环几何（Kabsch RMSD）。统计：
① 旋转前/后环 RMSD（能否→0=褶皱可被旋转面解决）② 键长最大偏差（验证保键长）
③ 闭合保持 ④ 按环尺寸 4/5/6 分 ⑤ RMSD<0.1Å 的"解决"占比。
用法：python scripts/eval/virtual_ring_rotate.py --max-per-size 300 --steps 200
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_audit import F_AROMATIC
from plane_census import find_rings


def rodrigues(pts, axis_pt, axis_dir, ang):
    k = axis_dir / axis_dir.norm().clamp(min=1e-8)
    p = pts - axis_pt
    c, s = torch.cos(ang), torch.sin(ang)
    return (p * c + torch.cross(k.expand_as(p), p, dim=-1) * s
            + k * (p @ k).unsqueeze(-1) * (1 - c)) + axis_pt


def kabsch_rmsd(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.T @ U.T))
    D = torch.diag(torch.stack([torch.ones((), device=P.device),
                                torch.ones((), device=P.device), d]))
    R = Vt.T @ D @ U.T
    Pr = Pc @ R.T
    return torch.sqrt(torch.mean(torch.sum((Pr - Qc) ** 2, dim=1)))


def virt_diagonals(N):
    """N 元环的 N-3 根独立虚拟对角键 + 旋转路径（环序索引）。"""
    if N == 4:
        return [(1, 3, [2])]
    if N == 5:
        return [(0, 2, [1]), (0, 3, [4])]
    if N == 6:
        return [(0, 3, [1, 2]), (1, 4, [2, 3]), (2, 5, [3, 4])]
    if N == 7:
        return [(0, 3, [1, 2]), (0, 4, [5, 6]), (1, 5, [2, 3, 4])]
    return [(0, k, list(range(1, k))) for k in range(3, N - 1)][:N - 3]


def rotate_ring(pos_r, diags, angles):
    p = pos_r.clone()
    for d, (i, j, path) in enumerate(diags):
        if not path:
            continue
        axis = p[j] - p[i]
        idx = torch.tensor(path, device=p.device)
        p[idx] = rodrigues(p[idx], p[i], axis, angles[d])
    return p


def bond_dev(p, pos_r, N):
    bl_p = torch.norm(p[torch.arange(N)] - p[(torch.arange(N) + 1) % N], dim=1)
    bl_r = torch.norm(pos_r[torch.arange(N)] - pos_r[(torch.arange(N) + 1) % N], dim=1)
    return float((bl_p - bl_r).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=2643)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--max-per-size", type=int, default=300)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--out", default="data/pcq/virtual_ring_rotate.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    need = ["z", "atom_fields", "bond_pairs", "pos", "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    d_off = np.concatenate([[0], np.cumsum(side["n_atoms"])]).astype(np.int64)
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1
    rows = [r for r in range(n_rows) if r % args.val_mod == 1][:args.limit]

    by_size = {}
    for row in rows:
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        pos_r_all = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d_all = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64)
        n = len(pos_r_all)
        arom = af[:, F_AROMATIC] == 2
        adj = [[] for _ in range(n)]
        for a, b in bp:
            adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
        for cyc in find_rings(adj, n):
            N = len(cyc)
            if N < 4 or N > 7 or all(bool(arom[c]) for c in cyc):
                continue
            st = by_size.setdefault(N, {"before": [], "after": [], "bdev": [],
                                        "solved": 0, "n": 0})
            if st["n"] >= args.max_per_size:
                continue
            cyc_t = torch.tensor(cyc, device=device)
            pr = torch.tensor(pos_r_all[cyc], dtype=torch.float32, device=device)
            pd = torch.tensor(pos_d_all[cyc], dtype=torch.float32, device=device)
            diags = virt_diagonals(N)
            with torch.no_grad():
                rms_before = float(kabsch_rmsd(pr, pd))
            angles = torch.zeros(len(diags), device=device, requires_grad=True)
            opt = torch.optim.Adam([angles], lr=args.lr)
            for _ in range(args.steps):
                opt.zero_grad()
                p = rotate_ring(pr, diags, angles)
                loss = kabsch_rmsd(p, pd)
                loss.backward()
                opt.step()
            with torch.no_grad():
                p = rotate_ring(pr, diags, angles)
                rms_after = float(kabsch_rmsd(p, pd))
                bd = bond_dev(p, pr, N)
            st["before"].append(rms_before)
            st["after"].append(rms_after)
            st["bdev"].append(bd)
            st["solved"] += int(rms_after < 0.1)
            st["n"] += 1

    def pct(x):
        x = np.asarray(x)
        return {"mean": round(float(x.mean()), 4),
                "p50": round(float(np.percentile(x, 50)), 4),
                "p90": round(float(np.percentile(x, 90)), 4)} if len(x) else {}

    summary = {}
    for N, st in sorted(by_size.items()):
        summary[f"{N}ring"] = {
            "n": st["n"],
            "rmsd_before_A": pct(st["before"]),
            "rmsd_after_A": pct(st["after"]),
            "bond_len_maxdev_A": pct(st["bdev"]),
            "solved_frac(rmsd<0.1A)": round(st["solved"] / max(st["n"], 1), 3),
        }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()