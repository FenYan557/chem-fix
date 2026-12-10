#!/usr/bin/env python
"""Torsion-surgery cache builder（构象税因果归因：几何手术）。

把 base cache 里每个构象"只动可旋转单键的二面角"扳到 target cache（同一批
分子、行序对齐）对应键的二面角值，键长/键角/环等其余自由度保持 base 原样，
产出一个新 cache（除 pos.npy 外全部复制），供 surgery_eval.py 评测。

lane 定义（holdout 对照：RDKit 126.3 / DFT 91.4 meV，税 34.9）：
  r2d  base=rdkit, target=dft  —— 修 RDKit；若二面角假说成立，MAE -> ~91
  d2r  base=dft,   target=rdkit —— 破坏 DFT；若二面角是主要载体，MAE -> ~126

原理：非环单键是图的桥，切断后分子裂成两半。绕键轴旋转 r 侧子树恰好使
二面角 (a,f,r,d) 改变相同角度（±1:1，符号已推导并在运行时校验）。按 BFS
从根向外处理：后续旋转只动更外侧的子树，已设好的二面角不会再被扰动
（锚原子要么在转轴上、要么不在被移动子树内）。

用法（repo 根目录）：
  python scripts/torsion_surgery.py --mode r2d --limit 200   # smoke
  python scripts/torsion_surgery.py --mode r2d               # 全量
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx
import numpy as np

from demol.qm9 import load_cache_arrays

SINGLE = 1  # features.py: bond_fields[:, 0] / bond_class, 1=SINGLE 2=DOUBLE ...


# ---------------- graph isomorphism（与 analyze_geom_diff.py 同逻辑） --------
def heavy_graph(z, bonds):
    heavy = [i for i in range(len(z)) if z[i] > 1]
    idx = {a: k for k, a in enumerate(heavy)}
    g = nx.Graph()
    for a in heavy:
        g.add_node(idx[a], z=int(z[a]))
    for a, b in bonds:
        a, b = int(a), int(b)
        if a in idx and b in idx:
            g.add_edge(idx[a], idx[b])
    return g, heavy


def map_atoms(z_b, b_b, z_t, b_t):
    """重原子同构映射：返回 (base 重原子序号列表, 每个 base 重原子对应的 target 原子序号)。"""
    g_b, h_b = heavy_graph(z_b, b_b)
    g_t, h_t = heavy_graph(z_t, b_t)
    if len(h_b) != len(h_t):
        return None, None
    gm = nx.algorithms.isomorphism.GraphMatcher(
        g_b, g_t, node_match=lambda a, b: a["z"] == b["z"])
    for iso in gm.isomorphisms_iter():
        perm_t = [h_t[iso[k]] for k in range(len(h_b))]
        return h_b, perm_t
    return None, None


# ---------------- geometry ----------------
def dihedral(a, b, c, d):
    """analyze_geom_diff.py 的符号约定。"""
    b1 = c - b
    b1 = b1 / (np.linalg.norm(b1) + 1e-12)
    v = (a - b) - ((a - b) @ b1) * b1
    w = (d - c) - ((d - c) @ b1) * b1
    return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def rotate_points(pts, pivot, axis, theta):
    """Rodrigues：pts (n,3) 绕过 pivot、方向 axis（单位向量）的轴转 theta 弧度。"""
    v = pts - pivot
    c, s = np.cos(theta), np.sin(theta)
    return pivot + v * c + np.cross(axis, v) * s + axis * (v @ axis)[:, None] * (1.0 - c)


# ---------------- per-molecule surgery ----------------
def surgery_mol(rec_b, rec_t, topk=None):
    """rec: dict(z, bond_pairs, bond_type, bond_ring, pos)。返回 (new_pos, stats)。"""
    z_b, bonds_b = rec_b["z"], rec_b["bond_pairs"]
    pos_b = rec_b["pos"].astype(np.float64)
    pos_t = rec_t["pos"].astype(np.float64)
    n = len(z_b)
    st = dict(iso_fail=0, rot=0, done=0, skip_anchor=0, flips=0, set_fail=0,
              before=[], after=[])

    h_b, perm_t = map_atoms(z_b, bonds_b, rec_t["z"], rec_t["bond_pairs"])
    if h_b is None:
        st["iso_fail"] = 1
        return pos_b.copy(), st
    b2t = {int(a): int(t) for a, t in zip(h_b, perm_t)}

    # 全原子邻接（含 H，H 随子树一起转）
    adj = [[] for _ in range(n)]
    for a, b in bonds_b:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    heavy_nb = {a: sorted(x for x in adj[a] if z_b[x] > 1) for a in range(n) if z_b[a] > 1}

    # BFS 生成树（分子连通）：parent / children / depth
    root = h_b[0]
    parent = [-1] * n
    depth = [-1] * n
    parent[root], depth[root] = root, 0
    queue = [root]
    for u in queue:
        for v in adj[u]:
            if depth[v] < 0:
                depth[v] = depth[u] + 1
                parent[v] = u
                queue.append(v)
    children = [[] for _ in range(n)]
    for v in range(n):
        if v != root and parent[v] >= 0:
            children[parent[v]].append(v)

    def subtree(r):
        out, stack = [], [r]
        while stack:
            u = stack.pop()
            out.append(u)
            stack.extend(children[u])
        return np.asarray(out, dtype=np.int64)

    # 可旋转键：重-重、单键、非环（非环==桥==必在生成树上）、两侧有重原子锚
    rot_bonds = []
    for k, (i, j) in enumerate(bonds_b):
        i, j = int(i), int(j)
        if z_b[i] <= 1 or z_b[j] <= 1:
            continue
        if int(rec_b["bond_type"][k]) != SINGLE or int(rec_b["bond_ring"][k]) == 2:
            continue
        if parent[j] == i:
            f, r = i, j
        elif parent[i] == j:
            f, r = j, i
        else:
            continue  # 非树边（理论上非环键不会发生）
        na = [x for x in heavy_nb[f] if x != r]
        nd = [x for x in heavy_nb[r] if x != f]
        if not na or not nd:
            st["skip_anchor"] += 1
            continue
        a, d = na[0], nd[0]
        tau_b = dihedral(pos_b[a], pos_b[f], pos_b[r], pos_b[d])
        tau_t = dihedral(pos_t[b2t[a]], pos_t[b2t[f]], pos_t[b2t[r]], pos_t[b2t[d]])
        delta = wrap180(tau_t - tau_b)
        rot_bonds.append(dict(f=f, r=r, a=a, d=d, tau_t=tau_t,
                              delta=delta, depth=depth[r]))
    st["rot"] = len(rot_bonds)

    if topk is not None and len(rot_bonds) > topk:
        rot_bonds.sort(key=lambda e: -abs(e["delta"]))
        rot_bonds = rot_bonds[:topk]
    # BFS 顺序处理（depth 升序），保证已设好的二面角不被后续旋转扰动
    rot_bonds.sort(key=lambda e: e["depth"])

    pos = pos_b.copy()
    for e in rot_bonds:
        f, r, a, d = e["f"], e["r"], e["a"], e["d"]
        tau_now = dihedral(pos[a], pos[f], pos[r], pos[d])
        delta = wrap180(e["tau_t"] - tau_now)
        st["before"].append(abs(delta))
        axis = pos[r] - pos[f]
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        sub = subtree(r)
        pos[sub] = rotate_points(pos[sub], pos[f], axis, np.radians(delta))
        tau_chk = dihedral(pos[a], pos[f], pos[r], pos[d])
        resid = abs(wrap180(tau_chk - e["tau_t"]))
        if resid > 1.0:  # 符号约定兜底：反向重转
            pos[sub] = rotate_points(pos[sub], pos[f], axis, np.radians(-2.0 * delta))
            tau_chk = dihedral(pos[a], pos[f], pos[r], pos[d])
            resid = abs(wrap180(tau_chk - e["tau_t"]))
            st["flips"] += 1
        if resid > 1.0:
            st["set_fail"] += 1
        else:
            st["done"] += 1
        st["after"].append(resid)
    return pos, st


def heavy_clash(pos, z, bonds, thresh=0.75):
    """重原子非键合对最小距离 < thresh(Å) 则记一次位阻冲突。"""
    h = [i for i in range(len(z)) if z[i] > 1]
    p = pos[np.asarray(h)]
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    bonded = np.zeros((len(h), len(h)), dtype=bool)
    amap = {g: k for k, g in enumerate(h)}
    for a, b in bonds:
        a, b = int(a), int(b)
        if a in amap and b in amap:
            bonded[amap[a], amap[b]] = bonded[amap[b], amap[a]] = True
    d[bonded | np.eye(len(h), dtype=bool)] = 9e9
    return float(d.min()) < thresh


# ---------------- cache row access ----------------
def row_record(arrays, row):
    a0, a1 = arrays["atom_offsets"][row], arrays["atom_offsets"][row + 1]
    b0, b1 = arrays["bond_offsets"][row], arrays["bond_offsets"][row + 1]
    return {
        "z": np.asarray(arrays["z"][a0:a1]),
        "pos": np.asarray(arrays["pos"][a0:a1]),
        "bond_pairs": np.asarray(arrays["bond_pairs"][b0:b1]),
        "bond_type": np.asarray(arrays["bond_fields"][b0:b1, 0]),
        "bond_ring": np.asarray(arrays["bond_fields"][b0:b1, 2]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["r2d", "d2r"], required=True)
    ap.add_argument("--rdkit-cache", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--dft-cache", default="data/pcq_cache_holdout_dft")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--topk", type=int, default=None,
                    help="每分子只修 |Δτ| 最大的 K 根键（lane C）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base_dir = args.rdkit_cache if args.mode == "r2d" else args.dft_cache
    tgt_dir = args.dft_cache if args.mode == "r2d" else args.rdkit_cache
    out_dir = args.out or f"data/pcq_cache_holdout_surgery_{args.mode}" + (
        f"_top{args.topk}" if args.topk else "")
    if os.path.exists(out_dir):
        if not args.overwrite:
            raise SystemExit(f"[err ] {out_dir} 已存在，加 --overwrite 才覆盖")
        shutil.rmtree(out_dir)

    arr_b = load_cache_arrays(base_dir)
    arr_t = load_cache_arrays(tgt_dir)
    n_rows = len(arr_b["index"]) if "index" in arr_b else len(arr_b["atom_offsets"]) - 1
    n_rows = min(n_rows, len(arr_t["atom_offsets"]) - 1)
    if args.limit:
        n_rows = min(n_rows, args.limit)
    print(f"[info] mode={args.mode} base={base_dir} target={tgt_dir}")
    print(f"[info] rows={n_rows} topk={args.topk} out={out_dir}", flush=True)

    new_pos = []
    tot = dict(iso_fail=0, rot=0, done=0, skip_anchor=0, flips=0, set_fail=0,
               clash_before=0, clash_after=0)
    before_all, after_all = [], []
    for row in range(n_rows):
        rec_b = row_record(arr_b, row)
        rec_t = row_record(arr_t, row)
        pos_new, st = surgery_mol(rec_b, rec_t, topk=args.topk)
        for k in ("iso_fail", "rot", "done", "skip_anchor", "flips", "set_fail"):
            tot[k] += st[k]
        before_all.extend(st["before"])
        after_all.extend(st["after"])
        if st["before"]:  # 有可旋转键才查位阻（省时间）
            tot["clash_before"] += heavy_clash(rec_b["pos"].astype(np.float64),
                                               rec_b["z"], rec_b["bond_pairs"])
            tot["clash_after"] += heavy_clash(pos_new, rec_b["z"], rec_b["bond_pairs"])
        new_pos.append(pos_new.astype(np.float32))
        if (row + 1) % 2000 == 0:
            print(f"[surgery] {row + 1}/{n_rows} iso_fail={tot['iso_fail']} "
                  f"rot={tot['rot']} done={tot['done']} flips={tot['flips']}",
                  flush=True)

    # 只处理 limit 前缀时，剩余行原样拷贝，保证 cache 行数不变
    n_all = len(arr_b["atom_offsets"]) - 1
    for row in range(n_rows, n_all):
        new_pos.append(np.asarray(arr_b["pos"][
            arr_b["atom_offsets"][row]:arr_b["atom_offsets"][row + 1]]))

    shutil.copytree(base_dir, out_dir)
    pos_all = np.concatenate(new_pos).astype(np.float32)
    assert pos_all.shape == arr_b["pos"].shape, (pos_all.shape, arr_b["pos"].shape)
    np.save(os.path.join(out_dir, "pos.npy"), pos_all)

    stats = {
        "mode": args.mode, "base": base_dir, "target": tgt_dir, "topk": args.topk,
        "rows_processed": n_rows, "rows_total": n_all, **tot,
        "delta_before_mean_deg": float(np.mean(before_all)) if before_all else None,
        "resid_after_mean_deg": float(np.mean(after_all)) if after_all else None,
        "resid_after_p99_deg": float(np.percentile(after_all, 99)) if after_all else None,
    }
    stats_path = os.path.join(out_dir, "surgery_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
