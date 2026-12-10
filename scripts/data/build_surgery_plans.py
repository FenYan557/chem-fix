#!/usr/bin/env python
"""离线手术计划生成（耦合修正器的数据侧，设计见 `耦合修正器设计.md` v2）。

对 cache 里每个分子预计算三类几何操作的静态索引（纯拓扑，不读坐标）：

  quad     (Q,4) 可旋转键二面角四元组 (a,f,r,d)，判定标准与
             torsion_surgery.py 完全一致（重-重、单键、非环、两侧有重原子锚），
             按 BFS 深度升序（depth(r)），保证已设好的二面角不被后续旋转扰动。
  stretch  (S,2) 全部非环树键 (parent,child)，按 depth(child) 升序。
  angle    (K,3) 参照键角 (i,j,k)：j->k 为非环树边（j=parent(k)），
             i = j 的参照邻居（优先重原子，取序号最小者），按 depth(k) 升序。
  *_sub    每个操作移动的原子集合 = subtree(child/r)（BFS 生成树，含 H）。

输出目录（默认 ``<cache>_plans``）：
  n_atoms.npy         int32 (n_mol,)
  {quad,stretch,angle}_atoms.npy    int16 (Σops, 4/2/3)
  {quad,stretch,angle}_offsets.npy  int64 (n_mol+1,)，单位 = op 条数
  {quad,stretch,angle}_sub.npy      bool  Σ(ops × N_mol)，按分子块平铺
  {quad,stretch,angle}_suboffsets.npy  int64 (n_mol+1,)，单位 = bool 个数
     （N 随分子变，sub 的偏移必须单独记，不能用 offsets×N 反推——
      首版这么做的后果是除 row0 外子树掩码全部错位，verify 第 5 项抓获）
  plan_stats.json

用法（repo 根目录）：
  python scripts/build_surgery_plans.py --cache data/qm9_m3d_rdkit8_full --limit 200  # smoke
  python scripts/build_surgery_plans.py --cache data/qm9_m3d_rdkit8_full              # 全量
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from demol.qm9 import load_cache_arrays

SINGLE = 1  # features.py: bond_fields[:, 0] / bond_class, 1=SINGLE 2=DOUBLE ...
RING = 2    # features.py: bond_fields[:, 2], 2 = 环上键


def build_mol_plan(z: np.ndarray, bonds: np.ndarray, bond_type: np.ndarray,
                   bond_ring: np.ndarray) -> dict:
    """单分子手术计划（局部原子序号；纯拓扑，O(N)）。"""
    n = len(z)
    adj = [[] for _ in range(n)]
    for a, b in bonds:
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
    heavy_nb = {a: sorted(x for x in adj[a] if z[x] > 1)
                for a in range(n) if z[a] > 1}

    # BFS 森林（QM9/PCQ 单分子连通；森林兜底防盐类多组分）
    parent = [-1] * n
    depth = [-1] * n
    for seed in range(n):
        if depth[seed] >= 0 or z[seed] <= 1:
            continue
        parent[seed], depth[seed] = seed, 0
        queue = [seed]
        for u in queue:
            for v in adj[u]:
                if depth[v] < 0:
                    depth[v] = depth[u] + 1
                    parent[v] = u
                    queue.append(v)
    children = [[] for _ in range(n)]
    for v in range(n):
        if depth[v] >= 0 and parent[v] != v:
            children[parent[v]].append(v)

    def subtree(root: int) -> np.ndarray:
        out, stack = [], [root]
        while stack:
            u = stack.pop()
            out.append(u)
            stack.extend(children[u])
        m = np.zeros(n, dtype=bool)
        m[np.asarray(out, dtype=np.int64)] = True
        return m

    quads, stretches, angles = [], [], []
    for k, (i, j) in enumerate(bonds):
        i, j = int(i), int(j)
        if int(bond_ring[k]) == RING:
            continue
        if parent[j] == i:
            p, c = i, j
        elif parent[i] == j:
            p, c = j, i
        else:
            continue  # 不在生成树上（理论上非环键不会发生）

        # 键长：全部非环树键（含 X-H，child=H 时 subtree={H}）
        stretches.append(dict(p=p, c=c, depth=depth[c]))

        # 键角：j=p 为顶点、k=c 为子侧，参照邻居 i（优先重原子）
        refs = [x for x in adj[p] if x != c]
        refs.sort(key=lambda x: (z[x] <= 1, x))  # 重原子在前，同重按序号
        if refs:
            angles.append(dict(i=refs[0], j=p, k=c, depth=depth[c]))

        # 二面角：重-重、单键、两侧有重原子锚（与 torsion_surgery 同标准）
        if z[i] <= 1 or z[j] <= 1 or int(bond_type[k]) != SINGLE:
            continue
        na = [x for x in heavy_nb[p] if x != c]
        nd = [x for x in heavy_nb[c] if x != p]
        if not na or not nd:
            continue
        quads.append(dict(a=na[0], f=p, r=c, d=nd[0], depth=depth[c]))

    quads.sort(key=lambda e: e["depth"])
    stretches.sort(key=lambda e: e["depth"])
    angles.sort(key=lambda e: e["depth"])

    def pack(ops, fields):
        atoms = np.asarray([[e[f] for f in fields] for e in ops],
                           dtype=np.int16).reshape(-1, len(fields))
        child = "r" if "r" in fields else ("c" if "c" in fields else "k")
        sub = (np.stack([subtree(e[child]) for e in ops]).reshape(-1)
               if ops else np.zeros(0, dtype=bool))
        return atoms, sub

    qa, qs = pack(quads, ("a", "f", "r", "d"))
    sa, ss = pack(stretches, ("p", "c"))
    aa, as_ = pack(angles, ("i", "j", "k"))
    return {"quad_atoms": qa, "quad_sub": qs,
            "stretch_atoms": sa, "stretch_sub": ss,
            "angle_atoms": aa, "angle_sub": as_}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, help="DeMol cache 目录")
    ap.add_argument("--out", default=None, help="输出目录（默认 <cache>_plans）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 行（smoke）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = args.out or f"{args.cache.rstrip('/')}_plans"
    if os.path.exists(out_dir):
        if not args.overwrite:
            raise SystemExit(f"[err ] {out_dir} 已存在，加 --overwrite 才覆盖")
        import shutil
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)

    arrays = load_cache_arrays(args.cache)
    n_rows = len(arrays["atom_offsets"]) - 1
    if args.limit:
        n_rows = min(n_rows, args.limit)
    print(f"[info] cache={args.cache} rows={n_rows} out={out_dir}", flush=True)

    n_atoms_out = np.zeros(n_rows, dtype=np.int32)
    buf = {"quad_atoms": [], "quad_sub": [],
           "stretch_atoms": [], "stretch_sub": [],
           "angle_atoms": [], "angle_sub": []}
    offs = {"quad": [0], "stretch": [0], "angle": [0]}
    sub_offs = {"quad": [0], "stretch": [0], "angle": [0]}
    tot_rot, tot_iso_warn = 0, 0
    for row in range(n_rows):
        a0, a1 = arrays["atom_offsets"][row], arrays["atom_offsets"][row + 1]
        b0, b1 = arrays["bond_offsets"][row], arrays["bond_offsets"][row + 1]
        z = np.asarray(arrays["z"][a0:a1])
        bonds = np.asarray(arrays["bond_pairs"][b0:b1])
        btype = np.asarray(arrays["bond_fields"][b0:b1, 0])
        bring = np.asarray(arrays["bond_fields"][b0:b1, 2])
        n = int(a1 - a0)
        n_atoms_out[row] = n

        plan = build_mol_plan(z, bonds, btype, bring)
        for stem in ("quad", "stretch", "angle"):
            buf[f"{stem}_atoms"].append(plan[f"{stem}_atoms"])
            buf[f"{stem}_sub"].append(plan[f"{stem}_sub"])
            offs[stem].append(offs[stem][-1] + len(plan[f"{stem}_atoms"]))
            sub_offs[stem].append(sub_offs[stem][-1]
                                  + len(plan[f"{stem}_atoms"]) * n)
        tot_rot += len(plan["quad_atoms"])

        if (row + 1) % 20000 == 0:
            print(f"[plan] {row + 1}/{n_rows} rot_bonds={tot_rot}", flush=True)

    np.save(os.path.join(out_dir, "n_atoms.npy"), n_atoms_out)
    for stem in ("quad", "stretch", "angle"):
        atoms = (np.concatenate(buf[f"{stem}_atoms"])
                 if buf[f"{stem}_atoms"] else np.zeros((0, 4), np.int16))
        sub = (np.concatenate(buf[f"{stem}_sub"])
               if buf[f"{stem}_sub"] else np.zeros(0, bool))
        np.save(os.path.join(out_dir, f"{stem}_atoms.npy"), atoms)
        np.save(os.path.join(out_dir, f"{stem}_sub.npy"), sub)
        np.save(os.path.join(out_dir, f"{stem}_offsets.npy"),
                np.asarray(offs[stem], dtype=np.int64))
        np.save(os.path.join(out_dir, f"{stem}_suboffsets.npy"),
                np.asarray(sub_offs[stem], dtype=np.int64))

    stats = {
        "cache": os.path.abspath(args.cache),
        "rows": int(n_rows),
        "rotatable_bonds": int(tot_rot),
        "stretch_ops": int(offs["stretch"][-1]),
        "angle_ops": int(offs["angle"][-1]),
        "quad_ops": int(offs["quad"][-1]),
        "rot_per_mol_mean": tot_rot / max(1, n_rows),
    }
    with open(os.path.join(out_dir, "plan_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
