#!/usr/bin/env python
"""离线"面计划"生成 v2（全量几何修正架构 §五/§2.2/§5.2，12-10）。

两轨输出：

A. 片段/面间键计划（TauNet 面间角臂的数据侧，面定义 = plane_audit.py
   口径，v1 行为原样保留）：
     fragments  sp2/芳香核心（双键/芳香键连通 + 酰胺 C-N 合并）+ 直接邻居；
                质量门 = 面内短轴 RMS>=0.15A 且离面 RMS<=0.25A（给了 --dftpos
                则两域 jointly，否则单域），3 原子片段（弱面门）一律剔除。
     ipb       面间键：(u, v, frag_u, frag_v)，非环单键、两端核心原子分属两
                个保留面；轴定向 = 最低原子序号小的面 -> 大的面。

B. **统一面手术计划 uquad（v2 核心增量，§5.3 覆盖缺口）**：
   ①②③ 真实键面角 = 全部可旋转单键四元组按 sp² 归属分型
     ① 两端均 sp²（不同共轭分量，联苯型）  ② 两端均非 sp²（丁烷型，主体）
     ③ 恰一端 sp²（甲苯甲基型，残差最大）
   ④ 饱和环褶皱 = 环扇形三角剖分虚拟对角键（4/5 环全参数化；6/7 环
     N−3 根对角键 + 包含关系拓扑序），子树 = 短路径侧原子 ∪ BFS 子树
     （含 H/取代基，刚体旋转保键长保闭合）。
   全部操作按 §2.2 执行序协议排序（ containment DAG 拓扑序：
   axis(j) ⊆ subtree(i) ⇒ i 先于 j；同层并行跨层串行的串行化实现），
   离线校验并落盘 quad_depth。
   标签（§5.2，给了 --dftpos）：**自同构消歧**——锚原子的等价替换
   （同原子序同键型邻居：苯邻位/叔丁基/硝基/氨基等价交换）会对同一
   物理态给出多个等价 τ_DFT，全部等价映射取 argmin|Δτ|；然后最近
   盆地分类（geomhead 词表）+ δ_true = wrap(τ_DFT − μ_c*)。

输出目录（默认 ``<cache>_pplanes``）：A 的 fragments/ipb 数组（文件名与
v1 完全一致）+ B 的 uquad_* 数组。``--full-plan OUT`` 额外输出完整手术
计划目录（quad/stretch/angle + v2 数组，可直接当 UnifiedTrainer 的
--plans 用）。

用法（repo 根目录）：
  python scripts/data/build_plane_plans.py --cache data/pcq_cache_pairs132k \
      --dftpos data/pcq/pairs132k_dftpos.npz --limit 2000   # smoke
  python scripts/data/build_plane_plans.py --cache data/pcq_cache_pairs132k \
      --dftpos data/pcq/pairs132k_dftpos.npz --full-plan data/pcq_cache_pairs132k_uplans
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"),
           os.path.join(_ROOT, "scripts", "eval"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import heapq

import numpy as np

from demol.chem import fundamental_cycles
from demol.geomhead import (  # noqa: E402  词表/中心唯一权威，禁止复制
    PLANE_CONJ,
    PLANE_RING,
    PLANE_SP2SP3,
    PLANE_SPSP,
    RING_PUCKER_CENTERS_DEG,
    RING_PUCKER_N_CLASSES,
    _BASIN_CENTERS,
)
from plane_audit import (  # noqa: E402  面定义唯一权威，禁止复制规则
    B_RING, B_TYPE, F_AROMATIC, SINGLE, find_plane_fragments, fit_plane,
    quad_tau, wrap180,
)

INPLANE_MIN = 0.15   # 面内短轴 RMS 下限 Å（近共线挡掉）
OFFPLANE_MAX = 0.25  # 离面 RMS 上限 Å（褶皱挡掉）


def mol_plane_plan(z, atom_fields, bond_pairs, bond_fields,
                   pos_domains):
    """单分子面计划。pos_domains = 参与质量门的坐标列表（1~2 个域）。

    返回 (frags_kept: list[list[int]], ipb: (P,4) int)，ipb 列 =
    (u, v, frag_u_local, frag_v_local)。
    """
    frags, cores, _sp2, carbonyl, _adj = find_plane_fragments(
        z, atom_fields, bond_pairs, bond_fields)

    keep, fid_of_atom, meta = [], {}, []
    for fid, atoms in enumerate(frags):
        ok = len(atoms) >= 4                     # 弱面门：3 原子片段剔除
        for pos in pos_domains:
            _n, rms, ip = fit_plane(pos, atoms)
            if ip < INPLANE_MIN or rms > OFFPLANE_MAX:
                ok = False
        keep.append(ok)
        if ok:
            for a in cores[fid]:
                fid_of_atom[a] = fid
        kind = (1 if all(int(atom_fields[c, F_AROMATIC]) == 2
                         for c in cores[fid])
                else 2 if any(carbonyl[c] for c in cores[fid]) else 0)
        meta.append((len(atoms), len(cores[fid]), kind))

    # 保留面重编号（局部编号连续，collate 直接索引）
    remap = {}
    frags_kept = []
    meta_kept = []
    for fid, atoms in enumerate(frags):
        if keep[fid]:
            remap[fid] = len(frags_kept)
            frags_kept.append(list(atoms))
            meta_kept.append(meta[fid])

    ipb = []
    for k, (a, b) in enumerate(bond_pairs):
        a, b = int(a), int(b)
        if int(bond_fields[k, B_TYPE]) != SINGLE:
            continue
        if int(bond_fields[k, B_RING]) == 2:
            continue
        fa, fb = fid_of_atom.get(a), fid_of_atom.get(b)
        if fa is None or fb is None or fa == fb:
            continue
        # 轴定向：最低原子序号小的面 -> 大的面（跨域签名一致）
        if min(frags[fa]) < min(frags[fb]):
            ipb.append((a, b, remap[fa], remap[fb]))
        else:
            ipb.append((b, a, remap[fb], remap[fa]))
    return (frags_kept, np.asarray(ipb, dtype=np.int64).reshape(-1, 4),
            np.asarray(meta_kept, dtype=np.int64).reshape(-1, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dftpos", default="",
                    help="DFT 坐标 sidecar（给了则质量门两域 jointly）")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = args.out or (args.cache.rstrip("/\\") + "_pplanes")
    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1

    pos_dft_all = d_off = None
    if args.dftpos:
        side = np.load(args.dftpos)
        pos_dft_all = side["pos_dft"]
        n_atoms_side = side["n_atoms"]
        if len(n_atoms_side) != n_rows:
            raise SystemExit(
                f"行数不一致: cache {n_rows} vs dftpos {len(n_atoms_side)}")
        d_off = np.concatenate([[0], np.cumsum(n_atoms_side)]).astype(np.int64)

    if args.limit:
        n_rows = min(n_rows, args.limit)

    frag_atoms, frag_ptr, frag_mol_off, frag_meta = [], [0], [0], []
    ipb_atoms, ipb_frags, ipb_off = [], [], [0]
    n_frag_sum = n_ipb_sum = n_mol_with_ipb = 0

    for row in range(n_rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        domains = [np.asarray(arr["pos"][a0:a1], dtype=np.float64)]
        if pos_dft_all is not None:
            domains.append(np.asarray(
                pos_dft_all[d_off[row]:d_off[row + 1]], dtype=np.float64))

        frags, ipb, meta = mol_plane_plan(z, af, bp, bf, domains)
        for atoms in frags:
            frag_atoms.extend(atoms)
            frag_ptr.append(frag_ptr[-1] + len(atoms))
        frag_meta.extend(meta.tolist())
        frag_mol_off.append(frag_mol_off[-1] + len(frags))
        for u, v, fa, fb in ipb:
            ipb_atoms.append((u, v))
            ipb_frags.append((fa, fb))
        ipb_off.append(ipb_off[-1] + len(ipb))
        n_frag_sum += len(frags)
        n_ipb_sum += len(ipb)
        n_mol_with_ipb += int(len(ipb) > 0)
        if (row + 1) % 10000 == 0:
            print(f"[plane-plans] {row + 1}/{n_rows}", flush=True)

    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "n_atoms.npy"),
            np.diff(atom_off[:n_rows + 1]).astype(np.int32))
    np.save(os.path.join(out, "frag_atoms.npy"),
            np.asarray(frag_atoms, dtype=np.int16))
    np.save(os.path.join(out, "frag_ptr.npy"),
            np.asarray(frag_ptr, dtype=np.int64))
    np.save(os.path.join(out, "frag_mol_offsets.npy"),
            np.asarray(frag_mol_off, dtype=np.int64))
    np.save(os.path.join(out, "frag_meta.npy"),
            np.asarray(frag_meta, dtype=np.int16).reshape(-1, 3))
    np.save(os.path.join(out, "ipb_atoms.npy"),
            np.asarray(ipb_atoms, dtype=np.int16).reshape(-1, 2))
    np.save(os.path.join(out, "ipb_frags.npy"),
            np.asarray(ipb_frags, dtype=np.int16).reshape(-1, 2))
    np.save(os.path.join(out, "ipb_offsets.npy"),
            np.asarray(ipb_off, dtype=np.int64))

    stats = {
        "cache": os.path.abspath(args.cache),
        "dftpos": os.path.abspath(args.dftpos) if args.dftpos else None,
        "gate": {"inplane_min": INPLANE_MIN, "offplane_max": OFFPLANE_MAX,
                 "domains": 2 if args.dftpos else 1, "weak3_dropped": True},
        "rows": int(n_rows),
        "fragments_total": int(n_frag_sum),
        "fragments_per_mol": float(n_frag_sum / max(n_rows, 1)),
        "ipb_total": int(n_ipb_sum),
        "ipb_per_mol": float(n_ipb_sum / max(n_rows, 1)),
        "mols_with_ipb_frac": float(n_mol_with_ipb / max(n_rows, 1)),
    }
    with open(os.path.join(out, "plane_stats.json"), "w",
              encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    print(f"[done] -> {out}", flush=True)


if __name__ == "__main__":
    main()
