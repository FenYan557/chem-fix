# -*- coding: utf-8 -*-
"""阶段 0b 训练样本构建：映射后的 RDKit 构象（模型输入） + 面定义下的
DFT 几何标签 + gap（架构文档 §五 / §7.3 / §5.2）。

每分子输出一条记录：

  模型输入（吃 RDKit 侧）：
    z          全原子原子序
    pos        best-of-N MMFF 构象坐标（全原子，RDKit 原子序）
    bonds      [[a, b, order, in_ring], ...]（全原子索引，order: 1/2/3/4）
    heavy_r / d_order   重原子映射审计（RDKit 重原子序 -> DFT 原始索引）

  几何标签（吃 DFT 侧，全部在**映射后**的共享骨架上）：
    planes     逐可修面角：
      type     1=①共轭面间 2=②sp³三角面间 3=③sp²-sp³混合 4=④饱和环褶皱
               （词表与 demol/geomhead.py 唯一权威一致）
      u, v     旋转轴（全原子索引；④ 为环虚拟对角键）
      side     手术子树（全原子索引；①②③ = 断轴后较小侧 BFS 子树含 H，
               ④ = 短弧原子 ∪ 其取代基 BFS 子树，端点不在内）
      depth    §2.2 执行序深度（axis(j) ⊆ subtree(i) ⇒ i 先于 j）
      ring_size  ④ 的环尺寸（其余 0）
      tau_r / tau_d   RDKit / DFT 面角（度，有号；quad 见 plane_census
               口径：①②③ = 两端最低序号重邻居锚，④ = 环 prev/a/b/next）
      cos_d / sin_d   DFT 面角（cos,sin）有向存储 —— 方向头/幅度头标签
      dtau     wrap180(τ_d − τ_r)（度）
      basin    最近盆地类别（geomhead 中心词表，数据侧预算供审计）
      delta    wrap(τ_d − μ_basin)（度，hurdle 幅度监督目标 δ_true）

  性质标签：gap（PCQ 原生 / M3D = lumo−homo）

关键步骤（全部单分子内完成，可并行）：
  1. ETKDGv3 × N + MMFF 选优（§7.3 best-of-16）
  2. 面枚举（拓扑，RDKit mol）：共轭分量规则 = plane_audit.py 口径
     （双键/芳香键连通成面 + 酰胺 C–N/O 例外；sp² 同分量单键 = 面内，
     不是面间自由度）；④ = SSSR 饱和环扇形虚拟对角键 N−3 根，
     稠环保守跳过（计数）
  3. 坐标映射：VF2 枚举全部等价映射，自同构消歧（§5.2）= 对**枚举出的
     全部面角**取 argmin Σ wrap180(Δτ)²（不是任意非环键 —— 与标签集
     严格同源，避免消歧口径与标签口径不一致）
  4. 手术子树 + §2.2 深度序（离线算好，corrector 直接消费）

用法：
  python scripts/data/build_training_pairs.py \
      --source m3d --parquet data/m3d/train0.parquet --limit 200 \
      --pairs-out data/m3d/train_pairs.jsonl.gz --stats-out data/m3d/train_pairs_stats.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import deque

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rdkit import Chem, RDLogger


def _geomhead_vocab():
    """从 demol/geomhead.py 源码**静态解析**面词表/盆地中心（不执行模块，
    避免数据 worker 为几个常量拉整个 torch）。

    词表唯一权威仍是 geomhead.py —— 这里只读字面量，解析失败才回退到
    与当前源码一致的硬编码值并打告警（同步责任在改动 geomhead 的人）。
    """
    import ast
    import math

    fallback = {
        "PLANE_CONJ": 1, "PLANE_SPSP": 2, "PLANE_SP2SP3": 3, "PLANE_RING": 4,
        "_BASIN_CENTERS": {1: (0.0, math.pi / 2.0),
                           2: (math.pi, math.pi / 3.0, -math.pi / 3.0),
                           3: (math.pi, math.pi / 3.0, -math.pi / 3.0)},
        "RING_PUCKER_CENTERS_DEG": {4: 30.0, 5: 45.0, 6: 55.0, 7: 60.0},
    }
    path = os.path.join(_ROOT, "demol", "geomhead.py")
    wanted = ("PLANE_CONJ", "PLANE_SPSP", "PLANE_SP2SP3", "PLANE_RING",
              "_BASIN_CENTERS", "RING_PUCKER_CENTERS_DEG")
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
        vals, ns = {}, {"math": math}
        for node in tree.body:      # 按源码顺序求值简单赋值（RHS 仅含
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 \
                    or not isinstance(node.targets[0], ast.Name):
                continue            # 字面量/math/已求值名字，不执行模块代码）
            name = node.targets[0].id
            if name not in wanted and not name.startswith("PLANE_"):
                continue
            try:
                ns[name] = vals[name] = eval(  # noqa: S307 本仓库受信源码
                    compile(ast.Expression(node.value), "<geomhead>",
                            "eval"), ns)
            except Exception:
                pass
        if {"PLANE_CONJ", "_BASIN_CENTERS", "RING_PUCKER_CENTERS_DEG"} \
                <= set(vals):
            vals["_BASIN_CENTERS"] = {
                int(k): tuple(float(x) for x in v)
                for k, v in vals["_BASIN_CENTERS"].items()}
            return vals
    except Exception as exc:                        # noqa: BLE001
        print(f"[warn] geomhead 静态解析失败（{exc}），用回退词表", flush=True)
    return fallback


_V = _geomhead_vocab()
PLANE_CONJ = _V["PLANE_CONJ"]
PLANE_SPSP = _V["PLANE_SPSP"]
PLANE_SP2SP3 = _V["PLANE_SP2SP3"]
PLANE_RING = _V["PLANE_RING"]
RING_PUCKER_CENTERS_DEG = {int(k): float(v) for k, v in
                           _V["RING_PUCKER_CENTERS_DEG"].items()}
_BASIN_CENTERS = _V["_BASIN_CENTERS"]
from map_pair_conformers import (  # noqa: E402
    MAX_ISO_DEFAULT,
    approx_bonds,
    dihedral,
    enumerate_iso_maps,
    gen_rdkit_conformer,
    heavy_frame,
    iter_m3d,
    iter_pcq,
    m3d_to_payload,
    wrap180,
)

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------- 面枚举
def conj_components(mol, heavy):
    """sp² 共轭分量（plane_audit 口径移植到 RDKit mol）。

    返回 comp[heavy_pos] = 分量号（非 sp² 为 −1）。规则：双键/芳香键连通
    的 sp² 原子成一个分量；单键仅在 羰基C—N/O（酰胺/酯/脲）时合并；
    其余 sp²–sp² 单键两端属不同分量（= ①类面间自由度）。
    """
    hpos = {a: k for k, a in enumerate(heavy)}
    n = len(heavy)
    sp2 = [mol.GetAtomWithIdx(a).GetHybridization()
           == Chem.HybridizationType.SP2 or mol.GetAtomWithIdx(a).GetIsAromatic()
           for a in heavy]
    dbl_to_os = [False] * n
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        x, y = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if x in hpos and y in hpos:          # 氢不在 hpos，两端都重才连
            adj[hpos[x]].append(hpos[y])
            adj[hpos[y]].append(hpos[x])
        if b.GetBondType() == Chem.BondType.DOUBLE:
            zx = mol.GetAtomWithIdx(x).GetAtomicNum()
            zy = mol.GetAtomWithIdx(y).GetAtomicNum()
            if zx == 6 and zy in (8, 16) and x in hpos:
                dbl_to_os[hpos[x]] = True
            if zy == 6 and zx in (8, 16) and y in hpos:
                dbl_to_os[hpos[y]] = True
    carbonyl = [bool(sp2[k]) and mol.GetAtomWithIdx(heavy[k]).GetAtomicNum() == 6
                and dbl_to_os[k] for k in range(n)]

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for b in mol.GetBonds():
        x, y = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if x not in hpos or y not in hpos:
            continue
        i, j = hpos[x], hpos[y]
        if not (sp2[i] and sp2[j]):
            continue
        bt = b.GetBondType()
        if bt in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC):
            union(i, j)
        elif bt == Chem.BondType.SINGLE:
            zx, zy = mol.GetAtomWithIdx(x).GetAtomicNum(), \
                mol.GetAtomWithIdx(y).GetAtomicNum()
            if (carbonyl[i] and zy in (7, 8)) or (carbonyl[j] and zx in (7, 8)):
                union(i, j)

    comp = [-1] * n
    nxt = 0
    for k in range(n):
        if sp2[k]:
            r = find(k)
            if comp[r] == -1:
                comp[r] = nxt
                nxt += 1
            comp[k] = comp[r]
    return comp


def enumerate_planes(mol, heavy, adj_h, bonds_h, ring_h):
    """枚举可修面角（§5.1 的 ①②③④）。返回 (angles, n_ring_skipped)。

    angle 字段：kind('bond'/'ring')、type、quad 四元组（heavy 位置索引，
    τ = dihedral(quad)）、u/v（heavy 位置）、ring_size、ring（④ 的环原子
    heavy 位置列表）。
    """
    comp = conj_components(mol, heavy)
    hpos = {a: k for k, a in enumerate(heavy)}
    sp2 = [mol.GetAtomWithIdx(a).GetHybridization()
           == Chem.HybridizationType.SP2 or mol.GetAtomWithIdx(a).GetIsAromatic()
           for a in heavy]

    angles = []
    for (i, j), rg in zip(bonds_h, ring_h):
        if rg:
            continue
        b = mol.GetBondBetweenAtoms(heavy[i], heavy[j])
        if b.GetBondType() != Chem.BondType.SINGLE:
            continue
        ni = [a for a in adj_h[i] if a != j]
        nj = [a for a in adj_h[j] if a != i]
        if not ni or not nj:
            continue                          # 端点只一个重邻居，无面角
        a, c = min(ni), min(nj)
        if sp2[i] and sp2[j]:
            if comp[i] < 0 or comp[i] == comp[j]:
                continue                      # 同共轭分量 = 面内，非自由度
            ptype = PLANE_CONJ                # ①
        elif sp2[i] != sp2[j]:
            ptype = PLANE_SP2SP3              # ③
        else:
            ptype = PLANE_SPSP                # ②
        angles.append({"kind": "bond", "type": int(ptype), "u": i, "v": j,
                       "quad": (a, i, j, c), "ring_size": 0,
                       "ring": None})

    # ---- ④ 饱和环褶皱：SSSR 环，扇形虚拟对角键 N−3 根
    ring_info = mol.GetRingInfo()
    atom_rings = [r for r in ring_info.AtomRings()]
    share = {}
    for rid, r in enumerate(atom_rings):
        for a in r:
            share.setdefault(a, []).append(rid)
    n_skipped = 0
    for r in atom_rings:
        rset = set(r)
        if any(len(share[a]) > 1 for a in r):
            n_skipped += 1                    # 稠环保守跳过
            continue
        if not all(h in hpos for h in r):
            continue
        sat = True
        for a in r:
            at = mol.GetAtomWithIdx(a)
            if at.GetIsAromatic() or at.GetHybridization() \
                    != Chem.HybridizationType.SP3:
                sat = False
                break
        if not sat:
            continue                          # 非饱和环（芳香/含双键）= ⑤类
        n = len(r)
        if n not in RING_PUCKER_CENTERS_DEG:
            n_skipped += 1
            continue
        rh = [hpos[a] for a in r]             # heavy 位置，环遍历序
        for k in range(2, n - 1):             # 扇形对角 (r0, rk)，k=2..n-2
            a, b = rh[0], rh[k]
            angles.append({"kind": "ring", "type": int(PLANE_RING),
                           "u": a, "v": b,
                           "quad": (rh[k - 1], a, b, rh[(k + 1) % n]),
                           "ring_size": n, "ring": rh})
    return angles, n_skipped


def angle_taus(angles, pos):
    """逐面角 τ（度，有号）。"""
    return [dihedral(pos[a], pos[b], pos[c], pos[d])
            for an in angles for a, b, c, d in [an["quad"]]]


# ---------------------------------------------------------------- 盆地标签
def basin_centers_deg(ptype, ring_size):
    if ptype == PLANE_RING:
        mag = RING_PUCKER_CENTERS_DEG[int(ring_size)]
        return [mag, -mag]
    return [np.degrees(c) for c in _BASIN_CENTERS[int(ptype)]]


def basin_label(tau_deg, ptype, ring_size):
    """最近盆地类别 + δ_true = wrap(τ − μ_cls)（度）。"""
    cs = basin_centers_deg(ptype, ring_size)
    d = [abs(wrap180(t - tau_deg)) for t in cs]
    cls = int(np.argmin(d))
    delta = wrap180(tau_deg - cs[cls])
    return cls, round(float(delta), 4)


# ---------------------------------------------------------------- 手术子树
def full_adjacency(mol):
    adj = [[] for _ in range(mol.GetNumAtoms())]
    for b in mol.GetBonds():
        x, y = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[x].append(y)
        adj[y].append(x)
    return adj


def component_from(adj, start, blocked_edges):
    """从 start BFS，禁走 blocked_edges 内的无向边。返回可达原子集。"""
    seen = {start}
    dq = deque([start])
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y in seen or frozenset((x, y)) in blocked_edges:
                continue
            seen.add(y)
            dq.append(y)
    return seen


def bond_side_atoms(mol, adj, u, v):
    """①②③：断轴 (u,v) 后较小侧的 BFS 子树（含 H/取代基；轴端点固定，
    不在 side 内）。"""
    cut = {frozenset((u, v))}
    cu = component_from(adj, u, cut) - {v}
    cv = component_from(adj, v, cut) - {u}
    side = cu if len(cu) <= len(cv) else cv
    return sorted(side - {u, v})


def ring_side_atoms(adj, ring_full, ia, ib):
    """④：短弧原子 ∪ 其取代基子树（BFS 不穿过轴端点 a/b）。

    ring_full = 环原子全原子索引（遍历序），ia/ib = 轴端点在环上的位置。
    """
    n = len(ring_full)
    a, b = ring_full[ia], ring_full[ib]
    arc1 = [ring_full[k % n] for k in range(ia + 1, ib)]            # 短/长待比
    arc2 = [ring_full[k % n] for k in range(ib + 1, ia + n)]
    short = arc1 if len(arc1) <= len(arc2) else arc2
    if not short:
        return []
    blocked = {a, b}
    seen = set(short)
    dq = deque(short)
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y in seen or y in blocked:
                continue
            seen.add(y)
            dq.append(y)
    return sorted(seen)


def assign_depths(angles, sides):
    """§2.2 执行序深度：axis(j) ⊆ subtree(i) ⇒ i 先于 j；深度 = 最长链。"""
    axis = [(an["u_full"], an["v_full"]) for an in angles]
    side_sets = [set(s) for s in sides]
    # 松弛法取最长链（包含关系无环；Q 很小，O(Q^3) 无感）
    depths = [0] * len(angles)
    for _ in range(len(angles)):
        changed = False
        for j in range(len(angles)):
            for i in range(len(angles)):
                if i == j:
                    continue
                if axis[j][0] in side_sets[i] and axis[j][1] in side_sets[i] \
                        and depths[j] < depths[i] + 1:
                    depths[j] = depths[i] + 1
                    changed = True
        if not changed:
            break
    return depths


def exec_order(angles, sides, depths):
    """确定性拓扑执行序（Kahn，按 (depth, idx) 取最小）。

    返回 (order, has_cycle)：order[j] = op j 在串行执行序列中的位置。
    包含关系成环时（键手术与环手术子树互相嵌入，糖分子实测存在）
    剩余节点按索引追加并置 has_cycle —— 逐 op 串行 + 现算转轴的 corrector
    任何顺序都保键长键角（架构文档 §2.2），环只影响分层并行化的合法性。
    """
    import heapq
    q = len(angles)
    axis = [(an["u_full"], an["v_full"]) for an in angles]
    side_sets = [set(s) for s in sides]
    preds = [set() for _ in range(q)]       # j 的前置（必须先做）
    succs = [set() for _ in range(q)]
    for i in range(q):
        for j in range(q):
            if i != j and axis[j][0] in side_sets[i] \
                    and axis[j][1] in side_sets[i]:
                preds[j].add(i)
                succs[i].add(j)
    heap = [(depths[i], i) for i in range(q) if not preds[i]]
    heapq.heapify(heap)
    order = [None] * q
    seq = 0
    done = set()
    while heap:
        _, i = heapq.heappop(heap)
        if i in done:
            continue
        done.add(i)
        order[i] = seq
        seq += 1
        for j in succs[i]:
            preds[j].discard(i)
            if not preds[j]:
                heapq.heappush(heap, (depths[j], j))
    has_cycle = seq < q
    for i in range(q):                      # 成环节点按索引收尾
        if order[i] is None:
            order[i] = seq
            seq += 1
    return order, has_cycle


# ---------------------------------------------------------------- 单分子流程
def process_one(payload):
    """返回 (record, err, per_mol_stats)。"""
    key, smiles, z_d, pos_d, gap, n_conf, seed, max_iso, bonds_d = payload
    z_d = np.asarray(z_d, dtype=np.int64)
    pos_d = np.asarray(pos_d, dtype=np.float64)

    mol, pos_all = gen_rdkit_conformer(smiles, n_conf, seed)
    if mol is None:
        return None, f"{key}: rdkit embed failed", None
    heavy, z_h, adj_h, bonds_h, ring_h, _hyb = heavy_frame(mol)
    if len(heavy) < 3:
        return None, f"{key}: skeleton too small", None

    # ---- 面枚举（拓扑，RDKit 侧）
    angles, n_ring_skipped = enumerate_planes(mol, heavy, adj_h, bonds_h,
                                              ring_h)

    # ---- DFT 侧 + 同构候选
    heavy_d = [k for k, zz in enumerate(z_d) if zz > 1]
    z_dh = z_d[heavy_d]
    if len(heavy_d) != len(heavy):
        return None, f"{key}: heavy-atom count mismatch", None
    if sorted(z_dh.tolist()) != sorted(z_h.tolist()):
        return None, f"{key}: heavy-atom composition mismatch", None
    pos_d_h = pos_d[heavy_d]
    if bonds_d is None:
        bonds_d = approx_bonds(pos_d_h, z_dh)
    cands, truncated = enumerate_iso_maps(z_h, bonds_h, z_dh, bonds_d,
                                          max_iso)
    if not cands:
        return None, f"{key}: no isomorphism", None

    # ---- 自同构消歧（§5.2）：对枚举出的全部面角取 argmin Σ wrap180(Δτ)²
    pos_r_h = pos_all[heavy]
    taus_r = angle_taus(angles, pos_r_h) if angles else []
    best, best_score = None, None
    for perm in cands:
        d_al = pos_d_h[np.asarray(perm)]
        taus_d = angle_taus(angles, d_al) if angles else []
        s = sum(wrap180(tr - td) ** 2 for tr, td in zip(taus_r, taus_d))
        if best_score is None or s < best_score:
            best, best_score = perm, s
    if best is None:
        return None, f"{key}: disambiguation failed", None
    pos_d_al = pos_d_h[best]
    taus_d = angle_taus(angles, pos_d_al) if angles else []

    # ---- 手术子树 + 深度（全原子索引）
    adj_full = full_adjacency(mol)
    plane_recs = []
    sides = []
    for an, tr, td in zip(angles, taus_r, taus_d):
        u_full, v_full = heavy[an["u"]], heavy[an["v"]]
        if an["kind"] == "bond":
            side = bond_side_atoms(mol, adj_full, u_full, v_full)
        else:
            ring_full = [heavy[p] for p in an["ring"]]
            ia = an["ring"].index(an["u"])
            ib = an["ring"].index(an["v"])
            side = ring_side_atoms(adj_full, ring_full, ia, ib)
        an = dict(an, u_full=u_full, v_full=v_full)
        plane_recs.append(an)
        sides.append(side)
    depths = assign_depths(plane_recs, sides) if plane_recs else []
    eorder, order_cycle = exec_order(plane_recs, sides, depths) \
        if plane_recs else ([], False)

    # ---- 逐面角标签
    planes = []
    for an, tr, td, side, dep in zip(plane_recs, taus_r, taus_d, sides,
                                     depths):
        cls_r, _ = basin_label(tr, an["type"], an["ring_size"])
        cls_d, delta = basin_label(td, an["type"], an["ring_size"])
        rad_d = np.radians(td)
        planes.append({
            "type": an["type"], "u": an["u_full"], "v": an["v_full"],
            "side": [int(s) for s in side], "depth": int(dep),
            "order": int(eorder[len(planes)]),
            "ring_size": an["ring_size"],
            "tau_r": round(float(tr), 4), "tau_d": round(float(td), 4),
            "cos_d": round(float(np.cos(rad_d)), 6),
            "sin_d": round(float(np.sin(rad_d)), 6),
            "dtau": round(float(wrap180(td - tr)), 4),
            "basin": cls_d, "basin_r": cls_r, "delta": delta,
        })

    # ---- 全原子模型输入（RDKit 侧）
    bonds_full = []
    for b in mol.GetBonds():
        bt = b.GetBondType()
        order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
                 Chem.BondType.TRIPLE: 3,
                 Chem.BondType.AROMATIC: 4}.get(bt, 1)
        bonds_full.append([b.GetBeginAtomIdx(), b.GetEndAtomIdx(), order,
                           int(b.IsInRing())])
    d_order = [heavy_d[p] for p in best]

    record = {
        "key": key, "smiles": smiles, "gap": gap,
        "z": [int(mol.GetAtomWithIdx(a).GetAtomicNum())
              for a in range(mol.GetNumAtoms())],
        "pos": np.round(pos_all, 6).tolist(),
        "bonds": bonds_full,
        "heavy_r": [int(a) for a in heavy],
        "d_order": [int(x) for x in d_order],
        "n_iso_candidates": len(cands), "iso_truncated": truncated,
        "map_score_deg2": round(float(best_score or 0.0), 3),
        "n_ring_skipped": n_ring_skipped,
        "order_cycle": bool(order_cycle),
        "planes": planes,
    }
    stats = {"n_planes": len(planes), "n_ring_skipped": n_ring_skipped,
             "iso_truncated": int(truncated), "order_cycle": order_cycle}
    return record, None, stats


# ---------------------------------------------------------------- 汇总
def summarize(records):
    def stat(vals, nd=3):
        v = np.asarray(vals, dtype=np.float64)
        if not len(v):
            return None
        return {"n": int(len(v)), "mean": round(float(v.mean()), nd),
                "median": round(float(np.percentile(v, 50)), nd),
                "p90": round(float(np.percentile(v, 90)), nd)}

    types = {PLANE_CONJ: "conj", PLANE_SPSP: "spsp", PLANE_SP2SP3: "sp2sp3",
             PLANE_RING: "ring"}
    out = {"n_molecules": len(records), "by_type": {}}
    per_type = {}
    for r in records:
        for p in r["planes"]:
            per_type.setdefault(p["type"], []).append(p)
    for t, name in types.items():
        ps = per_type.get(t, [])
        dtau = [abs(p["dtau"]) for p in ps]
        flip = [p["basin"] != p["basin_r"] for p in ps]
        entry = {"n_angles": len(ps),
                 "abs_dtau_deg": stat(dtau),
                 "basin_flip_frac": round(float(np.mean(flip)), 4)
                 if flip else None}
        if t == PLANE_RING:
            by_size = {}
            for p in ps:
                by_size.setdefault(p["ring_size"], []).append(p)
            entry["by_ring_size"] = {
                s: {"n": len(v),
                    "abs_dtau_deg": stat([abs(p["dtau"]) for p in v]),
                    "basin_flip_frac": round(float(np.mean(
                        [p["basin"] != p["basin_r"] for p in v])), 4)}
                for s, v in sorted(by_size.items())}
        out["by_type"][name] = entry
    out["n_multi_iso"] = sum(1 for r in records if r["n_iso_candidates"] > 1)
    out["n_iso_truncated"] = sum(1 for r in records if r["iso_truncated"])
    out["n_ring_skipped_mols"] = sum(1 for r in records
                                     if r["n_ring_skipped"])
    out["n_order_cycle_mols"] = sum(1 for r in records if r["order_cycle"])
    out["planes_per_mol_mean"] = round(float(np.mean(
        [len(r["planes"]) for r in records])), 3) if records else 0.0
    return out


def main():
    ap = argparse.ArgumentParser(
        description="阶段 0b 训练样本：RDKit 输入 + 面定义 DFT 标签 + gap")
    ap.add_argument("--source", choices=["pcq", "m3d"], required=True)
    ap.add_argument("--jsonl", help="PCQ jsonl.gz 路径")
    ap.add_argument("--parquet", help="M3D parquet 路径")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-conf", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iso", type=int, default=MAX_ISO_DEFAULT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pairs-out", required=True)
    ap.add_argument("--stats-out", required=True)
    args = ap.parse_args()

    if args.source == "pcq":
        if not args.jsonl:
            ap.error("--source pcq 需要 --jsonl")
        src = iter_pcq(args.jsonl, args.limit)

        def to_payload(it):
            key, smi, z, pos, gap = it
            return (key, smi, z, pos, gap, args.n_conf,
                    args.seed + int(key), args.max_iso, None)
    else:
        if not args.parquet:
            ap.error("--source m3d 需要 --parquet")
        src = iter_m3d(args.parquet, args.limit)
        to_payload = lambda it: m3d_to_payload(it, args.n_conf, args.seed,
                                               args.max_iso)

    records, fails = [], []
    t0 = time.time()

    def consume(res):
        rec, err, _ = res
        if rec is None:
            fails.append(err)
        else:
            records.append(rec)

    if args.workers > 1:
        import multiprocessing as mp

        def payload_iter():
            for it in src:
                p = to_payload(it)
                if p is None:
                    fails.append("sdf parse")
                    continue
                yield p

        with mp.Pool(args.workers) as pool:
            for res in pool.imap_unordered(process_one, payload_iter(),
                                           chunksize=4):
                consume(res)
    else:
        for it in src:
            payload = to_payload(it)
            if payload is None:
                fails.append("sdf parse")
                continue
            consume(process_one(payload))

    os.makedirs(os.path.dirname(os.path.abspath(args.pairs_out)),
                exist_ok=True)
    with gzip.open(args.pairs_out, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    stats = summarize(records)
    stats.update({"source": args.source, "n_conf": args.n_conf,
                  "n_fail": len(fails), "fail_examples": fails[:20],
                  "minutes": round((time.time() - t0) / 60, 2)})
    with open(args.stats_out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[done] pairs -> {args.pairs_out}")
    print(f"[done] stats -> {args.stats_out}")


if __name__ == "__main__":
    main()
