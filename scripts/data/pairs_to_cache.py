#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pairs_to_cache.py —— 阶段 0b pairs(jsonl) → 训练可直接消费的 cache + plan 数组。

背景（2026-12-10 双审计结论，见对话记录/架构文档 §7.3）：
build_training_pairs.py 的产物是"坐标映射后"的记录（z/pos/bonds/planes），
训练器（轨道 A UnifiedTrainer / 轨道 B GotenTrack）消费的是
  * QM9Dataset 兼容 cache（demol/qm9.py CACHE_ARRAYS，write_cache 布局）
  * corrector 手术计划目录（PLAN_ARRAYS + V2_ARRAYS）
本脚本就是那层转换器。pairs 与训练器之间的全部口径差在这里一次性消除：

  1. 【致命】τ 符号：pairs 的 dihedral 与 corrector.batch_torsion_cossin
     严格反号（τ_pairs ≡ −τ_trainer，数值验证残差 1e-13°）。
     => 所有 τ 系量取负后用 geomhead 盆地中心**重算** basin/delta
        （basin 不能镜像映射：① 中心 {0°,90°} 非对称）。
  2. 【致命】basin 编号：pairs 0 起（argmin 序号）↔ geomhead 1..C
     （0 号槽 = "保持"，永不是监督标签）。=> quad_basin = cls + 1。
  3. 【单位】delta 度 → 弧度（corrector.py V2 注释明写弧度）。
  4. 【单位】gap：--gap-unit ha（QM9，csv 注释写 eV 是错的，实测均值
     0.26 Ha）→ ×HA_TO_MEV；ev（PCQ/M3D）→ ×1000。cache 口径 = meV
     （demol/qm9.py target_values 同口径）。其余 11 列填 NaN
     （TargetStandardizer nanmean/nanstd、property_loss isfinite 掩码）。
  5. 【顺序】planes 落盘是枚举序 => 按 order 字段（Kahn 执行序）重排。
  6. 【quad 重建】①②③：锚 = 轴两端最小序号重邻居（heavy_r 升序 ⇒
     heavy 位次最小 = 全索引最小）；④：重建 RDKit mol → AtomRings，
     锚 = v 的两个环邻居，二义性用 |−tau_r| 实测消歧。
  7. 【侧向奇偶】corrector 约定"+dtau ⇒ τ 增"要求 quad_sub 含 d 锚：
     ①②③ side 在 u 侧 ⇒ quad 翻转为 (d,v,u,a)（τ(d,v,u,a)≡τ(a,u,v,d)，
     标签不动）；④ side 含 prev 锚 ⇒ 翻转 (next,v,u,prev)。
  8. 【pos_dft】新协议（§7.3 纯 RDKit 输入）训练不需要 DFT 坐标；
     unified.py 侧补丁使 train_step 在 pos_dft 缺席时走预计算标签。

逐分子自校验：重建 quad 用训练器口径在 record pos 上实算 τ，必须等于
−tau_r（容差 0.05°，pos 6 位小数 + tau_r 4 位小数的舍入远小于此）。
不通过的平面**丢弃**（保留该分子其余平面与性质标签），计数进 stats。

用法：
  python scripts/data/pairs_to_cache.py \
      --pairs data/qm9_pairs/train.jsonl.gz \
      --cache-out data/qm9_pairs_cache --plans-out data/qm9_pairs_plans \
      --gap-unit ha --workers 28
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

# chem-fix 根目录入 path（demol.chem 是纯 numpy，无 torch 依赖）
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from demol.chem import (  # noqa: E402
    adjacency_from_pairs, shortest_path_distances, shared_atom_matrix)
from build_training_pairs import _geomhead_vocab  # noqa: E402

# geomhead 盆地中心词表（AST 解析，免 torch import；与训练器同一字面量）
_V = _geomhead_vocab()
_BASIN_CENTERS = _V["_BASIN_CENTERS"]            # 弧度，0 起
_RING_PUCKER_DEG = _V["RING_PUCKER_CENTERS_DEG"]
PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3, PLANE_RING = 1, 2, 3, 4

HA_TO_MEV = 27211.386245988                       # demol/qm9.py 同值
N_TARGETS = 12
GAP_COL = 4
TAU_TOL_DEG = 0.05
# 轴两端键角越界即退化（sp-sp 轴全共线，τ 无定义=无扭转自由度，
# builder 没过滤这类平面，其 τ/标签全是数值噪声——丢弃且计数）
DEGEN_ANGLE_DEG = 175.0

_BOND_TYPE = None  # rdkit 枚举延迟绑定（worker 里初始化）


# ---------------------------------------------------------------- 小工具
def wrap180(x: float) -> float:
    return (float(x) + 180.0) % 360.0 - 180.0


def basin_centers_deg(ptype: int, ring_size: int) -> list[float]:
    if ptype == PLANE_RING:
        mag = _RING_PUCKER_DEG[int(ring_size)]
        return [mag, -mag]
    return [float(np.degrees(c)) for c in _BASIN_CENTERS[int(ptype)]]


def basin_label(tau_deg: float, ptype: int, ring_size: int):
    """与 build_training_pairs.basin_label 同逻辑（0 起 cls + δ_true 度）。"""
    cs = basin_centers_deg(ptype, ring_size)
    d = [abs(wrap180(t - tau_deg)) for t in cs]
    cls = int(np.argmin(d))
    return cls, wrap180(tau_deg - cs[cls])


def trainer_tau_deg(quad, pos) -> float:
    """corrector.batch_torsion_cossin 的 numpy/度版本（符号权威约定）。"""
    a, f, r, d = [pos[i].astype(np.float64) for i in quad]
    b0, b1, b2 = a - f, r - f, d - r
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    x = float(v @ w)
    y = float(np.cross(b1n, v) @ w)
    return math.degrees(math.atan2(y, x))


def quad_axis_degenerate(quad, pos, thresh_deg: float = DEGEN_ANGLE_DEG):
    """轴两端键角 a-f-r / f-r-d 任一接近 180°（或 0°）=> τ 无定义。"""
    a, f, r, d = [pos[i].astype(np.float64) for i in quad]
    for p0, p1, p2 in ((a, f, r), (f, r, d)):
        v1 = p0 - p1
        v2 = p2 - p1
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-8 or n2 < 1e-8:
            return True
        cos = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
        ang = math.degrees(math.acos(cos))
        if ang > thresh_deg or ang < 180.0 - thresh_deg:
            return True
    return False


# ---------------------------------------------------------------- mol 重建
def rebuild_mol(z, bonds):
    """从记录的 (z, bonds) 精确重建 RDKit mol（与 builder 的 ETKDG mol
    同图同键级；atom 序 = 记录序）。失败返回 None。"""
    from rdkit import Chem
    rw = Chem.RWMol()
    for zz in z:
        rw.AddAtom(Chem.Atom(int(zz)))
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
          3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    for a, b, order, _in_ring in bonds:
        rw.AddBond(int(a), int(b), bt.get(int(order), Chem.BondType.SINGLE))
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


# ---------------------------------------------------------------- 特征构建
def build_features(mol, z, pos, bonds):
    """复刻 features.featurize_with_rdkit 的字段语义（7 原子字段/5 键字段），
    但键级来自记录而非重新感知——保证与面枚举同口径。"""
    from demol.features import atom_class_of
    from demol.features import (
        HYBRID_UNKNOWN, HYBRID_S, HYBRID_SP, HYBRID_SP2, HYBRID_SP3)
    n = len(z)
    z_arr = np.asarray(z, dtype=np.int64)
    atom_class = atom_class_of(z_arr)
    atom_fields = np.zeros((n, 7), dtype=np.int16)
    for idx, atom in enumerate(mol.GetAtoms()):
        atom_fields[idx, 0] = atom_class[idx] + 1
        atom_fields[idx, 1] = min(atom.GetDegree(), 6) + 1
        chg = atom.GetFormalCharge()
        atom_fields[idx, 2] = 2 if chg == 0 else (1 if chg < 0 else 3)
        atom_fields[idx, 3] = min(atom.GetTotalNumHs(), 4) + 1
        hyb = str(atom.GetHybridization())
        atom_fields[idx, 4] = {"S": HYBRID_S, "SP": HYBRID_SP,
                               "SP2": HYBRID_SP2, "SP3": HYBRID_SP3}.get(
                                   hyb, HYBRID_UNKNOWN)
        atom_fields[idx, 5] = 2 if atom.GetIsAromatic() else 1
        atom_fields[idx, 6] = 2 if atom.IsInRing() else 1

    # 键对排序与 featurize_with_rdkit 一致（i<j 后按 i*n+j 字典序）
    pairs = np.asarray([[a, b] for a, b, _o, _r in bonds], dtype=np.int32)
    if pairs.size:
        pairs = np.sort(pairs, axis=1)
        ok = np.argsort(pairs[:, 0] * n + pairs[:, 1])
        pairs = pairs[ok]
    else:
        ok = np.zeros(0, dtype=np.int64)
        pairs = pairs.reshape(0, 2)
    m = pairs.shape[0]
    bond_fields = np.zeros((m, 5), dtype=np.int16)
    bond_class = np.zeros(m, dtype=np.int64)
    rdkit_bonds = {tuple(sorted((int(b.GetBeginAtomIdx()),
                                 int(b.GetEndAtomIdx())))): b
                   for b in mol.GetBonds()}
    rec_bonds = {tuple(sorted((int(a), int(b)))): (int(order), int(in_ring))
                 for a, b, order, in_ring in bonds}
    for k in range(m):
        a, b = int(pairs[k, 0]), int(pairs[k, 1])
        order, in_ring = rec_bonds[(a, b)]
        cls = order if 1 <= order <= 4 else 0
        bond_class[k] = cls
        bond_fields[k, 0] = cls
        rb = rdkit_bonds.get((a, b))
        bond_fields[k, 1] = 2 if (rb is not None and rb.GetIsConjugated()) else 1
        bond_fields[k, 2] = 2 if int(in_ring) else 1
        bond_fields[k, 3] = atom_class[a] + 1
        bond_fields[k, 4] = atom_class[b] + 1

    adj = adjacency_from_pairs(pairs, n)
    spd = shortest_path_distances(adj)
    shared = shared_atom_matrix(pairs).astype(np.int16)
    spd_line = shortest_path_distances(shared >= 0).astype(np.int8) \
        if m else np.zeros((0, 0), np.int8)
    return {
        "z": z_arr, "atom_class": atom_class, "atom_fields": atom_fields,
        "pos": np.asarray(pos, dtype=np.float32),
        "bond_pairs": pairs, "bond_fields": bond_fields,
        "bond_class": bond_class, "spd": spd,
        "line_shared": shared, "spd_line": spd_line,
    }


# ---------------------------------------------------------------- 计划构建
def _component_without_edge(adj, start, blocked_edge):
    """BFS 分量：从 start 出发，不走 blocked_edge=(u,v) 这条边。"""
    u, v = blocked_edge
    seen = {start}
    dq = deque([start])
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y in seen or (x, y) in ((u, v), (v, u)):
                continue
            seen.add(y)
            dq.append(y)
    return seen


def build_plan(mol, rec, pos):
    """record.planes -> (quads, subs, types, basins1, deltas_rad, rings,
    depths)（已按执行序排好、符号已转正、basin 已 +1）+ 计数器。

    返回 None 表示该分子计划整体不可用（mol 层面的问题）。"""
    planes = rec.get("planes") or []
    counters = {"n_planes": len(planes), "tau_mismatch": 0,
                "side_ambiguous": 0, "ring_missing": 0,
                "degenerate_axis": 0,
                "order_cycle": int(bool(rec.get("order_cycle")))}
    if not planes:
        return (np.zeros((0, 4), np.int32), np.zeros((0, len(rec["z"])), bool),
                [], [], [], [], []), counters

    z = rec["z"]
    n = len(z)
    heavy_neighbors = [[] for _ in range(n)]
    adj = [[] for _ in range(n)]
    for a, b, _o, _r in rec["bonds"]:
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
        if z[a] > 1 and z[b] > 1:
            heavy_neighbors[a].append(b)
            heavy_neighbors[b].append(a)

    rings = None          # 延迟构建
    rows = []
    for p in sorted(planes, key=lambda q: q["order"]):
        ptype, u, v = int(p["type"]), int(p["u"]), int(p["v"])
        side = [int(s) for s in p["side"]]
        ring_size = int(p["ring_size"])
        if ptype == PLANE_RING:
            if rings is None:
                rings = [tuple(r) for r in mol.GetRingInfo().AtomRings()]
            cands = [r for r in rings
                     if len(r) == ring_size and u in r and v in r]
            if not cands:
                counters["ring_missing"] += 1
                continue
            r0 = cands[0]
            k0 = r0.index(u)
            rr = r0[k0:] + r0[:k0]          # 旋转到 u 起手（builder: u=rh[0]）
            k = rr.index(v)
            if not (2 <= k <= len(rr) - 2):
                counters["ring_missing"] += 1
                continue
            prev_a, next_d = rr[k - 1], rr[(k + 1) % len(rr)]
            quad = (prev_a, u, v, next_d)
            # 侧向：side 含 d 锚(next) 才满足 +dtau⇒τ增；含 prev 则翻转
            sset = set(side)
            if next_d in sset and prev_a not in sset:
                pass
            elif prev_a in sset and next_d not in sset:
                quad = (next_d, v, u, prev_a)
            else:
                counters["side_ambiguous"] += 1
                continue
        else:
            nu = [a for a in heavy_neighbors[u] if a != v]
            nv = [a for a in heavy_neighbors[v] if a != u]
            if not nu or not nv:
                counters["side_ambiguous"] += 1
                continue
            a_min, d_min = min(nu), min(nv)
            comp_v = _component_without_edge(adj, v, (u, v))
            if side and side[0] in comp_v:
                quad = (a_min, u, v, d_min)
            elif side:
                quad = (d_min, v, u, a_min)   # τ(d,v,u,a)≡τ(a,u,v,d)
            else:
                quad = (a_min, u, v, d_min)
        # ---- 退化轴过滤（无扭转自由度，τ 标签是数值噪声）
        if quad_axis_degenerate(quad, pos):
            counters["degenerate_axis"] += 1
            continue
        # ---- 符号自校验：训练器口径 τ 必须 == −tau_r
        tau_hat = trainer_tau_deg(quad, pos)
        if abs(wrap180(tau_hat + float(p["tau_r"]))) > TAU_TOL_DEG:
            counters["tau_mismatch"] += 1
            continue
        # ---- 标签转正：τ_d 取负后按 geomhead 中心重算 basin/delta
        td = -float(p["tau_d"])
        cls0, delta_deg = basin_label(td, ptype, ring_size)
        sub = np.zeros(n, dtype=bool)
        sub[side] = True
        rows.append((quad, sub, ptype, cls0 + 1,
                     math.radians(delta_deg), ring_size, int(p["depth"])))

    if not rows:
        return (np.zeros((0, 4), np.int32), np.zeros((0, n), bool),
                [], [], [], [], []), counters
    quads = np.asarray([r[0] for r in rows], dtype=np.int32)
    subs = np.stack([r[1] for r in rows])
    return (quads, subs,
            [r[2] for r in rows], [r[3] for r in rows],
            [r[4] for r in rows], [r[5] for r in rows],
            [r[6] for r in rows]), counters


# ---------------------------------------------------------------- 单分子
def convert_one(args):
    """入参是**原始 jsonl 行字符串**（json 解析在 worker 内做，主进程不
    囤积记录——2.3M×16 构象的 M3D 全量解析曾把 62GB 内存打爆被 OOM kill）。"""
    line, gap_scale = args
    try:
        rec = json.loads(line)
        z, pos, bonds = rec["z"], rec["pos"], rec["bonds"]
        mol = rebuild_mol(z, bonds)
        if mol is None:
            return None, {"mol_fail": 1}
        feats = build_features(mol, z, pos, bonds)
        plan, counters = build_plan(mol, rec, feats["pos"])
        gap = rec.get("gap")
        targets = np.full(N_TARGETS, np.nan, dtype=np.float32)
        if gap is not None:
            targets[GAP_COL] = float(gap) * gap_scale
        counters.setdefault("mol_fail", 0)
        return {"feats": feats, "plan": plan, "targets": targets,
                "index": int(rec["key"])}, counters
    except Exception:
        # 单条坏记录（rebuild_mol AddBond / ring_size KeyError / 坏 key 等）
        # 不杀死整个 Pool 批次：计 mol_fail 跳过
        return None, {"mol_fail": 1, "mol_exception": 1}


# ---------------------------------------------------------------- 写出
def write_cache(rows, out_dir):
    """demol/qm9.py write_cache 的等价本地版（免 torch import）。"""
    os.makedirs(out_dir, exist_ok=True)
    acc = {k: [] for k in ("z", "atom_class", "atom_fields", "pos",
                           "bond_pairs", "bond_fields", "bond_class",
                           "spd", "spd_line", "line_shared")}
    targets, index = [], []
    offs = {k: [0] for k in ("atom", "bond", "spd", "spd_line", "line")}
    for r in rows:
        f = r["feats"]
        n, m = f["z"].shape[0], f["bond_pairs"].shape[0]
        acc["z"].append(f["z"].astype(np.int16))
        acc["atom_class"].append(f["atom_class"].astype(np.int8))
        acc["atom_fields"].append(f["atom_fields"].astype(np.int8))
        acc["pos"].append(f["pos"].astype(np.float32))
        acc["bond_pairs"].append(f["bond_pairs"].astype(np.int16))
        acc["bond_fields"].append(f["bond_fields"].astype(np.int8))
        acc["bond_class"].append(f["bond_class"].astype(np.int8))
        acc["spd"].append(f["spd"].astype(np.int8).ravel())
        acc["spd_line"].append(f["spd_line"].astype(np.int8).ravel())
        acc["line_shared"].append(f["line_shared"].astype(np.int16).ravel())
        targets.append(r["targets"])
        index.append(r["index"])
        offs["atom"].append(offs["atom"][-1] + n)
        offs["bond"].append(offs["bond"][-1] + m)
        offs["spd"].append(offs["spd"][-1] + n * n)
        mm = m * m
        offs["spd_line"].append(offs["spd_line"][-1] + mm)
        offs["line"].append(offs["line"][-1] + mm)

    def cat(key, shape):
        return (np.concatenate(acc[key]) if acc[key]
                else np.zeros(shape, np.int8))

    arrays = {
        "z": cat("z", (0,)),
        "atom_class": cat("atom_class", (0,)),
        "atom_fields": cat("atom_fields", (0, 0)),
        "pos": (np.concatenate(acc["pos"]) if acc["pos"]
                else np.zeros((0, 3), np.float32)),
        "atom_offsets": np.asarray(offs["atom"], dtype=np.int64),
        "bond_pairs": (np.concatenate(acc["bond_pairs"]) if acc["bond_pairs"]
                       else np.zeros((0, 2), np.int16)),
        "bond_fields": cat("bond_fields", (0, 0)),
        "bond_class": cat("bond_class", (0,)),
        "bond_offsets": np.asarray(offs["bond"], dtype=np.int64),
        "spd": cat("spd", (0,)),
        "spd_offsets": np.asarray(offs["spd"], dtype=np.int64),
        "spd_line": cat("spd_line", (0,)),
        "spd_line_offsets": np.asarray(offs["spd_line"], dtype=np.int64),
        "line_shared": (np.concatenate(acc["line_shared"])
                        if acc["line_shared"] else np.zeros(0, np.int16)),
        "line_shared_offsets": np.asarray(offs["line"], dtype=np.int64),
        "targets": (np.stack(targets) if targets
                    else np.zeros((0, N_TARGETS), np.float32)),
        "index": np.asarray(index, dtype=np.int64),
    }
    for name, arr in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
    stats = {"n_molecules": len(index),
             "n_atoms": int(arrays["atom_offsets"][-1]),
             "n_bonds": int(arrays["bond_offsets"][-1]),
             "max_atoms": int(np.diff(arrays["atom_offsets"]).max())
             if index else 0,
             "max_bonds": int(np.diff(arrays["bond_offsets"]).max())
             if index else 0}
    with open(os.path.join(out_dir, "cache_stats.json"), "w",
              encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def write_plans(rows, out_dir):
    """corrector.PLAN_ARRAYS + V2_ARRAYS 布局（torsions-only：stretch/angle
    合成空数组，collate_plans 强制要键）。"""
    os.makedirs(out_dir, exist_ok=True)
    n_atoms = np.asarray([r["feats"]["z"].shape[0] for r in rows],
                         dtype=np.int32)
    q_atoms, q_sub = [], []
    q_off, q_so = [0], [0]
    v2 = {k: [] for k in ("quad_type", "quad_basin", "quad_delta",
                          "quad_ring", "quad_depth")}
    for r in rows:
        quads, subs, types, basins, deltas, rings_, depths = r["plan"]
        q = quads.shape[0]
        q_atoms.append(quads.astype(np.int32))
        q_sub.append(subs.ravel())
        q_off.append(q_off[-1] + q)
        q_so.append(q_so[-1] + subs.size)
        v2["quad_type"].append(np.asarray(types, dtype=np.int8))
        v2["quad_basin"].append(np.asarray(basins, dtype=np.int8))
        v2["quad_delta"].append(np.asarray(deltas, dtype=np.float32))
        v2["quad_ring"].append(np.asarray(rings_, dtype=np.int8))
        v2["quad_depth"].append(np.asarray(depths, dtype=np.int16))

    def catc(lst, shape, dt):
        return np.concatenate(lst) if lst else np.zeros(shape, dt)

    n_rows = len(rows)
    arrays = {
        "n_atoms": n_atoms,
        "quad_atoms": catc(q_atoms, (0, 4), np.int32),
        "quad_offsets": np.asarray(q_off, dtype=np.int64),
        "quad_suboffsets": np.asarray(q_so, dtype=np.int64),
        "quad_sub": catc(q_sub, (0,), bool),
        "stretch_atoms": np.zeros((0, 2), np.int32),
        "stretch_offsets": np.zeros(n_rows + 1, dtype=np.int64),
        "stretch_suboffsets": np.zeros(n_rows + 1, dtype=np.int64),
        "stretch_sub": np.zeros(0, bool),
        "angle_atoms": np.zeros((0, 3), np.int32),
        "angle_offsets": np.zeros(n_rows + 1, dtype=np.int64),
        "angle_suboffsets": np.zeros(n_rows + 1, dtype=np.int64),
        "angle_sub": np.zeros(0, bool),
        "quad_type": catc(v2["quad_type"], (0,), np.int8),
        "quad_basin": catc(v2["quad_basin"], (0,), np.int8),
        "quad_delta": catc(v2["quad_delta"], (0,), np.float32),
        "quad_ring": catc(v2["quad_ring"], (0,), np.int8),
        "quad_depth": catc(v2["quad_depth"], (0,), np.int16),
    }
    for name, arr in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)


def make_split(n, seed=42, n_val=10000, n_test=10831):
    """demol/qm9.py make_split 等价本地版。"""
    split = np.zeros(n, dtype=np.int8)
    if n_val + n_test >= n:
        return split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split[perm[:n_val]] = 1
    split[perm[n_val:n_val + n_test]] = 2
    return split


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="pairs jsonl(.gz)")
    ap.add_argument("--cache-out", required=True)
    ap.add_argument("--plans-out", required=True)
    ap.add_argument("--gap-unit", choices=("ha", "ev"), required=True,
                    help="QM9=ha，PCQ/M3D=ev")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stats-out", default=None)
    args = ap.parse_args()

    gap_scale = HA_TO_MEV if args.gap_unit == "ha" else 1000.0
    t0 = time.time()
    op = gzip.open if args.pairs.endswith(".gz") else open

    def iter_lines():
        """流式读行：主进程内存里只有在飞批次，不囤全量记录。"""
        with op(args.pairs, "rt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if args.limit is not None and i >= args.limit:
                    break
                yield line

    counters = {"mol_fail": 0, "n_planes": 0, "tau_mismatch": 0,
                "side_ambiguous": 0, "ring_missing": 0,
                "degenerate_axis": 0, "order_cycle": 0}
    rows = []
    jobs = ((line, gap_scale) for line in iter_lines())
    t0 = time.time()
    n_in = 0
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, (row, cnt) in enumerate(
                    pool.imap(convert_one, jobs, chunksize=64)):
                for k, v in cnt.items():
                    counters[k] = counters.get(k, 0) + v
                if row is not None:
                    rows.append(row)
                n_in = i + 1
                if (i + 1) % 20000 == 0:
                    print(f"[info] {i+1} 条 ({(i+1)/(time.time()-t0):.0f}/s)",
                          flush=True)
    else:
        for i, (row, cnt) in enumerate(map(convert_one, jobs)):
            for k, v in cnt.items():
                counters[k] = counters.get(k, 0) + v
            if row is not None:
                rows.append(row)
            n_in = i + 1
            if (i + 1) % 5000 == 0:
                print(f"[info] {i+1} 条 ({(i+1)/(time.time()-t0):.0f}/s)",
                      flush=True)
    print(f"[info] 转换完成 {len(rows)}/{n_in} "
          f"({time.time()-t0:.0f}s) counters={counters}", flush=True)

    write_cache(rows, args.cache_out)
    write_plans(rows, args.plans_out)
    split = make_split(len(rows))
    np.save(os.path.join(args.cache_out, "split.npy"), split)
    print(f"[info] cache -> {args.cache_out}  plans -> {args.plans_out}",
          flush=True)

    stats = {"input": os.path.abspath(args.pairs), "n_in": n_in,
             "n_out": len(rows), "gap_unit": args.gap_unit,
             "counters": counters,
             "tau_tol_deg": TAU_TOL_DEG,
             "elapsed_s": round(time.time() - t0, 1)}
    out = args.stats_out or (args.cache_out.rstrip("/\\") + "_convert_stats.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[info] stats -> {out}", flush=True)


if __name__ == "__main__":
    main()
