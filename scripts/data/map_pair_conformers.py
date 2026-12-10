# -*- coding: utf-8 -*-
"""构象坐标映射 + 几何差异测量（阶段 0b「选中构象与 DFT 几何图同构对齐
（含自同构消歧）」的落地工具，方法借鉴 demol_qm9/构象对比分析.md）。

对每个分子：
  1. 参考构象：DFT 几何（PCQ jsonl 的 position / M3D parquet 的 sdf block）
  2. 输入构象：SMILES -> ETKDGv3 生成 n 个构象 + MMFF 能量选优（best-of-n，
     即 §7.3 的 16 选 1 协议，n 可调小做快速分析）
  3. 坐标映射：重原子图同构（VF2，z 标签匹配）枚举**全部**等价映射，按
     §5.2 自同构消歧 —— 对每个候选映射算可旋转（非环单键）锚二面角的
     Σ wrap180(Δτ)²，取 argmin。没有这一步，苯环翻转/叔丁基等价交换会让
     同一物理态的 Δτ 符号随机翻转（架构文档点名的坑）。
  4. 几何不同：在映射后的共享重原子骨架上算
     Kabsch RMSD / 键长差 / 键角差(按中心杂化分组) / 扭转差(wrap180)

与既有脚本的分工：
  - build_pair_jsonl.py 用「同一 mol 对象副本嵌入」拿恒等映射，只适用于
    PCQ SDF 流式场景；本脚本从 SMILES 重建 mol，原子序必然不同，
    必须显式做图同构 + 自同构消歧 —— 这是 M3D（以及任何 SMILES+SDF
    数据源）对齐的唯一正确路径。
  - analyze_geom_diff.py / conf_compare.py / conf_decompose.py 消费的是
    已对齐的 cache；本脚本负责**生产**对齐后的坐标映射（pairs-out 里的
    heavy_r / d_order 就是映射本身），顺手输出与 docs §三/§四 同口径的
    几何差异统计做 sanity check。

用法：
  python scripts/data/map_pair_conformers.py \
      --source pcq --jsonl data/pcq/chunk_1_valid.jsonl.gz --limit 200 \
      --pairs-out data/pcq/pair_maps.jsonl.gz --stats-out data/pcq/pair_maps_stats.json
  python scripts/data/map_pair_conformers.py \
      --source m3d --parquet data/m3d/train0.parquet --limit 200 ...
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
import networkx as nx

RDLogger.DisableLog("rdApp.*")

MAX_ISO_DEFAULT = 1024   # 等价映射枚举上限（对称性爆炸保护，截断会打标）


# ---------------------------------------------------------------- 基础几何
def wrap180(deg):
    """角度差折到 [-180, 180)。"""
    return (deg + 180.0) % 360.0 - 180.0


def dihedral(p_a, p_b, p_c, p_d):
    """有号二面角（度），(a,b,c,d) 序。"""
    b1 = p_b - p_a
    b2 = p_c - p_b
    b3 = p_d - p_c
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1 /= (np.linalg.norm(n1) + 1e-12)
    n2 /= (np.linalg.norm(n2) + 1e-12)
    m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
    return float(np.degrees(np.arctan2(m1 @ n2, n1 @ n2)))


def kabsch_rmsd(p, q):
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    diff = p - q @ r.T
    return float(np.sqrt((diff ** 2).sum(-1).mean()))


# ---------------------------------------------------------------- 构象生成
def gen_rdkit_conformer(smiles, n_conf, seed):
    """ETKDGv3 × n_conf + MMFF 选优，返回 (mol, pos[n,3]) 或 (None, None)。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.35
    try:
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf,
                                                   params=params))
        if not conf_ids:
            return None, None
        energies = [e for _, e in AllChem.MMFFOptimizeMoleculeConfs(
            mol, maxIters=500)]
        best = int(np.argmin(energies))
        conf = mol.GetConformer(conf_ids[best])
        return mol, np.asarray(conf.GetPositions(), dtype=np.float64)
    except Exception:
        return None, None


# ---------------------------------------------------------------- 坐标映射
def heavy_frame(mol):
    """重原子子图。返回 (heavy 原始索引, z, 邻接表, 键表, 环标记, 杂化)。"""
    n = mol.GetNumAtoms()
    heavy = [a for a in range(n)
             if mol.GetAtomWithIdx(a).GetAtomicNum() > 1]
    hpos = {a: k for k, a in enumerate(heavy)}
    z = np.array([mol.GetAtomWithIdx(a).GetAtomicNum() for a in heavy],
                 dtype=np.int64)
    adj = [[] for _ in heavy]
    bonds, ring = [], []
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a not in hpos or c not in hpos:
            continue
        ia, ic = hpos[a], hpos[c]
        adj[ia].append(ic)
        adj[ic].append(ia)
        bonds.append((ia, ic))
        ring.append(bool(b.IsInRing()))
    hyb = []
    for a in heavy:
        h = mol.GetAtomWithIdx(a).GetHybridization()
        hyb.append("sp2" if h == Chem.HybridizationType.SP2
                   else "sp3" if h == Chem.HybridizationType.SP3
                   else "other")
    return heavy, z, adj, bonds, ring, hyb


def enumerate_iso_maps(z_r, bonds_r, z_d, bonds_d, max_iso):
    """VF2 枚举重原子图同构（z 匹配），最多 max_iso 个。

    返回 (candidates, truncated)：candidate[k] = r 第 k 个重原子对应的
    d 重原子序号（在 z_d / bonds_d 的索引空间里）。
    """
    g_r, g_d = nx.Graph(), nx.Graph()
    g_r.add_nodes_from((k, {"z": int(zz)}) for k, zz in enumerate(z_r))
    g_d.add_nodes_from((k, {"z": int(zz)}) for k, zz in enumerate(z_d))
    g_r.add_edges_from(bonds_r)
    g_d.add_edges_from(bonds_d)
    gm = nx.algorithms.isomorphism.GraphMatcher(
        g_r, g_d, node_match=lambda a, b: a["z"] == b["z"])
    cands, truncated = [], False
    for iso in gm.isomorphisms_iter():
        cands.append([iso[k] for k in range(len(z_r))])
        if len(cands) >= max_iso:
            truncated = True
            break
    return cands, truncated


def disambiguate_map(pos_r, pos_d_h, adj, bonds, ring, cands):
    """自同构消歧（§5.2）：全部等价映射取 argmin Σ wrap180(Δτ)²。

    锚 = 可旋转（非环单键）两端各自序号最低的重邻居（拓扑确定，不随
    候选映射漂移）；候选映射把 d 坐标搬到 r 骨架上取 τ_d。
    返回 (perm_d, score, n_torsions)。
    """
    best, best_score, best_nt = None, None, 0
    for perm in cands:
        d_al = pos_d_h[np.asarray(perm)]
        score, nt = 0.0, 0
        for (i, j), rg in zip(bonds, ring):
            if rg:
                continue
            ni = [a for a in adj[i] if a != j]
            nj = [a for a in adj[j] if a != i]
            if not ni or not nj:
                continue
            a, b = min(ni), min(nj)
            tr = dihedral(pos_r[a], pos_r[i], pos_r[j], pos_r[b])
            td = dihedral(d_al[a], d_al[i], d_al[j], d_al[b])
            score += wrap180(tr - td) ** 2
            nt += 1
        if best_score is None or score < best_score:
            best, best_score, best_nt = perm, score, nt
    return best, best_score, best_nt


# ---------------------------------------------------------------- 几何差异
def geom_diff(pos_r, pos_d, adj, bonds, ring, hybrid):
    """映射后共享骨架上的几何差异。"""
    n = len(pos_r)
    if n < 3:
        return None
    bl = [abs(np.linalg.norm(pos_r[i] - pos_r[j])
              - np.linalg.norm(pos_d[i] - pos_d[j]))
          for i, j in bonds]

    ang = {"sp2": [], "sp3": [], "other": []}
    for j in range(n):
        nb = adj[j]
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                i, k = nb[x], nb[y]
                u1, v1 = pos_r[i] - pos_r[j], pos_r[k] - pos_r[j]
                u2, v2 = pos_d[i] - pos_d[j], pos_d[k] - pos_d[j]
                c1 = np.clip(u1 @ v1
                             / (np.linalg.norm(u1) * np.linalg.norm(v1)
                                + 1e-12), -1, 1)
                c2 = np.clip(u2 @ v2
                             / (np.linalg.norm(u2) * np.linalg.norm(v2)
                                + 1e-12), -1, 1)
                d = abs(np.degrees(np.arccos(c1))
                        - np.degrees(np.arccos(c2)))
                ang[hybrid[j] if hybrid[j] in ang else "other"].append(d)

    dihs = []
    for (i, j), rg in zip(bonds, ring):
        if rg:
            continue
        for a in adj[i]:
            if a == j:
                continue
            for b in adj[j]:
                if b == i or b == a:
                    continue
                tr = dihedral(pos_r[a], pos_r[i], pos_r[j], pos_r[b])
                td = dihedral(pos_d[a], pos_d[i], pos_d[j], pos_d[b])
                dihs.append(abs(wrap180(tr - td)))
    return {
        "rmsd": kabsch_rmsd(pos_r, pos_d),
        "bond_mae": float(np.mean(bl)) if bl else 0.0,
        "angle_mae_sp2": float(np.mean(ang["sp2"])) if ang["sp2"] else 0.0,
        "angle_mae_sp3": float(np.mean(ang["sp3"])) if ang["sp3"] else 0.0,
        "angle_mae_other": float(np.mean(ang["other"])) if ang["other"]
                           else 0.0,
        "torsion_mae": float(np.mean(dihs)) if dihs else 0.0,
        "n_torsions": len(dihs),
    }


# ---------------------------------------------------------------- 单分子流程
def process_one(payload):
    """构象生成 + 坐标映射 + 几何差异。返回 (rec, err)。"""
    key, smiles, z_d, pos_d, gap, n_conf, seed, max_iso, bonds_d = payload
    z_d = np.asarray(z_d, dtype=np.int64)
    pos_d = np.asarray(pos_d, dtype=np.float64)

    mol_r, pos_r_all = gen_rdkit_conformer(smiles, n_conf, seed)
    if mol_r is None:
        return None, f"{key}: rdkit embed failed"
    heavy_r, z_r, adj_r, bonds_r, ring_r, hyb = heavy_frame(mol_r)
    pos_r = pos_r_all[heavy_r]

    # DFT 侧：z>1 的重原子坐标 + **DFT 索引空间**的键表。
    # PCQ jsonl 无键表，用共价半径距离感知近似（approx_bonds，DFT 平衡
    # 几何下可靠；匹配不到就丢分子并计数）；M3D 走 sdf 键表（精确）。
    heavy_d = [k for k, zz in enumerate(z_d) if zz > 1]
    z_dh = z_d[heavy_d]
    if len(heavy_d) != len(heavy_r):
        return None, f"{key}: heavy-atom count mismatch " \
                     f"({len(heavy_r)} vs {len(heavy_d)})"
    if sorted(z_dh.tolist()) != sorted(z_r.tolist()):
        return None, f"{key}: heavy-atom composition mismatch"
    pos_d_h = pos_d[heavy_d]
    if bonds_d is None:
        bonds_d = approx_bonds(pos_d_h, z_dh)

    cands, truncated = enumerate_iso_maps(
        z_r, bonds_r, z_dh, bonds_d, max_iso)
    if not cands:
        return None, f"{key}: no isomorphism"
    # 近似键表感知失败的信号：同构图存在但 RDKit 环标记与近似键表的环
    # 数对不上时不在这里挡（几何统计统一走 RDKit 拓扑，两处共享骨架）。

    perm, score, nt = disambiguate_map(pos_r, pos_d_h, adj_r, bonds_r,
                                       ring_r, cands)
    d_order = [heavy_d[p] for p in perm]          # r 骨架序 -> DFT 原始索引
    gd = geom_diff(pos_r, pos_d_h[perm], adj_r, bonds_r, ring_r, hyb)
    if gd is None:
        return None, f"{key}: skeleton too small"

    rec = {
        "key": key, "smiles": smiles, "gap": gap,
        "n_iso_candidates": len(cands), "iso_truncated": truncated,
        "map_score_deg2": round(score, 3), "n_anchor_torsions": nt,
        "heavy_r": [int(a) for a in heavy_r],
        "d_order": [int(x) for x in d_order],
        "z": [int(x) for x in z_r],
        "bonds": [[int(i), int(j)] for i, j in bonds_r],
        "bond_ring": [bool(r) for r in ring_r],
        "pos_r": np.round(pos_r, 6).tolist(),
        "pos_d": np.round(pos_d_h[perm], 6).tolist(),
        **{k: round(v, 6) if isinstance(v, float) else v
           for k, v in gd.items()},
    }
    return rec, None


_COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07,
        16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}


def approx_bonds(pos_h, z_h, slack=1.25):
    """坐标键表感知（无 sdf 时的 DFT 骨架近似）：共价半径和 × slack 内连键。

    返回 DFT 重原子索引空间的键表。仅用于 VF2 同构匹配（匹配不上即丢）；
    几何统计统一用 RDKit 侧拓扑，两处保证是同一套骨架。
    """
    n = len(pos_h)
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pos_h[i] - pos_h[j])
            if d < (_COV.get(int(z_h[i]), 0.77)
                    + _COV.get(int(z_h[j]), 0.77)) * slack:
                bonds.append((i, j))
    return bonds


# ---------------------------------------------------------------- 数据源
def iter_pcq(jsonl_path, limit):
    """PCQ jsonl：position=DFT 坐标，node_class=Z 列表。"""
    n = 0
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as fh:
        while True:
            try:
                line = fh.readline()
            except (EOFError, OSError):      # 截断的 gzip 分块，容忍
                break
            if not line:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            obj = rec.get("labels", {}).get("object", {})
            smi = obj.get("SMILES")
            if not smi or "position" not in rec:
                continue
            yield (n, smi, rec["node_class"], rec["position"],
                   obj.get("gap"))
            n += 1
            if limit and n >= limit:
                return


def iter_m3d(parquet_path, limit):
    """M3D parquet：SMILES + sdf block（DFT 几何），gap = lumo - homo。"""
    import pyarrow.parquet as pq
    n = 0
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=256,
                                 columns=["SMILES", "sdf", "homo", "lumo"]):
        cols = {c: batch.column(c).to_pylist()
                for c in ("SMILES", "sdf", "homo", "lumo")}
        for smi, sdf, ho, lu in zip(cols["SMILES"], cols["sdf"],
                                    cols["homo"], cols["lumo"]):
            if not smi or not sdf:
                continue
            yield (n, smi, sdf, (lu - ho) if (ho is not None
                                              and lu is not None) else None)
            n += 1
            if limit and n >= limit:
                return


def m3d_to_payload(item, n_conf, seed, max_iso):
    key, smi, sdf, gap = item
    # M3D parquet 的 sdf 字段丢了空分子名行（首行直接是 RDKit 程序头），
    # 严格 V2000 解析会把 counts 行错位 -> 补回空行
    if not sdf.startswith("\n"):
        sdf = "\n" + sdf
    mol_d = Chem.MolFromMolBlock(sdf, removeHs=False)
    if mol_d is None:
        return None
    z = [a.GetAtomicNum() for a in mol_d.GetAtoms()]
    conf = mol_d.GetConformer()
    pos = [list(conf.GetAtomPosition(i)) for i in range(mol_d.GetNumAtoms())]
    # DFT 侧键表（sdf 精确）：索引转到 DFT 重原子空间，与 process_one 里
    # 的 z_dh / pos_d_h 对齐
    heavy_d = [a for a in range(mol_d.GetNumAtoms())
               if mol_d.GetAtomWithIdx(a).GetAtomicNum() > 1]
    hpos = {a: k for k, a in enumerate(heavy_d)}
    bonds_dh = [(hpos[b.GetBeginAtomIdx()], hpos[b.GetEndAtomIdx()])
                for b in mol_d.GetBonds()
                if b.GetBeginAtomIdx() in hpos and b.GetEndAtomIdx() in hpos]
    return (key, smi, z, pos, gap, n_conf, seed + int(key), max_iso,
            bonds_dh)


# ---------------------------------------------------------------- 汇总
def summarize(records):
    def stat(vals, nd=4):
        v = np.asarray(vals, dtype=np.float64)
        if not len(v):
            return None
        return {"mean": round(float(v.mean()), nd),
                "median": round(float(np.percentile(v, 50)), nd),
                "p90": round(float(np.percentile(v, 90)), nd)}

    return {
        "n_mapped": len(records),
        "rmsd_A": stat([r["rmsd"] for r in records]),
        "bond_len_mae_A": stat([r["bond_mae"] for r in records]),
        "angle_mae_sp2_deg": stat([r["angle_mae_sp2"] for r in records]),
        "angle_mae_sp3_deg": stat([r["angle_mae_sp3"] for r in records]),
        "angle_mae_other_deg": stat([r["angle_mae_other"] for r in records]),
        "torsion_mae_deg": stat([r["torsion_mae"] for r in records]),
        "n_multi_iso": sum(1 for r in records if r["n_iso_candidates"] > 1),
        "n_iso_truncated": sum(1 for r in records if r["iso_truncated"]),
    }


def main():
    ap = argparse.ArgumentParser(
        description="构象坐标映射（同构对齐+自同构消歧）+ 几何差异测量")
    ap.add_argument("--source", choices=["pcq", "m3d"], required=True)
    ap.add_argument("--jsonl", help="PCQ jsonl.gz 路径")
    ap.add_argument("--parquet", help="M3D parquet 路径")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--n-conf", type=int, default=16,
                    help="ETKDG 构象数（best-of-n 选优，§7.3 协议=16）")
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
        rec, err = res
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
            for payload in pool.imap_unordered(
                    process_one, payload_iter(),
                    chunksize=4):
                consume(payload)
            print(f"[prog] mapped={len(records)} fail={len(fails)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    else:
        for i, it in enumerate(src):
            payload = to_payload(it)
            if payload is None:
                fails.append("sdf parse")
                continue
            consume(process_one(payload))
            if (i + 1) % 50 == 0:
                print(f"[prog] {i + 1} mapped={len(records)} fail={len(fails)}"
                      f" ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.pairs_out)),
                exist_ok=True)
    with gzip.open(args.pairs_out, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    stats = summarize(records)
    stats.update({"source": args.source, "n_conf": args.n_conf,
                  "n_fail": len(fails), "fail_examples": fails[:20]})
    with open(args.stats_out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[done] pairs -> {args.pairs_out}")
    print(f"[done] stats -> {args.stats_out}")


if __name__ == "__main__":
    main()
