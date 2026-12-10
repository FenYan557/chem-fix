#!/usr/bin/env python
"""K=32 RDKit 多构象 + 面指标（τ 剖面）选最近 DFT —— best-of-K 探针的面指标版。

用户拍板（12-09）："采样 32 个 RDKit 的，用我们的面指标去计算，离 DFT 最近的，
选一个，看看我们的 RDKit 是不是还可以离 DFT 近一点"。

与 §45 probe_bestofk.py 的差别：选择器从"RMSD oracle / MMFF 能量"换成
**面指标 = 手术键集 quad-τ 剖面的有向环绕距离**（§34 手术规则：非环单键、
重-重、双侧有重原子锚；§63 普适面间角框架下 sp3 局部面也算面间角）。
选择分三层：
  oracle 层（碰 DFT，测采样天花板）：plane=面指标选、plane_sp3=仅 sp3-sp3
    子剖面选、oracle=RMSD 真值选（采样下限，不可部署）；
  可部署层（不碰 DFT，参照）：mmff=能量最低、random=固定伪随机、conf0=首发；
  incumbent=当前 holdout cache 构象（现役输入，直接和 DFT 比）。

判读重点：
  1) plane 选的 RMSD/τ-MAE 能否打败 incumbent 和 mmff（面指标是不是对的尺子）；
  2) plane 选离 oracle 下限还差多少（K=32 采样天花板）；
  3) 选中构象喂 DFT 裁判后的 gap MAE（功能层，由 chain 脚本续跑）；
  4) 收益是否集中在 §64 的高税结构族（sp3-sp3≥2 / 饱和环≥1）。

产物：
  data/pcq/holdout_k32/{plane,plane_sp3,mmff,random,oracle,conf0}.jsonl.gz
      选中构象（mol 原子序、自洽 node_class，直接喂 preprocess_pcq.py）
  results/conformer_plane_select/per_mol.npz   逐分子 per-conf 指标矩阵
  results/conformer_plane_select/report.md     几何层报告（功能层由 chain 补）

跑法（服务器 demol venv，CPU 多核即可）：
  ~/yangsensen/venvs/demol/bin/python scripts/eval/conformer_plane_select.py \
      --n 10000 --k 32 --workers 64
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

JSONL_RDKIT = "data/pcq/holdout_rdkit_common.jsonl.gz"
JSONL_DFT = "data/pcq/holdout_dft_common.jsonl.gz"
CACHE_RDKIT = "data/pcq_cache_holdout_rdkit"
SEED = 2026

_BT = {1: "S", 2: "D", 3: "T", 4: "A"}


# ---------------- 几何基础（与 analyze_geom_diff/probe_bestofk 同口径） ----------

def kabsch_rmsd(mobile: np.ndarray, ref: np.ndarray) -> float:
    cm, cr = mobile.mean(0), ref.mean(0)
    h = (mobile - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    aligned = (mobile - cm) @ rot + cr
    return float(np.sqrt(((aligned - ref) ** 2).sum(-1).mean()))


def dihedral_deg(a, b, c, d):
    b1 = c - b
    b1 = b1 / (np.linalg.norm(b1) + 1e-12)
    v = (a - b) - ((a - b) @ b1) * b1
    w = (d - c) - ((d - c) @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


# ---------------- 手术键集 quad 构造（§34 规则，cache 原子序） ------------------

def build_quads(z_list, bond_pairs, bond_class, ring_bonds):
    """返回 quads (Q,4) int64、quad 中心键类别 (Q,)（0=sp3sp3 1=sp2sp3 2=sp2sp2 9=other）。

    规则：非环单键 + 两端重原子 + 双侧各有另一重原子锚；quad=(a,i,j,d) 取全部锚对。
    端点杂化由键级推断（几何后端口径）：无 π 键=sp3，有双/芳香=sp2，有三键=other。
    """
    n = len(z_list)
    adj = {i: [] for i in range(n)}
    pi = np.zeros(n, dtype=np.int64)
    for (i, j), bc in zip(bond_pairs, bond_class):
        i, j, bc = int(i), int(j), int(bc)
        adj[i].append(j)
        adj[j].append(i)
        if bc in (2, 4):
            pi[i] += 1
            pi[j] += 1
        elif bc == 3:
            pi[i] += 9
            pi[j] += 9

    def hyb(a):
        return 3 if pi[a] == 0 else (2 if pi[a] <= 3 else 1)  # 9 => other

    heavy_nb = {a: [b for b in adj[a] if z_list[b] > 1] for a in range(n)}
    quads, qcls = [], []
    for (i, j), bc in zip(bond_pairs, bond_class):
        i, j, bc = int(i), int(j), int(bc)
        if bc != 1 or (i, j) in ring_bonds:      # 只要非环单键
            continue
        if z_list[i] <= 1 or z_list[j] <= 1:
            continue
        na = [a for a in heavy_nb[i] if a != j]
        nd = [d for d in heavy_nb[j] if d != i]
        if not na or not nd:                      # 双侧要有重原子锚
            continue
        hi, hj = hyb(i), hyb(j)
        c = 0 if (hi, hj) == (3, 3) else \
            2 if (hi, hj) == (2, 2) else \
            1 if sorted((hi, hj)) == [2, 3] else 9
        for a in sorted(na):
            for d in sorted(nd):
                if a == d:
                    continue
                quads.append((a, i, j, d))
                qcls.append(c)
    return np.asarray(quads, dtype=np.int64).reshape(-1, 4), \
        np.asarray(qcls, dtype=np.int64)


def tau_profile(pos, quads):
    """pos (N,3) cache 序 -> 每个 quad 的有向二面角 (Q,) deg。"""
    if quads.shape[0] == 0:
        return np.zeros(0)
    p0, p1, p2, p3 = (pos[quads[:, k]] for k in range(4))
    b1 = p2 - p1
    b1 = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-12)
    v = p0 - p1 - ((p0 - p1) * b1).sum(-1, keepdims=True) * b1
    w = p3 - p2 - ((p3 - p2) * b1).sum(-1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(-1),
                                 (v * w).sum(-1)))


# ---------------- 多进程 worker ------------------

def _vf2_match(z_list, bond_pairs, bond_class, mol):
    """cache 序 -> mol 序映射（probe_bestofk 同法：cache 重建 mol 后 VF2）。

    键级不一致（cache 几何感知 vs SMILES 的共振/质子化分歧）会让严格 VF2
    失败；退回全单键的纯连通性匹配兜底（同一分子拓扑相同，键级不影响映射）。
    """
    from rdkit import Chem
    _bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
           3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}

    def build(bond_types):
        rw = Chem.RWMol()
        for z in z_list:
            rw.AddAtom(Chem.Atom(int(z)))
        for k, (i, j) in enumerate(bond_pairs):
            rw.AddBond(int(i), int(j),
                       _bt[int(bond_types[k])] if bond_types is not None
                       else Chem.BondType.SINGLE)
        m = rw.GetMol()
        m.UpdatePropertyCache(False)
        Chem.FastFindRings(m)
        return m

    cm = build(bond_class)
    match = cm.GetSubstructMatch(mol, useChirality=False)
    if (not match or len(match) != len(z_list)) and bond_class is not None:
        cm = build(None)                       # 纯连通性兜底
        mol2 = Chem.Mol(mol)
        for b in mol2.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        match = cm.GetSubstructMatch(mol2, useChirality=False)
    if not match or len(match) != len(z_list):
        return None
    return np.asarray(match, dtype=np.int64)   # cache idx j -> mol idx match[j]


def one(task):
    row, smi, gap, z_ref, bond_pairs, bond_class, pos_ref, pos_dft, k = task
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ("smi-fail", row)
    mol = Chem.AddHs(mol)
    z_mol = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if sorted(z_mol) != sorted(int(z) for z in z_ref):
        return ("z-mismatch", row)
    match = _vf2_match(z_ref, bond_pairs, bond_class, mol)
    if match is None:
        return ("map-fail", row)

    # 环键集合（cache mol 上判）
    from rdkit import Chem as _C
    rw = _C.RWMol()
    for z in z_ref:
        rw.AddAtom(_C.Atom(int(z)))
    _bt = {1: _C.BondType.SINGLE, 2: _C.BondType.DOUBLE,
           3: _C.BondType.TRIPLE, 4: _C.BondType.AROMATIC}
    for (i, j), bc in zip(bond_pairs, bond_class):
        rw.AddBond(int(i), int(j), _bt[int(bc)])
    cm = rw.GetMol()
    cm.UpdatePropertyCache(False)
    _C.FastFindRings(cm)
    ring_bonds = set()
    for b in cm.GetBonds():
        if b.IsInRing():
            ring_bonds.add((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
            ring_bonds.add((b.GetEndAtomIdx(), b.GetBeginAtomIdx()))

    quads, qcls = build_quads(z_ref, bond_pairs, bond_class, ring_bonds)
    tau_dft = tau_profile(pos_dft, quads)

    # incumbent（现役 cache 构象）参考
    inc = {"rmsd": kabsch_rmsd(pos_ref, pos_dft),
           "rmsd_heavy": kabsch_rmsd(pos_ref[np.asarray(z_ref) > 1],
                                     pos_dft[np.asarray(z_ref) > 1])}
    if quads.shape[0]:
        tau_ref = tau_profile(pos_ref, quads)
        d = np.abs(wrap180(tau_ref - tau_dft))
        inc["tau"] = float(d.mean())
        inc["tau_sp3"] = float(d[qcls == 0].mean()) if (qcls == 0).any() else np.nan
        inc["tau_plane"] = float(d[qcls == 2].mean()) if (qcls == 2).any() else np.nan
    else:
        inc["tau"] = inc["tau_sp3"] = inc["tau_plane"] = np.nan

    # 采 K 个 ETKDGv3 + MMFF94s
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED + int(row)
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=k, params=params))
    if not ids:
        return ("embed-fail", row)
    rmsd = np.full(k, np.nan)
    tau_f = np.full(k, np.nan)
    tau_s = np.full(k, np.nan)
    tau_p = np.full(k, np.nan)
    energy = np.full(k, np.nan)
    xyz_mol_cache_order = {}
    try:
        mp_ = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    except Exception:
        mp_ = None
    for slot, cid in enumerate(ids):
        if mp_ is not None:
            try:
                ff = AllChem.MMFFGetMoleculeForceField(mol, mp_, confId=int(cid))
                ff.Minimize(maxIts=200)
                energy[slot] = float(ff.CalcEnergy())
            except Exception:
                pass
        conf = mol.GetConformer(int(cid))
        xyz_mol = conf.GetPositions()
        xyz = xyz_mol[match]                 # 换到 cache 序再比 DFT
        xyz_mol_cache_order[slot] = xyz_mol  # mol 序留作 jsonl 输出
        rmsd[slot] = kabsch_rmsd(xyz, pos_dft)
        if quads.shape[0]:
            tc = tau_profile(xyz, quads)
            d = np.abs(wrap180(tc - tau_dft))
            tau_f[slot] = d.mean()
            tau_s[slot] = d[qcls == 0].mean() if (qcls == 0).any() else np.nan
            tau_p[slot] = d[qcls == 2].mean() if (qcls == 2).any() else np.nan
    n_conf = len(ids)

    def pick(metric):
        m = metric[:n_conf]
        return int(np.nanargmin(m)) if np.isfinite(m).any() else 0

    picks = {
        "plane": pick(tau_f),
        "plane_sp3": pick(tau_s) if np.isfinite(tau_s[:n_conf]).any()
        else pick(tau_f),
        "mmff": pick(energy),
        "random": int((row * 2654435761 + 13) % n_conf),
        "oracle": pick(rmsd),
        "conf0": 0,
    }
    out_pos = {}
    for name, slot in picks.items():
        out_pos[name] = xyz_mol_cache_order[slot].tolist()
    return (row, picks, rmsd, tau_f, tau_s, tau_p, energy, n_conf, inc,
            quads.shape[0], int((qcls == 0).sum()), out_pos, z_mol)


# ---------------- main ------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out-dir", default="results/conformer_plane_select")
    ap.add_argument("--jsonl-dir", default="data/pcq/holdout_k32")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.jsonl_dir, exist_ok=True)

    from demol.qm9 import QM9Dataset
    ds = QM9Dataset(CACHE_RDKIT, (0, 1, 2))
    n_all = len(ds)
    step = max(1, n_all // args.n)
    pick = sorted(range(0, n_all, step))[: args.n]
    pickset = set(pick)
    print(f"[data] holdout rows={n_all} pick={len(pick)} step={step}", flush=True)

    # 两遍流式：rdkit jsonl（SMILES/pos_ref）与 dft jsonl（pos_dft），行对齐
    meta_r, meta_d = {}, {}
    with gzip.open(JSONL_RDKIT, "rt") as fh:
        for i, line in enumerate(fh):
            if i not in pickset:
                continue
            d = json.loads(line)
            meta_r[i] = (d["labels"]["object"]["SMILES"],
                         float(d["labels"]["object"]["gap"]),
                         d["node_class"],
                         np.asarray(d["position"], dtype=np.float64))
    with gzip.open(JSONL_DFT, "rt") as fh:
        for i, line in enumerate(fh):
            if i not in pickset:
                continue
            d = json.loads(line)
            meta_d[i] = np.asarray(d["position"], dtype=np.float64)
    print(f"[data] parsed rdkit={len(meta_r)} dft={len(meta_d)}", flush=True)

    tasks = []
    for row in pick:
        if row not in meta_r or row not in meta_d:
            continue
        smi, gap, z_ref, pos_ref = meta_r[row]
        b0, b1 = (int(ds.arrays["bond_offsets"][row]),
                  int(ds.arrays["bond_offsets"][row + 1]))
        tasks.append((row, smi, gap, z_ref,
                      np.asarray(ds.arrays["bond_pairs"][b0:b1]),
                      np.asarray(ds.arrays["bond_class"][b0:b1]),
                      pos_ref, meta_d[row], args.k))
    print(f"[data] tasks={len(tasks)}", flush=True)

    t0 = time.time()
    results, n_bad = [], {}
    with mp.Pool(min(args.workers, os.cpu_count() or 8)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=16)):
            if isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], str):
                n_bad[r[0]] = n_bad.get(r[0], 0) + 1
                continue
            if r is None:
                n_bad["none"] = n_bad.get("none", 0) + 1
                continue
            results.append(r)
            if (i + 1) % 500 == 0:
                dt = time.time() - t0
                print(f"[scan] {i + 1}/{len(tasks)} "
                      f"{dt / (i + 1) * 1000:.0f} ms/mol "
                      f"eta {dt / (i + 1) * (len(tasks) - i - 1) / 60:.1f} min",
                      flush=True)
    print(f"[done] ok={len(results)} bad={n_bad} "
          f"({time.time() - t0:.0f}s)", flush=True)

    results.sort(key=lambda r: r[0])
    rows = np.array([r[0] for r in results])
    K = args.k
    rmsd_all = np.stack([np.pad(r[2], (0, K), constant_values=np.nan)[:K]
                         for r in results])
    tau_f = np.stack([np.pad(r[3], (0, K), constant_values=np.nan)[:K]
                      for r in results])
    tau_s = np.stack([np.pad(r[4], (0, K), constant_values=np.nan)[:K]
                      for r in results])
    tau_p = np.stack([np.pad(r[5], (0, K), constant_values=np.nan)[:K]
                      for r in results])
    energy = np.stack([np.pad(r[6], (0, K), constant_values=np.nan)[:K]
                       for r in results])
    n_conf = np.array([r[7] for r in results])
    inc_rmsd = np.array([r[8]["rmsd"] for r in results])
    inc_rmsd_h = np.array([r[8]["rmsd_heavy"] for r in results])
    inc_tau = np.array([r[8]["tau"] for r in results])
    inc_tau_s = np.array([r[8]["tau_sp3"] for r in results])
    inc_tau_p = np.array([r[8]["tau_plane"] for r in results])
    n_quads = np.array([r[9] for r in results])
    n_quads_sp3 = np.array([r[10] for r in results])
    pick_rows = {name: np.array([r[1][name] for r in results])
                 for name in ("plane", "plane_sp3", "mmff", "random",
                              "oracle", "conf0")}

    np.savez_compressed(
        os.path.join(args.out_dir, "per_mol.npz"),
        rows=rows, rmsd_all=rmsd_all, tau_full=tau_f, tau_sp3=tau_s,
        tau_plane=tau_p, energy=energy, n_conf=n_conf,
        inc_rmsd=inc_rmsd, inc_rmsd_heavy=inc_rmsd_h, inc_tau=inc_tau,
        inc_tau_sp3=inc_tau_s, inc_tau_plane=inc_tau_p,
        n_quads=n_quads, n_quads_sp3=n_quads_sp3,
        **{f"pick_{k}": v for k, v in pick_rows.items()})

    # 选中构象写 jsonl（mol 原子序自洽，直接喂 preprocess_pcq.py）
    writers = {}
    for name in ("plane", "plane_sp3", "mmff", "random", "oracle", "conf0"):
        writers[name] = gzip.open(
            os.path.join(args.jsonl_dir, f"{name}.jsonl.gz"), "wt",
            encoding="utf-8")
    meta_by_row = {row: (meta_r[row][0], meta_r[row][1]) for row in rows}
    for r in results:
        row = r[0]
        smi, gap = meta_by_row[row]
        z_mol = r[12]
        for name, fh in writers.items():
            pos = r[11][name]
            rec = {"position": pos,
                   "node_class": z_mol,
                   "unitcell": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                [0.0, 0.0, 1.0]],
                   "labels": {"object": {"SMILES": smi, "gap": gap},
                              "node": None},
                   "subset_idx": int(row),
                   "selector": name,
                   "conformer": "rdkit-etkdgv3+mmff94s-k32"}
            fh.write(json.dumps(rec) + "\n")
    for fh in writers.values():
        fh.close()

    # ---------- 几何层报告 ----------
    def stat(v):
        v = v[np.isfinite(v)]
        return f"{v.mean():.3f}/{np.median(v):.3f}"

    lines = ["# K=32 面指标选构象（几何层）", "",
             f"- n={len(results)}，K={K}，ETKDGv3+MMFF94s，seed={SEED}",
             f"- incumbent = 现役 holdout cache 构象（fresh ETKDG，§10 口径）",
             f"- RMSD 全原子；τ = 手术键集 quad-τ 有向环绕 MAE（°）", ""]
    lines += ["## incumbent vs 采样池", "",
              f"- incumbent RMSD（全原子/重原子）: "
              f"**{inc_rmsd.mean():.3f} / {inc_rmsd_h.mean():.3f} Å**",
              f"- incumbent τ-MAE（全/sp3/面间）: "
              f"**{np.nanmean(inc_tau):.2f} / {np.nanmean(inc_tau_s):.2f} / "
              f"{np.nanmean(inc_tau_p):.2f}°**", ""]
    lines += ["## 各选择器读数（mean/median）", "",
              "| 选择器 | RMSD Å | τ 全 | τ sp3-sp3 | τ 面间 |",
              "| --- | --- | --- | --- | --- |"]
    for name in ("plane", "plane_sp3", "mmff", "random", "oracle", "conf0"):
        sel = pick_rows[name]
        rr = np.take_along_axis(rmsd_all, sel[:, None], 1)[:, 0]
        tf = np.take_along_axis(tau_f, sel[:, None], 1)[:, 0]
        ts = np.take_along_axis(tau_s, sel[:, None], 1)[:, 0]
        tp = np.take_along_axis(tau_p, sel[:, None], 1)[:, 0]
        lines.append(f"| {name} | {stat(rr)} | {stat(tf)} | {stat(ts)} | "
                     f"{stat(tp)} |")
    lines += ["", "## best-of-k 曲线（plane 面指标选 vs RMSD-oracle；"
              "仅统计有 quad 的分子）", "",
              "| k | plane RMSD | oracle RMSD | plane τ |",
              "| --- | --- | --- | --- |"]
    has_q = np.isfinite(tau_f).any(axis=1)
    for kk in (1, 2, 4, 8, 16, 32):
        kkw = min(kk, K)
        sel_p = np.nanargmin(tau_f[has_q][:, :kkw], axis=1)
        sel_o = np.nanargmin(rmsd_all[:, :kkw], axis=1)
        rp = np.take_along_axis(rmsd_all[has_q], sel_p[:, None], 1)[:, 0]
        ro = np.take_along_axis(rmsd_all, sel_o[:, None], 1)[:, 0]
        tp = np.take_along_axis(tau_f[has_q], sel_p[:, None], 1)[:, 0]
        lines.append(f"| {kk} | {rp.mean():.3f} | {ro.mean():.3f} | "
                     f"{np.nanmean(tp):.2f} |")
    lines.append(f"（有 quad 分子 {int(has_q.sum())}/{len(has_q)}）")
    # incumbent 被池子打败的比例
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pool_best_tau = np.nanmin(tau_f, axis=1)
        pool_best_rmsd = np.nanmin(rmsd_all, axis=1)
    beat_tau = pool_best_tau[has_q] < inc_tau[has_q]
    beat_rmsd = pool_best_rmsd < inc_rmsd
    plane_tau_pick = np.take_along_axis(
        tau_f, pick_rows["plane"][:, None], 1)[:, 0]
    beat_plane = plane_tau_pick[has_q] < inc_tau[has_q]
    lines += ["", f"- 池内最佳 τ 优于 incumbent 的分子比例: **{beat_tau.mean():.3f}**",
              f"- 池内最佳 RMSD 优于 incumbent 的比例: **{beat_rmsd.mean():.3f}**",
              f"- plane 选 τ 优于 incumbent 的比例: **{beat_plane.mean():.3f}**"]
    report = "\n".join(lines)
    with open(os.path.join(args.out_dir, "report.md"), "w",
              encoding="utf-8") as fh:
        fh.write(report)
    print(report, flush=True)
    print(f"[done] -> {args.out_dir} + {args.jsonl_dir}", flush=True)


if __name__ == "__main__":
    main()
