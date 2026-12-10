#!/usr/bin/env python
"""K=32 忠实"显式面全指标"选构象（①②④，补上上次漏的④环褶皱）。

用户（12-09）出示《显式面统计.md》：普适面间角框架五类面，背 gap 税的是
①sp2 共轭面间 + ②sp3 三角面间 + ③sp2-sp3 混合面间（非环，quad 局部面）
+ ④饱和环褶皱（环面模式/虚拟对角键）；⑤芳香环硬不修。
上一版 conformer_plane_select.py 只算了①②③（quad），**漏了④**——而④正是
§64 税最大的饱和环族。本版补④，构成"所有显式面指标"。

与上版同池（同 seed=2026+row，K=32 ETKDGv3+MMFF94s），故 mmff/random/conf0/
oracle/上版plane 的 cache 可直接复用，只需新增 plane_full / plane_ring 两 cache。

指标（复用项目定义 plane_audit.fit_plane / plane_census.find_rings /
conf_decompose.kabsch_align+corr）：
  ①②③ tau_nr = mean_quad |wrap180(τ_conf−τ_DFT)|            （度）
  ④   ring   = mean_satring (1−corr(dR,dD))/2×180            （度当量，模式翻转=180）
        dR/dD = 构象/DFT 环原子 Kabsch 对齐后投到 DFT 环面法向的离面位移
  full = mean(concat[quad |Δτ|, ring 度当量])                 （①②③④平均）

选择器：plane_full=argmin full；plane_ring=argmin ring（无环分子退回 full）。
假设：④是离散 basin 模式（椅/船翻转），不同于连续 τ——离散匹配可能换 gap
（与 MMFF 能量选同理），值得忠实测。

产物：data/pcq/holdout_k32/{plane_full,plane_ring}.jsonl.gz
      results/conformer_plane_select2/per_mol.npz + report.md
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

from conformer_plane_select import (          # noqa: E402
    build_quads, tau_profile, kabsch_rmsd, _vf2_match, wrap180,
    SEED, JSONL_RDKIT, JSONL_DFT, CACHE_RDKIT)
from plane_census import find_rings           # noqa: E402
from plane_audit import fit_plane, F_AROMATIC  # noqa: E402
from conf_decompose import kabsch_align, corr  # noqa: E402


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
    n = len(z_ref)
    adj = [[] for _ in range(n)]
    for i, j in bond_pairs:
        adj[int(i)].append(int(j))
        adj[int(j)].append(int(i))
    rings = find_rings(adj, n)
    ring_bonds = set()
    for cyc in rings:
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            ring_bonds.add((a, b))
            ring_bonds.add((b, a))
    quads, qcls = build_quads(z_ref, bond_pairs, bond_class, ring_bonds)
    tau_dft = tau_profile(pos_dft, quads)

    # ④ 饱和环（>=4 元、环内全单键）：预计算 DFT 环面法向/离面位移
    bc_map = {(min(int(i), int(j)), max(int(i), int(j))): int(bc)
              for (i, j), bc in zip(bond_pairs, bond_class)}
    sat_rings = []
    for cyc in rings:
        if len(cyc) < 4:
            continue
        edges = [(min(a, b), max(a, b)) for a, b in zip(cyc, cyc[1:] + cyc[:1])]
        if any(bc_map.get(e, 1) in (2, 4) for e in edges):
            continue                      # 含双/芳香键 => 芳香/不饱和，跳过
        sat_rings.append(np.asarray(cyc, dtype=np.int64))
    ring_pre = []
    for cyc in sat_rings:
        pd_c = pos_dft[cyc]
        nd, _, _ = fit_plane(pos_dft, cyc)
        cD = pd_c.mean(0)
        dD = (pd_c - cD) @ nd
        ring_pre.append((cyc, pd_c, nd, cD, dD))

    def ring_deg(xyz):
        if not ring_pre:
            return np.nan, np.zeros(0)
            # no rings
        vals = []
        for cyc, pd_c, nd, cD, dD in ring_pre:
            pa = kabsch_align(xyz[cyc], pd_c)
            dR = (pa - cD) @ nd
            c = corr(dR, dD)
            vals.append((1.0 - c) / 2.0 * 180.0)
        v = np.asarray(vals)
        return float(v.mean()), v

    # incumbent 参考
    inc_ring, inc_rvals = ring_deg(pos_ref)
    if quads.shape[0]:
        dq = np.abs(wrap180(tau_profile(pos_ref, quads) - tau_dft))
        inc_nr = float(dq.mean())
    else:
        dq = np.zeros(0)
        inc_nr = np.nan
    cat_inc = np.concatenate([dq, inc_rvals])
    inc_full = float(cat_inc.mean()) if cat_inc.size else np.nan

    params = AllChem.ETKDGv3()
    params.randomSeed = SEED + int(row)
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=k, params=params))
    if not ids:
        return ("embed-fail", row)
    K = k
    tau_nr = np.full(K, np.nan)
    ring_d = np.full(K, np.nan)
    full_d = np.full(K, np.nan)
    energy = np.full(K, np.nan)
    rmsd = np.full(K, np.nan)
    xyz_keep = {}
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
        xyz = xyz_mol[match]
        xyz_keep[slot] = xyz_mol
        rmsd[slot] = kabsch_rmsd(xyz, pos_dft)
        rd, rvals = ring_deg(xyz)
        ring_d[slot] = rd
        if quads.shape[0]:
            dq = np.abs(wrap180(tau_profile(xyz, quads) - tau_dft))
            tau_nr[slot] = float(dq.mean())
        else:
            dq = np.zeros(0)
        cat = np.concatenate([dq, rvals])
        full_d[slot] = float(cat.mean()) if cat.size else np.nan
    n_conf = len(ids)

    def pick(m):
        mm = m[:n_conf]
        return int(np.nanargmin(mm)) if np.isfinite(mm).any() else 0

    pf = pick(full_d)
    pr_ = pick(ring_d) if np.isfinite(ring_d[:n_conf]).any() else pf
    picks = {"plane_full": pf, "plane_ring": pr_, "mmff": pick(energy)}
    out_pos = {name: xyz_keep[s].tolist() for name, s in picks.items()}
    return (row, picks, tau_nr, ring_d, full_d, energy, rmsd, n_conf,
            inc_nr, inc_ring, inc_full, quads.shape[0], len(sat_rings),
            out_pos, z_mol)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out-dir", default="results/conformer_plane_select2")
    ap.add_argument("--jsonl-dir", default="data/pcq/holdout_k32")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.jsonl_dir, exist_ok=True)

    from demol.qm9 import QM9Dataset
    ds = QM9Dataset(CACHE_RDKIT, (0, 1, 2))
    n_all = len(ds)
    step = max(1, n_all // args.n)
    pickrows = sorted(range(0, n_all, step))[: args.n]
    pickset = set(pickrows)
    meta_r, meta_d = {}, {}
    with gzip.open(JSONL_RDKIT, "rt") as fh:
        for i, line in enumerate(fh):
            if i in pickset:
                d = json.loads(line)
                meta_r[i] = (d["labels"]["object"]["SMILES"],
                             float(d["labels"]["object"]["gap"]),
                             d["node_class"],
                             np.asarray(d["position"], dtype=np.float64))
    with gzip.open(JSONL_DFT, "rt") as fh:
        for i, line in enumerate(fh):
            if i in pickset:
                meta_d[i] = np.asarray(json.loads(line)["position"],
                                       dtype=np.float64)
    tasks = []
    for row in pickrows:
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
    results, bad = [], {}
    with mp.Pool(min(args.workers, os.cpu_count() or 8)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=16)):
            if isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], str):
                bad[r[0]] = bad.get(r[0], 0) + 1
                continue
            results.append(r)
            if (i + 1) % 500 == 0:
                dt = time.time() - t0
                print(f"[scan] {i+1}/{len(tasks)} {dt/(i+1)*1000:.0f} ms/mol "
                      f"eta {dt/(i+1)*(len(tasks)-i-1)/60:.1f} min", flush=True)
    print(f"[done] ok={len(results)} bad={bad} {time.time()-t0:.0f}s", flush=True)
    results.sort(key=lambda r: r[0])
    rows = np.array([r[0] for r in results])
    K = args.k

    def stack(idx):
        return np.stack([np.pad(r[idx], (0, K), constant_values=np.nan)[:K]
                         for r in results])
    tau_nr, ring_d, full_d = stack(2), stack(3), stack(4)
    energy, rmsd = stack(5), stack(6)
    n_conf = np.array([r[7] for r in results])
    inc_nr = np.array([r[8] for r in results])
    inc_ring = np.array([r[9] for r in results])
    inc_full = np.array([r[10] for r in results])
    n_quads = np.array([r[11] for r in results])
    n_sat = np.array([r[12] for r in results])
    picks = {nm: np.array([r[1][nm] for r in results])
             for nm in ("plane_full", "plane_ring", "mmff")}
    np.savez_compressed(os.path.join(args.out_dir, "per_mol.npz"),
                        rows=rows, tau_nr=tau_nr, ring=ring_d, full=full_d,
                        energy=energy, rmsd=rmsd, n_conf=n_conf,
                        inc_nr=inc_nr, inc_ring=inc_ring, inc_full=inc_full,
                        n_quads=n_quads, n_sat=n_sat,
                        **{f"pick_{k}": v for k, v in picks.items()})
    writers = {nm: gzip.open(os.path.join(args.jsonl_dir, f"{nm}.jsonl.gz"),
                             "wt", encoding="utf-8")
               for nm in ("plane_full", "plane_ring")}
    for r in results:
        row = r[0]
        smi, gap = meta_r[row][0], meta_r[row][1]
        z_mol = r[14]
        for nm, fh in writers.items():
            rec = {"position": r[13][nm], "node_class": z_mol,
                   "unitcell": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                   "labels": {"object": {"SMILES": smi, "gap": gap},
                              "node": None},
                   "subset_idx": int(row), "selector": nm,
                   "conformer": "rdkit-etkdgv3+mmff94s-k32"}
            fh.write(json.dumps(rec) + "\n")
    for fh in writers.values():
        fh.close()

    def stat(v):
        v = v[np.isfinite(v)]
        return f"{v.mean():.2f}/{np.median(v):.2f}" if len(v) else "—"
    lines = ["# K=32 显式面全指标（①②③④）选构象 — 几何层", "",
             f"n={len(results)}，K={K}；④环褶皱度当量=(1−corr)/2×180", "",
             "| 选择器 | ①②③ τ_nr | ④ ring | full | RMSD |",
             "| --- | --- | --- | --- | --- |"]
    for nm in ("plane_full", "plane_ring", "mmff"):
        s = picks[nm]
        tn = np.take_along_axis(tau_nr, s[:, None], 1)[:, 0]
        rg = np.take_along_axis(ring_d, s[:, None], 1)[:, 0]
        fu = np.take_along_axis(full_d, s[:, None], 1)[:, 0]
        rr = np.take_along_axis(rmsd, s[:, None], 1)[:, 0]
        lines.append(f"| {nm} | {stat(tn)} | {stat(rg)} | {stat(fu)} | "
                     f"{stat(rr)} |")
    lines += ["", f"- incumbent ①②③ {np.nanmean(inc_nr):.2f} / "
              f"④ {np.nanmean(inc_ring):.2f} / full {np.nanmean(inc_full):.2f}",
              f"- 有饱和环分子 {int((n_sat > 0).sum())}/{len(n_sat)}"]
    rep = "\n".join(lines)
    with open(os.path.join(args.out_dir, "report.md"), "w",
              encoding="utf-8") as fh:
        fh.write(rep)
    print(rep, flush=True)
    print(f"[done] -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
