#!/usr/bin/env python
# 验证 "MMFF 能量最低的构象最接近 DFT 构象" 这一假设。
#
# 从 holdout_dft.jsonl.gz（含 DFT 构象）抽样 N 个分子，每个生成 K 个
# RDKit ETKDGv3+MMFF 构象，计算与 DFT 构象的 RMSD（GetBestRMS），输出：
#   - MMFF 能量与 DFT-RMSD 的 Spearman 相关（逐分子）
#   - "最低 MMFF = 最小 RMSD" 的命中率
#   - best-MMFF 构象 vs 随机构象的平均 RMSD
#
# 用法：
#   python scripts/validate_mmff_selection.py \
#       --dft-jsonl data/pcq/holdout_dft.jsonl.gz --n 2000 --n-confs 8 --workers 32

from __future__ import annotations

import argparse
import gzip
import json
import time


def _work(job):
    idx, smiles, gap, dft_pos, n_confs, mmff_iters = job
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    n = mol.GetNumAtoms()
    dft = dft_pos
    if len(dft) != n:
        return None

    # DFT 参考构象
    ref = Chem.Mol(mol)
    ref.RemoveAllConformers()
    cref = Chem.Conformer(n)
    for j in range(n):
        cref.SetAtomPosition(j, tuple(map(float, dft[j])))
    ref.AddConformer(cref, assignId=True)

    confs = []
    for c in range(n_confs):
        p = AllChem.ETKDGv3()
        p.randomSeed = (42 + idx * 1000 + c) % (2**31 - 1)
        m = Chem.Mol(mol)
        if AllChem.EmbedMolecule(m, p) != 0:
            continue
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=mmff_iters)
            mm = AllChem.MMFFGetMoleculeProperties(m)
            ff = AllChem.MMFFGetMoleculeForceField(m, mm)
            e = float(ff.CalcEnergy()) if ff is not None else float("nan")
        except Exception:
            e = float("nan")
        try:
            rmsd = float(AllChem.GetBestRMS(m, ref))
        except Exception:
            rmsd = float("nan")
        confs.append((e, rmsd))
    if len(confs) < 2:
        return None
    return idx, confs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dft-jsonl", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-confs", type=int, default=8)
    ap.add_argument("--mmff-iters", type=int, default=500)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args(argv)

    jobs = []
    with gzip.open(args.dft_jsonl, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            labels = rec.get("labels", {}).get("object", {})
            jobs.append((rec["subset_idx"], labels.get("SMILES", ""),
                         labels.get("gap"), rec["position"],
                         args.n_confs, args.mmff_iters))
            if len(jobs) >= args.n:
                break
    print(f"[info] {len(jobs)} mols x {args.n_confs} confs", flush=True)

    import multiprocessing as mp
    import math
    import random

    t0 = time.time()
    results = []
    with mp.Pool(args.workers) as pool:
        for r in pool.imap(_work, jobs, chunksize=20):
            if r is not None:
                results.append(r)
            if len(results) % 500 == 0 and results:
                print(f"[info] {len(results)} done, {time.time()-t0:.0f}s", flush=True)

    # 统计（手写 Spearman，避免依赖 scipy）
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r

    def spearman(a, b):
        ra, rb = ranks(a), ranks(b)
        ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        da = math.sqrt(sum((x - ma) ** 2 for x in ra))
        db = math.sqrt(sum((x - mb) ** 2 for x in rb))
        return num / (da * db) if da > 0 and db > 0 else float("nan")

    sp, hit, best_rmsd, rand_rmsd, worst_rmsd = [], 0, [], [], []
    for idx, confs in results:
        confs = [(e, r) for e, r in confs
                 if not (math.isnan(e) or math.isnan(r))]
        if len(confs) < 2:
            continue
        es = [c[0] for c in confs]
        rs = [c[1] for c in confs]
        rho = spearman(es, rs)
        if not math.isnan(rho):
            sp.append(rho)
        i_e = min(range(len(confs)), key=lambda i: es[i])
        i_r = min(range(len(confs)), key=lambda i: rs[i])
        hit += int(i_e == i_r)
        best_rmsd.append(rs[i_e])
        rand_rmsd.append(random.choice(rs))
        worst_rmsd.append(max(rs))

    m = len(sp)
    f = lambda v: sum(v) / len(v)
    print(f"[done] n={m}")
    print(f"[done] Spearman(MMFF能, DFT-RMSD) mean={f(sp):.3f} "
          f"median={sorted(sp)[m//2]:.3f} frac>0.5={sum(x>0.5 for x in sp)/m:.1%}")
    print(f"[done] 最低MMFF即最小RMSD 命中率 = {hit/m:.1%} "
          f"(随机期望 {1/args.n_confs:.1%})")
    print(f"[done] RMSD: best-MMFF={f(best_rmsd):.3f}A "
          f"random={f(rand_rmsd):.3f}A worst={f(worst_rmsd):.3f}A")


if __name__ == "__main__":
    main()
