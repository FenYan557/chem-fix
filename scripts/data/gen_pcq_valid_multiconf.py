#!/usr/bin/env python
# PCQ valid 多构象生成：每个 SMILES 生成 K 个 RDKit ETKDGv3 + MMFF 构象，
# 记录每个构象的 MMFF 能量，用于 (a) 最低能量构象评测 (b) 多构象集成评测。
#
# 输出 jsonl.gz，每行一个 (分子, 构象) 记录，字段在 gen_pcq_valid_conformers.py
# 的记录格式基础上增加 conf_id 与 mmff_energy。
#
# 用法（服务器，CPU 多核，不需要 GPU）：
#   ~/yangsensen/venvs/demol/bin/python scripts/gen_pcq_valid_multiconf.py \
#       --smiles-file data/pcq/valid_smiles.csv \
#       --out data/pcq/valid_rdkit_k8.jsonl.gz \
#       --n-confs 8 --workers 48

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time


def _gen_one(job):
    """一个 SMILES -> K 条 jsonl 记录（失败返回空列表）。"""
    idx, smiles, gap, base_seed, mmff_iters, n_confs = job
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    mol = Chem.AddHs(mol)

    recs = []
    for c in range(n_confs):
        params = AllChem.ETKDGv3()
        params.randomSeed = (base_seed + idx * 1000 + c) % (2**31 - 1)
        mol_c = Chem.Mol(mol)
        if AllChem.EmbedMolecule(mol_c, params) != 0:
            continue
        try:
            res = AllChem.MMFFOptimizeMolecule(mol_c, maxIters=mmff_iters)
            mm = AllChem.MMFFGetMoleculeProperties(mol_c)
            ff = AllChem.MMFFGetMoleculeForceField(mol_c, mm)
            energy = float(ff.CalcEnergy()) if ff is not None else float("nan")
        except Exception:
            energy = float("nan")
        conf = mol_c.GetConformer()
        recs.append({
            "position": [list(conf.GetAtomPosition(j)) for j in range(mol_c.GetNumAtoms())],
            "node_class": [a.GetAtomicNum() for a in mol_c.GetAtoms()],
            "unitcell": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "labels": {"object": {"SMILES": smiles, "gap": gap}, "node": None},
            "subset_idx": idx,
            "conf_id": c,
            "mmff_energy": energy,
            "conformer": "rdkit-etkdgv3+mmff",
        })
    return recs


def read_smiles_file(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.readline()
        fh.seek(0)
        if "," in head and "smiles" in head.lower():
            for i, row in enumerate(csv.DictReader(fh)):
                smi = row.get("smiles") or row.get("SMILES") or ""
                gap = row.get("gap", row.get("y", ""))
                rows.append({
                    "idx": int(row.get("idx", i) or i),
                    "smiles": smi.strip(),
                    "gap": float(gap) if gap not in ("", None) else None,
                })
        else:
            for i, line in enumerate(fh):
                smi = line.strip()
                if smi:
                    rows.append({"idx": i, "smiles": smi, "gap": None})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smiles-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-confs", type=int, default=8)
    ap.add_argument("--mmff-iters", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args(argv)

    rows = read_smiles_file(args.smiles_file)
    if args.limit:
        rows = rows[: args.limit]
    print(f"[info] {len(rows)} SMILES x {args.n_confs} confs", flush=True)

    t0 = time.time()
    ok_mol = ok_conf = 0
    jobs = ((r["idx"], r["smiles"], r["gap"], args.seed, args.mmff_iters,
             args.n_confs) for r in rows)
    import multiprocessing as mp
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        with mp.Pool(args.workers) as pool:
            for recs in pool.imap(_gen_one, jobs, chunksize=100):
                if not recs:
                    continue
                ok_mol += 1
                for rec in recs:
                    out.write(json.dumps(rec) + "\n")
                    ok_conf += 1
                if ok_mol % 5000 == 0:
                    el = time.time() - t0
                    print(f"[info] {ok_mol} mols, {ok_conf} confs, "
                          f"{el:.0f}s, eta {el / ok_mol * (len(rows) - ok_mol) / 60:.0f} min",
                          flush=True)
    print(f"[done] mols={ok_mol} confs={ok_conf} -> {args.out} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
