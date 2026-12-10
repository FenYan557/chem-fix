#!/usr/bin/env python
# 构建 G 监督训练对：从 PCQM4Mv2 官方 SDF 流式抽取 chemberta2 子集分子，
# 在 SDF mol 副本上现场做 ETKDGv3+MMFF 嵌入，得到与 DFT 构象严格原子对齐的
# RDKit 构象（同一 mol 对象 -> 同一原子顺序）。
#
# 输出:
#   1) jsonl.gz: position=RDKit 构象(SDF 原子序), node_class, labels, subset_idx,
#      conformer="rdkit-paired" —— 可直接喂 preprocess_pcq.py
#   2) sidecar npz: pos_dft (float32, 按 jsonl 行序拼接) + n_atoms —— 训练时按
#      cache 行号切片即可（preprocess 保持 jsonl 行序）
#
# 用法:
#   ~/yangsensen/venvs/demol/bin/python scripts/build_pair_jsonl.py \
#       --sdf data/pcq/pcqm4m-v2-train.sdf \
#       --subset-csv data/pcq/subset132k_smiles.csv \
#       --out data/pcq/pairs132k.jsonl.gz \
#       --sidecar data/pcq/pairs132k_dftpos.npz --workers 48

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from collections import defaultdict, deque
from multiprocessing import Pool

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


# set by main() when --emit-dft
EMIT_DFT = False
CONFORMER_TAG = "rdkit-paired"
SEED_BASE = 42


def embed_on_copy(payload):
    """在 SDF mol 的副本上嵌入 RDKit 构象；原子顺序与 SDF mol 完全一致。"""
    idx, smiles, gap, mol_block, pos_dft = payload
    mol = Chem.MolFromMolBlock(mol_block, sanitize=False, removeHs=False)
    if mol is None:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                         ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                         catchErrors=True)
        if EMIT_DFT:
            z = [a.GetAtomicNum() for a in mol.GetAtoms()]
            if len(z) != pos_dft.shape[0]:
                return None
            return idx, smiles, gap, z, pos_dft.copy(), pos_dft
        mol.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = SEED_BASE + int(idx)
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        pos_rdkit = np.asarray(
            [list(conf.GetAtomPosition(i)) for i in range(n)], dtype=np.float32)
        z = [a.GetAtomicNum() for a in mol.GetAtoms()]
        if pos_rdkit.shape[0] != pos_dft.shape[0]:
            return None
        return idx, smiles, gap, z, pos_rdkit, pos_dft
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", required=True)
    ap.add_argument("--subset-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--emit-dft", action="store_true",
                    help="emit DFT coordinates as position (no embedding)")
    ap.add_argument("--seed-base", type=int, default=42,
                    help="ETKDG random seed base (use a different value to "
                         "generate a second, independent RDKit conformer)")
    args = ap.parse_args()

    global EMIT_DFT, CONFORMER_TAG, SEED_BASE
    SEED_BASE = args.seed_base
    if args.emit_dft:
        EMIT_DFT = True
        CONFORMER_TAG = "dft"

    wanted: dict[str, deque] = defaultdict(deque)
    with open(args.subset_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            csmi = canonical(row["smiles"])
            if csmi:
                wanted[csmi].append((int(row["idx"]), row["smiles"], float(row["y"])))
    n_target = sum(len(v) for v in wanted.values())
    print(f"[info] target rows={n_target}, canonical={len(wanted)}", flush=True)

    pool = Pool(args.workers)
    n_found = n_ok = n_fail = 0
    t0 = time.time()
    sidecar_pos, sidecar_n = [], []

    suppl = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=False)
    pending = []

    def flush():
        nonlocal n_ok, n_fail, pending
        if not pending:
            return
        for res in pool.imap_unordered(embed_on_copy, pending, chunksize=32):
            if res is None:
                n_fail += 1
                continue
            idx, smiles, gap, z, pos_rdkit, pos_dft = res
            rec = {
                "position": pos_rdkit.tolist(),
                "node_class": z,
                "unitcell": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "labels": {"object": {"SMILES": smiles, "gap": gap}, "node": None},
                "subset_idx": idx,
                "conformer": CONFORMER_TAG,
            }
            fout.write(json.dumps(rec) + "\n")
            sidecar_pos.append(pos_dft.astype(np.float32))
            sidecar_n.append(len(z))
            n_ok += 1
        print(f"[prog] found={n_found} ok={n_ok} fail={n_fail} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        pending = []

    with gzip.open(args.out, "wt") as fout:
        for mol in suppl:
            if mol is None:
                continue
            try:
                mol.UpdatePropertyCache(strict=False)
                smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
            except Exception:
                continue
            dq = wanted.get(smi)
            if not dq:
                continue
            idx, smiles, gap = dq.popleft()
            n_found += 1
            try:
                conf = mol.GetConformer()
                n = mol.GetNumAtoms()
                pos_dft = np.asarray(
                    [list(conf.GetAtomPosition(i)) for i in range(n)], dtype=np.float32)
                pending.append((idx, smiles, gap, Chem.MolToMolBlock(mol), pos_dft))
            except Exception:
                n_fail += 1
            if len(pending) >= args.chunk:
                flush()
            if n_found % 20000 == 0 and n_found:
                print(f"[scan] matched={n_found} ({(time.time()-t0)/60:.1f} min)", flush=True)
        flush()

    np.savez_compressed(args.sidecar,
                        pos_dft=np.concatenate(sidecar_pos),
                        n_atoms=np.asarray(sidecar_n, dtype=np.int64))
    print(f"[done] ok={n_ok} fail={n_fail} -> {args.out} + {args.sidecar} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
