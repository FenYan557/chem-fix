#!/usr/bin/env python
# 从 PCQM4Mv2 train 全量标签里抽一个 "holdout" 名单：排除指定子集（如
# ChemBERTa2 140k）里出现过的分子，再对补集随机蓄水池采样 N 条。
#
# 用途：构象消融实验——同一批 holdout 分子分别用 DFT 构象（SDF 抽取）和
# RDKit 构象（现场生成）评测同一个 LoRA 模型，隔离构象来源的影响。
#
# 输出 csv 列：idx,smiles,y —— 与 extract_pcq_subset_sdf.py 和
# gen_pcq_valid_conformers.py 的输入格式兼容。
#
# 用法（A100 上）：
#   ~/yangsensen/venvs/demol/bin/python scripts/make_holdout_list.py \
#       --labels-csv data/pcq/pcq_train_labels.csv \
#       --subset-csv data/pcq/chemberta2_train_subset_140k.csv \
#       --n 73000 --out data/pcq/holdout_smiles.csv

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import random
import sys
import time


def _canon_one(smiles: str):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # isomericSmiles=False：与 extract_pcq_subset_sdf.py 的匹配口径一致
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def _canon_smiles_batch(smiles_list):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [_canon_one(s) for s in smiles_list]


def _canon_row_batch(items):
    """items: [(idx, smiles, gap)] -> [(idx, smiles, gap, canonical)]"""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for idx, smi, gap in items:
        out.append((idx, smi, gap, _canon_one(smi)))
    return out


def _batches(iterable, size):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-csv", required=True,
                    help="全量 train 标签 csv（smiles,homolumogap）")
    ap.add_argument("--subset-csv", required=True,
                    help="要排除的子集名单 csv（含 smiles 列）")
    ap.add_argument("--n", type=int, default=73000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    try:
        import rdkit  # noqa: F401
    except ImportError:
        print("[err ] 需要 rdkit", file=sys.stderr)
        return 2

    t0 = time.time()

    # 1) 排除集：子集名单的 canonical SMILES
    subset_smiles: list[str] = []
    with open(args.subset_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            subset_smiles.append(row["smiles"])
    with mp.Pool(args.workers) as pool:
        exclude = set()
        for batch_res in pool.imap(_canon_smiles_batch,
                                   _batches(iter(subset_smiles), 2000)):
            exclude.update(c for c in batch_res if c is not None)
    print(f"[info] 排除集 {len(exclude)} 种 canonical SMILES "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 2) 流式扫全量标签，对补集做蓄水池采样
    rng = random.Random(args.seed)
    reservoir: list[tuple[int, str, float]] = []
    seen = kept = skipped = 0

    def row_iter():
        with open(args.labels_csv, newline="", encoding="utf-8") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                yield i, row["smiles"], row["homolumogap"]

    with mp.Pool(args.workers) as pool:
        for batch_res in pool.imap(_canon_row_batch,
                                   _batches(row_iter(), 2000)):
            for idx, smi, gap, csmi in batch_res:
                seen += 1
                if csmi is None or csmi in exclude:
                    skipped += 1
                    continue
                kept += 1
                item = (idx, smi, float(gap))
                if len(reservoir) < args.n:
                    reservoir.append(item)
                else:
                    j = rng.randrange(kept)
                    if j < args.n:
                        reservoir[j] = item
            if seen % 400000 < 2000:
                print(f"[info] 已扫 {seen}, 补集 {kept}, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "smiles", "y"])
        for idx, smi, gap in sorted(reservoir):
            w.writerow([idx, smi, gap])
    print(f"[ok  ] {len(reservoir)} 条 -> {args.out}, 补集总量 {kept}, "
          f"排除/坏 {skipped}, 耗时 {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
