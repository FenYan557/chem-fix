#!/usr/bin/env python
# 把 Molecule3D 子集 (stage5_export.py 产出的 npz) 特征化成 DeMol 缓存。
#
# 与 preprocess_pcq.py 的差别只有一处但要紧：targets 是 **12 列**，
# 与 data/qm9_cache 完全同宽，这样 merge_caches.py 才能在 npy 层面直接拼接。
# 列序沿用 demol/qm9.py 的 QM9_TARGETS：
#   0 mu(D) 1 alpha 2 homo(meV) 3 lumo(meV) 4 gap(meV) 5 r2 6 zpve
#   7 u0 8 u298 9 h298 10 g298 11 cv
# M3D 只有 mu / homo / lumo / gap，其余 8 列为 NaN（损失里按元素掩掉，
# 见 demol/losses.py 的 NaN-aware property_loss）。
#
# 用法（A100 上）：
#   ~/yangsensen/venvs/demol/bin/python scripts/preprocess_m3d.py \
#       --npz data/m3d/m3d_subset.npz --cache-dir data/m3d_cache --workers 16

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demol.features import featurize_molecule, rdkit_available  # noqa: E402
from demol.qm9 import N_TARGETS, QM9_TARGETS, write_cache  # noqa: E402


def load_npz(path: str) -> list[dict]:
    d = np.load(path, allow_pickle=True)
    pos = d["pos"]
    z = d["z"]
    off = d["atom_offsets"]
    targets = d["targets"]
    index = d["index"]
    assert off[0] == 0 and off[-1] == pos.shape[0], "atom_offsets 与 pos 不一致"
    assert targets.shape == (len(index), N_TARGETS), \
        f"targets 形状 {targets.shape} != ({len(index)}, {N_TARGETS})"
    recs = []
    for k in range(len(index)):
        i0, i1 = int(off[k]), int(off[k + 1])
        recs.append({
            "index": int(index[k]),
            "pos": np.asarray(pos[i0:i1], dtype=np.float32),
            "z": np.asarray(z[i0:i1], dtype=np.int64),
            "targets": np.asarray(targets[k], dtype=np.float32),
        })
    return recs


def _featurize_batch(job) -> list[dict]:
    batch, prefer_rdkit = job
    out: list[dict] = []
    for rec in batch:
        try:
            feats = featurize_molecule(rec["pos"], rec["z"], prefer_rdkit=prefer_rdkit)
        except Exception:
            continue
        if feats.bond_pairs.shape[0] == 0:
            continue
        t = np.asarray(rec["targets"], dtype=np.float32)
        if not np.isfinite(t[[0, 2, 3, 4]]).all():
            continue                      # mu/homo/lumo/gap 必须齐全
        out.append({"index": rec["index"], "feats": feats, "targets": t})
    return out


def featurize_all(records, prefer_rdkit, workers, batch, batch_timeout, tag="m3d"):
    """多进程分批特征化；某批超时视为含挂死分子，整批跳过并重建进程池。"""
    import multiprocessing as mp

    out_records: list[dict] = []
    skipped = 0
    t0 = time.time()
    stream = iter(records)
    pool = mp.Pool(processes=workers)
    scanned = 0
    try:
        items = list(itertools.islice(stream, batch))
        while items:
            start = scanned
            scanned += len(items)
            res = pool.apply_async(_featurize_batch, ((items, prefer_rdkit),))
            try:
                got = res.get(timeout=batch_timeout)
                skipped += len(items) - len(got)
                out_records.extend(got)
            except mp.TimeoutError:
                skipped += len(items)
                print(f"[warn] [{tag}] batch @{start} 超过 {batch_timeout:.0f}s，"
                      f"整批跳过 {len(items)} 条并重建进程池", flush=True)
                pool.terminate()
                pool.join()
                pool = mp.Pool(processes=workers)
            rate = len(out_records) / max(1e-9, time.time() - t0)
            print(f"       [{tag}] {scanned:7d} scanned, {len(out_records)} featurised "
                  f"({rate:5.0f}/s, skipped {skipped})", flush=True)
            items = list(itertools.islice(stream, batch))
    finally:
        pool.terminate()
        pool.join()
    return out_records, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--backend", choices=("auto", "rdkit", "geometry"), default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--batch-timeout", type=float, default=600.0)
    args = ap.parse_args(argv)

    use_rdkit = args.backend == "rdkit" or (args.backend == "auto" and rdkit_available())
    print(f"[info] backend: {'rdkit' if use_rdkit else 'geometry'}", flush=True)

    t0 = time.time()
    records = load_npz(args.npz)
    if args.limit:
        records = records[: args.limit]
    print(f"[info] loaded {len(records)} molecules from {args.npz} "
          f"({time.time() - t0:.0f}s)", flush=True)

    feats, skipped = featurize_all(records, use_rdkit, args.workers, args.batch,
                                   args.batch_timeout)
    n = len(feats)
    print(f"[info] featurised {n} (skipped {skipped}) in {(time.time() - t0) / 60:.1f} min",
          flush=True)
    if n == 0:
        return 1

    os.makedirs(args.cache_dir, exist_ok=True)
    stats = write_cache(feats, args.cache_dir)
    np.save(os.path.join(args.cache_dir, "split.npy"), np.zeros(n, dtype=np.int8))

    T = np.stack([r["targets"] for r in feats]).astype(np.float64)
    per = {}
    for k, spec in enumerate(QM9_TARGETS):
        col = T[:, k]
        fin = np.isfinite(col)
        per[spec.name] = {
            "unit": spec.unit,
            "n_finite": int(fin.sum()),
            "mean": round(float(np.nanmean(col)), 4) if fin.any() else None,
            "std": round(float(np.nanstd(col)), 4) if fin.any() else None,
            "min": round(float(np.nanmin(col)), 4) if fin.any() else None,
            "max": round(float(np.nanmax(col)), 4) if fin.any() else None,
        }
    stats.update({
        "source": "molecule3d_subset",
        "backend": "rdkit" if use_rdkit else "geometry",
        "n_targets": N_TARGETS,
        "targets": [{"name": s.name, "unit": s.unit, "atomised": bool(s.atomize)}
                    for s in QM9_TARGETS],
        "nan_targets": [s.name for s in QM9_TARGETS
                        if per[s.name]["n_finite"] == 0],
        "target_stats": per,
        "n_train": n,
        "n_val": 0,
        "skipped": skipped,
    })
    with open(os.path.join(args.cache_dir, "cache_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[ok  ] cache -> {args.cache_dir}: n={n} max_atoms={stats['max_atoms']} "
          f"max_bonds={stats['max_bonds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
