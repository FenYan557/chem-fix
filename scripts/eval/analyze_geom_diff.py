
"""Heavy-atom geometry diff RDKit vs DFT with graph-isomorphism atom mapping."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import networkx as nx

from eval_pcq_lora import load_finetuned
from demol.qm9 import QM9Dataset, qm9_collate
from run_common import resolve_device


def predict_all(model, std, cache_dir, device, limit, batch_size=256):
    ds = QM9Dataset(cache_dir, split_ids=(0, 1, 2))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size,
                                         shuffle=False, collate_fn=qm9_collate)
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model({**batch, "targets": batch["targets"]},
                            mask_ratio=0.0, coord_noise=0.0)
            p = out["prop"][:, 0].float().cpu().numpy()
            preds.append(p * std.std[0] + std.mean[0])
            trues.append(batch["targets"][:, 0].float().cpu().numpy())
    return np.concatenate(preds)[:limit], np.concatenate(trues)[:limit]


def heavy_graph(z, bonds):
    heavy = [i for i in range(len(z)) if z[i] > 1]
    idx = {a: k for k, a in enumerate(heavy)}
    g = nx.Graph()
    for a in heavy:
        g.add_node(idx[a], z=int(z[a]))
    for a, b in bonds:
        a, b = int(a), int(b)
        if a in idx and b in idx:
            g.add_edge(idx[a], idx[b])
    pos_idx = heavy
    return g, pos_idx


def map_atoms(z_r, b_r, z_d, b_d):
    g_r, h_r = heavy_graph(z_r, b_r)
    g_d, h_d = heavy_graph(z_d, b_d)
    gm = nx.algorithms.isomorphism.GraphMatcher(
        g_r, g_d, node_match=lambda a, b: a["z"] == b["z"])
    for iso in gm.isomorphisms_iter():
        # iso: g_r heavy-idx -> g_d heavy-idx
        perm_d = [h_d[iso[k]] for k in range(len(h_r))]  # d atom per r-heavy order
        return h_r, perm_d
    return None, None


def kabsch_rmsd(p, q):
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    diff = p - q @ r.T
    return float(np.sqrt((diff ** 2).sum(-1).mean()))


def dihedral(a, b, c, d):
    b1 = c - b
    b1 = b1 / (np.linalg.norm(b1) + 1e-12)
    v = (a - b) - ((a - b) @ b1) * b1
    w = (d - c) - ((d - c) @ b1) * b1
    return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))


def geom_stats(pos_r, pos_d, bonds):
    bonds = np.asarray(bonds)
    lr = np.linalg.norm(pos_r[bonds[:, 0]] - pos_r[bonds[:, 1]], axis=-1)
    ld = np.linalg.norm(pos_d[bonds[:, 0]] - pos_d[bonds[:, 1]], axis=-1)
    bl = float(np.abs(lr - ld).mean())
    adj = {}
    for a, b in bonds:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    angles, diheds = [], []
    for i, nb in adj.items():
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                j, k = nb[x], nb[y]
                vr1 = pos_r[j] - pos_r[i]; vr2 = pos_r[k] - pos_r[i]
                vd1 = pos_d[j] - pos_d[i]; vd2 = pos_d[k] - pos_d[i]
                cr = vr1 @ vr2 / (np.linalg.norm(vr1) * np.linalg.norm(vr2) + 1e-12)
                cd = vd1 @ vd2 / (np.linalg.norm(vd1) * np.linalg.norm(vd2) + 1e-12)
                angles.append(abs(np.degrees(np.arccos(np.clip(cr, -1, 1)))
                                  - np.degrees(np.arccos(np.clip(cd, -1, 1)))))
    for b in bonds:
        i, j = int(b[0]), int(b[1])
        for a in adj.get(i, []):
            if a == j:
                continue
            for d in adj.get(j, []):
                if d == i or d == a:
                    continue
                tr = dihedral(pos_r[a], pos_r[i], pos_r[j], pos_r[d])
                td = dihedral(pos_d[a], pos_d[i], pos_d[j], pos_d[d])
                dd = abs(tr - td)
                diheds.append(min(dd, 360 - dd))
    return (bl,
            float(np.mean(angles)) if angles else 0.0,
            float(np.mean(diheds)) if diheds else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rdkit-cache", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--dft-cache", default="data/pcq_cache_holdout_dft")
    ap.add_argument("--limit", type=int, default=20000)
    args = ap.parse_args()

    device = resolve_device("auto")
    model, std = load_finetuned(args.ckpt, None, None)
    model = model.to(device).eval()
    pr, tr = predict_all(model, std, args.rdkit_cache, device, args.limit)
    pd_, td = predict_all(model, std, args.dft_cache, device, args.limit)
    tax = np.abs(pr - tr) - np.abs(pd_ - td)

    ds_r = QM9Dataset(args.rdkit_cache, split_ids=(0, 1, 2))
    ds_d = QM9Dataset(args.dft_cache, split_ids=(0, 1, 2))
    n = min(args.limit, len(ds_r))
    rmsd = np.full(n, np.nan); bl = np.full(n, np.nan)
    ang = np.full(n, np.nan); dih = np.full(n, np.nan)
    fails = 0
    for k in range(n):
        a, b = ds_r[k], ds_d[k]
        h_r, perm_d = map_atoms(a["z"], a["bond_pairs"], b["z"], b["bond_pairs"])
        if h_r is None:
            fails += 1
            continue
        pr_pos = a["pos"][h_r]
        pd_pos = b["pos"][perm_d]
        hb = []
        amap = {g: i for i, g in enumerate(h_r)}
        for x, y in a["bond_pairs"]:
            x, y = int(x), int(y)
            if x in amap and y in amap:
                hb.append((amap[x], amap[y]))
        rmsd[k] = kabsch_rmsd(pr_pos, pd_pos)
        bl[k], ang[k], dih[k] = geom_stats(pr_pos, pd_pos, np.asarray(hb))
        if (k + 1) % 2000 == 0:
            print(f"[geom] {k + 1}/{n} fails={fails}", flush=True)
    ok = ~np.isnan(rmsd)
    tax = tax[:n][ok]
    print(f"=== overall (n={ok.sum()}, iso fails={fails}) ===")
    print(f"Kabsch RMSD   mean={np.nanmean(rmsd):.3f} A  median={np.nanmedian(rmsd):.3f}")
    print(f"bond len MAE  mean={np.nanmean(bl) * 1000:.1f} mA  median={np.nanmedian(bl) * 1000:.1f}")
    print(f"angle MAE     mean={np.nanmean(ang):.2f} deg  median={np.nanmedian(ang):.2f}")
    print(f"dihedral MAE  mean={np.nanmean(dih):.2f} deg  median={np.nanmedian(dih):.2f}")
    print(f"tax           mean={tax.mean() * 1000:.1f} meV")

    from scipy.stats import pearsonr, spearmanr
    print("=== corr with tax (Pearson / Spearman) ===")
    for name, v in (("rmsd", rmsd[ok]), ("bond_len", bl[ok]),
                    ("angle", ang[ok]), ("dihedral", dih[ok])):
        print(f"{name:>10}: pearson={pearsonr(v, tax)[0]:.3f} "
              f"spearman={spearmanr(v, tax)[0]:.3f}")

    print("=== tax by dihedral-MAE bin ===")
    dv = dih[ok]
    for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 180)]:
        m = (dv >= lo) & (dv < hi)
        if m.sum() < 50:
            continue
        print(f"{lo:>3}-{hi:<3} deg  n={m.sum():>6}  tax={tax[m].mean() * 1000:>7.1f} meV")


if __name__ == "__main__":
    main()
