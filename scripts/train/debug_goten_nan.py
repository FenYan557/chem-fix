# -*- coding: utf-8 -*-
"""Track B NaN 定位探针：逐段重放 GotenTrack.forward 并查 isfinite。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402


def stat(name, t):
    t = t.float()
    print(f"  {name}: finite={bool(torch.isfinite(t).all())} "
          f"shape={tuple(t.shape)} max={float(t.nan_to_num().abs().max()):.3e}",
          flush=True)


def main() -> int:
    from demol.pairs import build_pairs_loaders
    from demol.gotenet_track import (
        GotenTrack, GotenTrackConfig, _fresh_backbone)
    from demol.icfeat import ATOM_IC_WIDTH

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets, loaders = build_pairs_loaders(
        "data/pcq_pairs_cache", "data/pcq_pairs_plans",
        batch_size=4, num_workers=0)
    batch = next(iter(loaders["val"]))
    plan = batch["plan"]
    backbone = _fresh_backbone(n_atom_basis=64, n_interactions=2,
                               n_ic_feats=ATOM_IC_WIDTH(16),
                               max_num_neighbors=16)
    track = GotenTrack(backbone, GotenTrackConfig(
        head_hidden=64, n_classes=3)).to(device)
    batch = {k: v.to(device) if hasattr(v, "to") else v
             for k, v in batch.items()}
    plan = {k: v.to(device) if hasattr(v, "to") else v
            for k, v in plan.items()}

    with torch.no_grad():
        z_flat, pos_flat, batch_vec, pos, atom_mask = track._flat(batch)
        stat("pos_flat", pos_flat)
        print(f"  atom_mask sum={int(atom_mask.sum())}/{atom_mask.numel()}",
              flush=True)
        edge_index, edge_diff, edge_vec = track.distance(pos_flat, batch_vec)
        stat("edge_diff", edge_diff)
        stat("edge_vec", edge_vec)
        print(f"  n_edges={edge_index.shape[1]} "
              f"zero_len={int((edge_diff.squeeze(-1) == 0).sum())}", flush=True)
        ic = track._ic_flat(pos, batch, plan)
        stat("ic", ic)
        h, X = track.backbone(
            z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
        stat("h", h)
        stat("X", X)
        xi = track.x_inv(track._x_norms(X))
        stat("xi", xi)
        h_d = track._unpool(h, batch)
        xi_d = track._unpool(xi, batch)
        dtau, info = track._head_forward(
            h_d, xi_d, pos, batch, plan, 0.0)
        stat("dtau", dtau)
        for k, v in info.items():
            if torch.is_tensor(v):
                stat(f"info.{k}", v)
    print("---- 逐轮手动复现 ----", flush=True)
    from demol.corrector import apply_corrections, batch_torsion_cossin
    with torch.no_grad():
        for r in range(2):
            edge_index, edge_diff, edge_vec = track.distance(
                pos_flat, batch_vec)
            ic = track._ic_flat(pos, batch, plan, atom_mask)
            h, X = track.backbone(
                z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
            h_d = track._unpool(h, batch)
            xi_d = track._unpool(track.x_inv(track._x_norms(X)), batch)
            dtau, info = track._head_forward(
                h_d, xi_d, pos, batch, plan, 0.0)
            with torch.no_grad():
                cos_t, sin_t = batch_torsion_cossin(
                    pos, plan["quads"].long())
            print(f"  r{r}: h={bool(torch.isfinite(h).all())} "
                  f"cos_t={bool(torch.isfinite(cos_t).all())} "
                  f"dtau={bool(torch.isfinite(dtau).all())} "
                  f"dtau_max={float(dtau.nan_to_num().abs().max()):.2e}",
                  flush=True)
            dtau = dtau.clamp(-track.max_dtau, track.max_dtau)
            pos = apply_corrections(pos, plan, {"dtau": dtau}, atom_mask)
            pos_flat = pos[atom_mask]
            nan_real = int((~torch.isfinite(pos).all(-1) & atom_mask).sum())
            print(f"  r{r}: apply 后 pos finite={bool(torch.isfinite(pos).all())} "
                  f"真实NaN={nan_real}", flush=True)
    print("DEBUG_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
