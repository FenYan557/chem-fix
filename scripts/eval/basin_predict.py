#!/usr/bin/env python
"""DFT basin 可预测性诊断（12-09 用户"为什么修得少，几何选择是随机的？"）。
把"可预测性封顶"假设变实证：训强 basin 分类器（TauNet 图编码+3类头），从
RDKit 几何+分子图预测 DFT basin（anti/gauche+/gauche-），val 准确率 vs
边际先验（永远多数类）+ vs RDKit 原样基线。>>先验=有系统信号（修正器欠拟合，
值得加大）；≈先验=basin 选择从这些特征接近不可预测（路线真封顶）。
用法：python scripts/eval/basin_predict.py --steps 6000 --dim 256 --layers 4
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demol.taunet import (TauNet, TauNetConfig, taunet_collate, TauPairDataset,
                          build_geom_feats, tau_add)


def basin_label(cos, sin):
    """3 类：0=anti(|τ|≥120°), 1=gauche+(0≤τ<120), 2=gauche-(-120<τ<0)。"""
    ang = torch.atan2(sin, cos)               # (-π,π]
    lab = torch.zeros_like(ang, dtype=torch.long)
    lab = torch.where(ang >= 2.0944, torch.zeros_like(lab), lab)   # anti+
    lab = torch.where(ang <= -2.0944, torch.zeros_like(lab), lab)  # anti-
    lab = torch.where((ang >= 0) & (ang < 2.0944), torch.ones_like(lab), lab)
    lab = torch.where((ang < 0) & (ang > -2.0944),
                      torch.full_like(lab, 2), lab)
    return lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-mod", type=int, default=50)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = TauNetConfig(dim=args.dim, n_layers=args.layers, n_heads=4, ffn_mult=2,
                       atom_feat=True, atom_graph=True, cls_bins=0, vm_k=0,
                       rounds=0, plane_tau=False)
    model = TauNet(cfg).to(device)
    d = args.dim
    head = nn.Sequential(nn.Linear(3 * d + 2, 128), nn.GELU(),
                         nn.Linear(128, 3)).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    ds = TauPairDataset(args.cache, args.dftpos, args.plans, split_ids=(0,),
                        carve="train", val_mod=args.val_mod)
    ds_val = TauPairDataset(args.cache, args.dftpos, args.plans, split_ids=(0,),
                            carve="val", val_mod=args.val_mod)
    g = torch.Generator().manual_seed(42)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                       shuffle=True, collate_fn=taunet_collate,
                                       num_workers=8, generator=g,
                                       persistent_workers=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=args.batch_size,
                                           shuffle=False, collate_fn=taunet_collate,
                                           num_workers=2)
    val_batch = next(iter(val_loader))
    val_batch = {k: v.to(device) for k, v in val_batch.items()}
    print(f"[basin] train={len(ds)} val(held-out)={len(ds_val)}", flush=True)

    def quad_feat(h, tau, batch):
        ar = torch.arange(h.shape[0], device=device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        return torch.cat([h[ar, qb], h[ar, qs[..., 0]],
                          h[ar, qs[..., 1]], tau], dim=-1)

    def metrics(batch):
        pos = batch["pos"]
        feats = build_geom_feats(pos, batch["bond_idx"],
                                 batch["line_shared"], batch["bond_mask"])
        tau = batch["tau_cs"]
        h = model.encode(feats, tau, batch)
        logits = head(quad_feat(h, tau, batch))
        # DFT basin 标签
        td = tau_add(tau, batch["dtau_target"]); cd, sd = td[..., 0], td[..., 1]
        lab_d = basin_label(cd, sd)
        lab_r = basin_label(tau[..., 0], tau[..., 1])
        qm = batch["quad_mask"].bool()
        pred = logits.argmax(-1)
        acc = (pred[qm] == lab_d[qm]).float().mean().item()
        stay = (lab_r[qm] == lab_d[qm]).float().mean().item()
        cnt = torch.bincount(lab_d[qm], minlength=3).float()
        prior = (cnt.max() / cnt.sum()).item()
        return acc, stay, prior, cnt / cnt.sum()

    # 先验 + RDKit stay 基线（一个 batch 估）
    model.eval(); head.eval()
    with torch.no_grad():
        _, stay0, prior0, dist0 = metrics(val_batch)
    print(f"[basin] DFT分布 anti/g+/g-={dist0.cpu().numpy().round(3)} "
          f"先验(多数类)={prior0:.3f} RDKit原样stay={stay0:.3f}", flush=True)

    t0 = time.time()
    model.train(); head.train()
    it = iter(loader)
    for s in range(args.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        pos = batch["pos"]
        feats = build_geom_feats(pos, batch["bond_idx"],
                                 batch["line_shared"], batch["bond_mask"])
        tau = batch["tau_cs"]
        h = model.encode(feats, tau, batch)
        logits = head(quad_feat(h, tau, batch))
        td = tau_add(tau, batch["dtau_target"]); cd, sd = td[..., 0], td[..., 1]
        lab = basin_label(cd, sd)
        qm = batch["quad_mask"].bool()
        loss = F.cross_entropy(logits[qm], lab[qm])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (s + 1) % 1000 == 0:
            model.eval(); head.eval()
            with torch.no_grad():
                acc, stay, prior, _ = metrics(val_batch)
            print(f"[basin] step={s+1} loss={loss.item():.3f} "
                  f"val_acc={acc:.3f} (先验{prior:.3f} stay{stay:.3f}) "
                  f"({time.time()-t0:.0f}s)", flush=True)
            model.train(); head.train()
    print(f"[basin] FINAL val_acc={acc:.3f} vs 先验{prior:.3f} "
          f"RDKit-stay{stay:.3f} → "
          f"{'有系统信号可学' if acc > prior + 0.05 else '接近不可预测'}", flush=True)


if __name__ == "__main__":
    main()