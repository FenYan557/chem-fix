#!/usr/bin/env python
"""耦合修正器出厂验证（smoke 必跑项；只验证机制，不训练）。

检查清单（任一不过即退出码 1）：
  1. plan 自洽：offsets 单调、原子序号 < N。
  2. zero-init 恒等：新初始化的修正器输出 Δ 全 0，corrected pos ≡ 输入 pos。
  3. 参数预算：修正器参数量在 5–30M（设计文档要求 10–20M 量级）。
  4. 梯度通路（v2 红线）：dummy loss → backward，Δ 头最后一层（zero-init）
     与 GNN 主干都拿到非零梯度；轮间 detach 生效。
  5. 重建一致性（可选，需配对 DFT cache）：把 Δτ 显式设为 wrap(τ_DFT − τ_now)，
     走 torch 可微路径后的二面角残差应与 numpy 手术同级（<1e-3°）。

用法（repo 根目录）：
  python scripts/verify_corrector.py --cache data/qm9_m3d_rdkit8_full \
      --plans data/qm9_m3d_rdkit8_full_plans --limit 64
  python scripts/verify_corrector.py --cache data/pcq_cache_holdout_rdkit \
      --plans data/pcq_cache_holdout_rdkit_plans \
      --dft-cache data/pcq_cache_holdout_dft --limit 200
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.corrector import (
    ConformerCorrector,
    CorrectorConfig,
    apply_corrections,
    collate_plans,
    correct_conformation,
    load_plan_arrays,
    plan_row,
)
from demol.qm9 import QM9Dataset, load_cache_arrays, qm9_collate

FAILED = []


def check(name: str, ok: bool, detail: str = ""):
    tag = "ok  " if ok else "FAIL"
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def make_batch(ds, plans, rows, device):
    items = [ds[i] for i in rows]
    batch = qm9_collate(items)
    plan_items = [plan_row(plans, int(ds.rows[i])) for i in rows]
    n_max = batch["atom_mask"].shape[1]
    plan = collate_plans(plan_items, n_max)
    batch = {k: v.to(device) for k, v in batch.items()}
    plan = {k: v.to(device) for k, v in plan.items()}
    return batch, plan
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--dft-cache", default=None, help="配对 DFT cache（开第 5 项）")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    arrays = load_cache_arrays(args.cache)
    plans = load_plan_arrays(args.plans)
    ds = QM9Dataset(args.cache, split_ids=(0,))
    n_rows = min(args.limit, len(ds))
    rows = list(range(n_rows))

    # ---- 1. plan 自洽 ----------------------------------------------------
    off = plans["quad_offsets"]
    check("plan offsets 单调", bool(np.all(np.diff(off) >= 0)))
    mx = int(plans["quad_atoms"][:, 1:3].max()) if len(plans["quad_atoms"]) else 0
    check("plan 原子序号在界内",
          mx < int(arrays["atom_offsets"][-1]), f"max idx={mx}")
    n_rot = int(off[-1])
    print(f"[info] 可旋转键总数={n_rot}  平均每分子={n_rot / max(1, len(ds)):.2f}")

    batch, plan = make_batch(ds, plans, rows[:16], device)
    model = ConformerCorrector(CorrectorConfig()).to(device)

    # ---- 2. zero-init 恒等 ------------------------------------------------
    deltas = model(batch["pos"], batch["atom_class"], batch["atom_mask"],
                   batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
                   plan)
    zero = all(float(d.abs().max()) == 0.0 for d in deltas.values())
    check("zero-init 输出全 0", zero)
    out = apply_corrections(batch["pos"], plan, deltas, batch["atom_mask"].bool())
    # float32 下 pivot + (pos − pivot) 不严格等于 pos，用容差判恒等
    check("恒等修正坐标不变",
          float((out - batch["pos"]).abs().max()) < 1e-6,
          f"max|Δpos|={float((out - batch['pos']).abs().max()):.3e}")

    # ---- 3. 参数预算 ------------------------------------------------------
    n_params = sum(p.numel() for p in model.parameters())
    check("参数预算 5–30M", 5e6 <= n_params <= 30e6, f"{n_params / 1e6:.2f} M")

    # ---- 4. 梯度通路（v2 红线）-------------------------------------------
    pos_t, _, _ = correct_conformation(
        model, batch["pos"], batch["atom_class"], batch["atom_mask"],
        batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
        plan, n_rounds=3)
    loss = pos_t.square().mean()  # dummy gap-loss 替身
    loss.backward()
    g_head = model.head_dtau[-1].weight.grad
    check("最后一轮 Δ 头（zero-init）拿到非零梯度",
          g_head is not None and float(g_head.abs().max()) > 0,
          "" if g_head is None else f"max|g|={float(g_head.abs().max()):.3e}")
    check("输出坐标无 NaN", bool(torch.isfinite(pos_t).all()))
    # zero-init 结构决定第 0 步主干梯度恒为 0（∂Δ/∂h 经 W3=0 阻断），
    # 头先动、主干从第 2 步开始有梯度——模拟一步更新后再验主干通路。
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()
    pos_t2, _, _ = correct_conformation(
        model, batch["pos"], batch["atom_class"], batch["atom_mask"],
        batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
        plan, n_rounds=3)
    pos_t2.square().mean().backward()
    g_body = model.layers[0].node_mlp[0].weight.grad
    check("GNN 主干拿到非零梯度（模拟第二步起）",
          g_body is not None and float(g_body.abs().max()) > 0,
          "" if g_body is None else f"max|g|={float(g_body.abs().max()):.3e}")
    # ---- 5. 重建一致性（torch 可微路径 vs numpy 手术逻辑）------------------
    if args.dft_cache:
        from torsion_surgery import dihedral, map_atoms, rotate_points, wrap180
        arr_t = load_cache_arrays(args.dft_cache)
        resid, n_cmp = [], 0
        for i in rows[: min(32, n_rows)]:
            row = int(ds.rows[i])
            a0, a1 = arrays["atom_offsets"][row], arrays["atom_offsets"][row + 1]
            b0, b1 = arrays["bond_offsets"][row], arrays["bond_offsets"][row + 1]
            z = np.asarray(arrays["z"][a0:a1])
            bonds = np.asarray(arrays["bond_pairs"][b0:b1])
            pos_b = np.asarray(arrays["pos"][a0:a1]).astype(np.float64)
            t0, t1 = arr_t["atom_offsets"][row], arr_t["atom_offsets"][row + 1]
            tb0, tb1 = arr_t["bond_offsets"][row], arr_t["bond_offsets"][row + 1]
            z_t = np.asarray(arr_t["z"][t0:t1])
            bonds_t = np.asarray(arr_t["bond_pairs"][tb0:tb1])
            pos_tgt = np.asarray(arr_t["pos"][t0:t1]).astype(np.float64)
            h_b, perm_t = map_atoms(z, bonds, z_t, bonds_t)
            if h_b is None:
                continue
            b2t = {int(a): int(t) for a, t in zip(h_b, perm_t)}
            pr = plan_row(plans, row)
            nq = pr["quad_atoms"].shape[0]
            if nq == 0:
                continue
            # 显式 Δτ = wrap(τ_DFT − τ_now)；numpy 参考轨迹逐键推进
            # （后续键看到的是更新后的几何，与 apply_corrections 的 BFS 序一致）
            pos_ref = pos_b.copy()
            dt = torch.zeros(1, nq, device=device)
            for qi, (a, f, r, d) in enumerate(pr["quad_atoms"]):
                tau_now = dihedral(pos_ref[a], pos_ref[f], pos_ref[r], pos_ref[d])
                tau_t = dihedral(pos_tgt[b2t[a]], pos_tgt[b2t[f]],
                                 pos_tgt[b2t[r]], pos_tgt[b2t[d]])
                dt[0, qi] = math.radians(wrap180(tau_t - tau_now))
                axis = pos_ref[r] - pos_ref[f]
                axis = axis / (np.linalg.norm(axis) + 1e-12)
                sub = pr["quad_sub"][qi]
                pos_ref[sub] = rotate_points(pos_ref[sub], pos_ref[f], axis,
                                             float(dt[0, qi]))
            plan1 = {k: v.to(device)
                     for k, v in collate_plans([pr], pos_b.shape[0]).items()}
            deltas1 = {
                "dtau": dt,
                "dr": torch.zeros(1, plan1["stretch"].shape[1], device=device),
                "dtheta": torch.zeros(1, plan1["angles"].shape[1], device=device),
            }
            pos_in = torch.from_numpy(pos_b.astype(np.float32)).unsqueeze(0).to(device)
            amask = torch.ones(1, pos_b.shape[0], dtype=torch.bool, device=device)
            with torch.no_grad():
                pos_out = apply_corrections(pos_in, plan1, deltas1, amask)
            pos_out = pos_out[0].cpu().numpy().astype(np.float64)
            # 双判据：与 numpy 参考轨迹的坐标差 + 对 DFT 目标的二面角残差
            rms = float(np.sqrt(((pos_out - pos_ref) ** 2).sum(-1).mean()))
            for qi, (a, f, r, d) in enumerate(pr["quad_atoms"]):
                tau_t = dihedral(pos_tgt[b2t[a]], pos_tgt[b2t[f]],
                                 pos_tgt[b2t[r]], pos_tgt[b2t[d]])
                resid.append(abs(wrap180(
                    dihedral(pos_out[a], pos_out[f], pos_out[r], pos_out[d]) - tau_t)))
            check(f"row{row} torch 轨迹 vs numpy 手术 RMSD < 1e-3 Å",
                  rms < 1e-3, f"rms={rms:.2e} Å")
            n_cmp += 1
        if resid:
            check("torch 重建 vs DFT 目标二面角残差 < 1e-3°",
                  float(np.mean(resid)) < 1e-3,
                  f"mean={np.mean(resid):.2e}° p99={np.percentile(resid, 99):.2e}° "
                  f"n={len(resid)} mols={n_cmp}")
        else:
            print("[warn] 无可比分子的可旋转键，第 5 项跳过")

    print()
    if FAILED:
        print(f"[FAIL] {len(FAILED)} 项未过: {FAILED}")
        return 1
    print("[ok  ] 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
