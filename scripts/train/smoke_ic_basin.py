#!/usr/bin/env python
"""内坐标注入 + 盆地双头 本机冒烟（无服务器/无 cache 依赖，CPU 可跑）。

rdkit 现场构象 -> featurize_from_geometry -> 手术计划（含合成盆地标签）
-> DeMol 小模型（basin 头 + 键内坐标注入 + 距离 clamp）-> UnifiedTrainer。

检查项（任一不过退出码 1）：
  1. 内坐标特征形状/掩码（icfeat 键级+原子级）；
  2. zero-init 恒等：basin 头起步 dtau≡0、坐标不动；
  3. ST-Gumbel 硬前向：手动偏置方向头 -> argmax 跳到指定盆地（非均值）；
  4. 梯度通路：方向/幅度头末层、键 IC 投影、骨干嵌入均有梯度；
  5. UnifiedTrainer 2 步：loss 有限，clash/r0/逐成分记账在 parts 里；
  6. 合成标签监督：方向 CE + 幅度 L1 生效（geom 项有限且 >0）。
"""
from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol import chem
from demol.corrector import batch_torsion_cossin, check_plan_order, collate_plans
from demol.features import featurize_from_geometry
from demol.geomhead import (
    PLANE_SPSP,
    basin_delta_true,
    default_centers,
    nearest_basin,
    valid_class_mask,
)
from demol.icfeat import ATOM_IC_WIDTH, BOND_IC_WIDTH, atom_ic_features, bond_ic_features
from demol.losses import LossConfig
from demol.model import DeMol, DeMolConfig
from demol.qm9 import qm9_collate
from demol.trainer import TrainConfig, set_seed
from demol.unified import UnifiedTrainer, refine_forward

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def _molecule(smiles: str, seed: int):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    AllChem.EmbedMolecule(mol, ps)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    pos = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
          conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
        dtype=np.float32)
    return z, pos


def _item(smiles: str, seed: int, targets: np.ndarray) -> dict:
    z, pos = _molecule(smiles, seed)
    f = featurize_from_geometry(pos, z)
    adj = chem.adjacency_from_pairs(f.bond_pairs, len(z))
    return {
        "n": len(z), "m": len(f.bond_pairs), "z": f.atomic_numbers,
        "atom_class": f.atom_class, "atom_fields": f.atom_fields,
        "pos": f.pos, "bond_pairs": f.bond_pairs,
        "bond_fields": f.bond_fields, "bond_class": f.bond_class,
        "spd": f.spd,
        "spd_line": chem.shortest_path_distances(chem.line_graph_adjacency(f.bond_pairs)),
        "line_shared": chem.shared_atom_matrix(f.bond_pairs),
        "targets": targets,
    }


def _plan_with_labels(item: dict, pos_dft: np.ndarray) -> dict:
    """手术计划 + 合成 v2 标签（'DFT' = 扰动构象；自同构消歧离线版未跑，
    冒烟用单锚 argmin 版：等价锚集合 = 同元素同键型邻居）。"""
    sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "data"))
    from build_surgery_plans import build_mol_plan

    z, bp = item["z"], item["bond_pairs"]
    bf = item["bond_fields"]
    plan = build_mol_plan(z, bp, bf[:, 0], bf[:, 2])
    n = int(item["n"])
    plan["n"] = n
    # build_mol_plan 的 *_sub 是展平的一维；collate_plans 期望 (count, n)
    for stem in ("quad", "stretch", "angle"):
        plan[f"{stem}_sub"] = np.asarray(plan[f"{stem}_sub"]).reshape(-1, n)
    quads = plan["quad_atoms"].astype(np.int64).reshape(-1, 4)
    q = quads.shape[0]
    pos_t = torch.from_numpy(item["pos"].astype(np.float32)).unsqueeze(0)
    dft_t = torch.from_numpy(pos_dft.astype(np.float32)).unsqueeze(0)
    quads_t = torch.from_numpy(quads).unsqueeze(0)
    qmask = torch.ones(1, q, dtype=torch.bool)
    cos_i, sin_i = batch_torsion_cossin(pos_t, quads_t)
    cos_d, sin_d = batch_torsion_cossin(dft_t, quads_t)
    pt = torch.full((1, q), PLANE_SPSP, dtype=torch.long)
    centers = default_centers(pt, None, 3)
    valid = valid_class_mask(pt, 3)
    basin = nearest_basin(cos_d, sin_d, centers, valid)[0].numpy()
    delta = basin_delta_true(cos_d, sin_d, centers,
                             torch.from_numpy(basin).unsqueeze(0))[0].numpy()
    plan["quad_type"] = np.full(q, PLANE_SPSP, dtype=np.int64)
    plan["quad_basin"] = basin.astype(np.int64)
    plan["quad_delta"] = delta.astype(np.float32)
    plan["quad_ring"] = np.zeros(q, dtype=np.int64)
    plan["quad_depth"] = np.arange(q, dtype=np.int64)
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out-dir", default="runs/smoke_ic_basin")
    args = ap.parse_args(argv)

    set_seed(0)
    device = "cpu"
    # 丁烷 + 丙醇：可旋转键 + 不同局部环境
    items = [
        _item("CCCC", 7, np.array([5.0] * 12, dtype=np.float32)),
        _item("CCCO", 13, np.array([6.0] * 12, dtype=np.float32)),
    ]
    pos_dfts = []
    for it in items:
        rng = np.random.default_rng(0)
        pos_dfts.append(it["pos"] + rng.normal(0, 0.05, it["pos"].shape).astype(np.float32))

    batch = qm9_collate(items)
    n_max = int(batch["atom_mask"].shape[1])
    # 分子原子数不同（丁烷 14 / 丙醇 12）：pos_dft pad 到批内最大
    pos_dfts = [np.pad(p, ((0, n_max - len(p)), (0, 0))).astype(np.float32)
                for p in pos_dfts]
    pos_dft_t = torch.from_numpy(np.stack(pos_dfts)).float()
    plan_items = [_plan_with_labels(it, dft) for it, dft in zip(items, pos_dfts)]
    plan = collate_plans(plan_items, n_max)
    batch = {k: v.to(device) for k, v in batch.items()}
    plan = {k: v.to(device) for k, v in plan.items()}

    # ---- 1. 内坐标特征 ----
    icb = bond_ic_features(batch["pos"], batch["bond_idx"], batch["bond_mask"],
                           plan["quads"], plan["quad_mask"], n_rbf=16)
    ica = atom_ic_features(batch["pos"], batch["bond_idx"], batch["bond_mask"],
                           batch["atom_mask"], plan["quads"], plan["quad_mask"],
                           n_rbf=16)
    check("icfeat 键级形状", icb.shape == (2, batch["bond_idx"].shape[1], BOND_IC_WIDTH(16)),
          f"{tuple(icb.shape)}")
    check("icfeat 原子级形状", ica.shape == (2, batch["atom_mask"].shape[1], ATOM_IC_WIDTH(16)),
          f"{tuple(ica.shape)}")
    check("icfeat padding 位为 0",
          float(icb[~batch["bond_mask"].bool()].abs().max()) == 0.0
          and float(ica[~batch["atom_mask"].bool()].abs().max()) == 0.0)
    has_tau = float(icb[..., 19:21].abs().sum()) > 0.0
    check("icfeat τ 通道非零（有 quad 的键）", has_tau)

    cfg = DeMolConfig(
        n_layers=2, d_atom=64, d_bond=64, n_heads=4, n_kernels=16, ffn_mult=1,
        refine_head=True, refine_head_type="basin", refine_hidden=64,
        bond_ic_feats=True, bond_ic_n_rbf=16,
        min_pair_dist=0.8, tors_dual_channel=True,
        refine_delta_cond=True,
    )
    model = DeMol(cfg).to(device)

    # ---- 2. zero-init 恒等 ----
    b0 = {k: v for k, v in batch.items()}
    out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
        model, b0, plan, 2, delta_cond=True)
    dtau_max = max(float(d.abs().max()) for d in dtau_rounds)
    drift = float((pos_rounds[-1] - batch["pos"].float()).abs().max())
    check("basin 头 zero-init dtau==0", dtau_max < 1e-6, f"max={dtau_max:.2e}")
    check("zero-init 坐标恒等", drift < 1e-5, f"drift={drift:.2e}")
    check("Φ_tors 双通道模块已建", hasattr(model, "basis_tors_sin"))

    # ---- 3. ST-Gumbel 硬前向：偏置方向头 -> 硬跳盆地（非概率加权均值）----
    with torch.no_grad():
        model.refine_basin.dir_head[-1].bias.copy_(
            torch.tensor([0.0, 0.0, 5.0, 0.0]))  # 强制 2 号 = gauche+（SPSP）
    out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
        model, b0, plan, 1, delta_cond=False)
    hard_cls = head_rounds[0]["refine_cls"]
    check("ST 硬前向 = argmax 盆地（全 2 = gauche+）",
          bool((hard_cls[plan["quad_mask"]] == 2).all()),
          f"cls={hard_cls[plan['quad_mask']].unique().tolist()}")
    # 恢复 zero-init
    with torch.no_grad():
        model.refine_basin.dir_head[-1].bias.zero_()

    # ---- 4. 梯度通路 ----
    model.zero_grad(set_to_none=True)
    out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
        model, b0, plan, 2, delta_cond=True, gumbel_tau=1.0)
    loss = out["prop"].square().mean() + sum(
        h["refine_delta_applied"].square().mean() for h in head_rounds)
    loss.backward()
    g_dir = model.refine_basin.dir_head[-1].weight.grad
    g_mag = model.refine_basin.mag_head[-1].weight.grad
    g_ic = model.bond_ic_proj.weight.grad
    g_emb = model.atom_emb[0].weight.grad
    check("方向头末层梯度非零", g_dir is not None and float(g_dir.abs().sum()) > 0)
    check("幅度头末层梯度非零", g_mag is not None and float(g_mag.abs().sum()) > 0)
    check("键 IC 投影梯度非零", g_ic is not None and float(g_ic.abs().sum()) > 0)
    check("骨干嵌入梯度非零", g_emb is not None and float(g_emb.abs().sum()) > 0)
    # ---- 5/6. UnifiedTrainer 两步 ----
    train_cfg = TrainConfig(
        total_steps=args.steps, batch_size=2, accum_steps=1, lr=1e-3,
        warmup_steps=1, amp="none", ema_decay=0.0, mask_ratio=0.15,
        coord_noise=0.1, eval_every=2, save_every=2, log_every=1,
        num_workers=0, early_stop_patience=0, out_dir=args.out_dir,
    )
    trainer = UnifiedTrainer(
        model, train_cfg, LossConfig(target_indices=(4,), target_weights=(1.0,)),
        n_rounds=2, delta_cond=True,
        gumbel_tau0=1.0, gumbel_tau1=0.5, w_clash=0.05, r0_calib_w=0.1,
        device=device,
    )
    # 直接手动跑 train_step（cycling_loader 需要真实 DataLoader）
    parts_all = []
    for _ in range(args.steps):
        sbatch = {**{k: v for k, v in batch.items()},
                  "plan": plan, "pos_dft": pos_dft_t}
        parts = trainer.train_step(sbatch)
        parts_all.append(parts)
        check("step loss 有限", np.isfinite(parts["total"]),
              f"total={parts['total']:.4f}")
    last = parts_all[-1]
    check("clash 记账在 parts", "clash" in last, f"clash={last.get('clash')}")
    check("r0 校准头记账在 parts", "r0_prop" in last, f"r0={last.get('r0_prop')}")
    check("方向置信度记账", "dir_conf" in last, f"conf={last.get('dir_conf')}")
    check("逐成分面角误差记账",
          any(k.startswith("tau_err_deg_") for k in last),
          str([k for k in last if k.startswith("tau_err")]))
    check("合成标签几何监督生效（geom>0）",
          last.get("geom", 0.0) > 0.0, f"geom={last.get('geom')}")

    # ---- 计划序校验 ----
    check("手术计划 containment 序合法", check_plan_order(plan))

    print()
    if FAILS:
        print(f"[smoke] {len(FAILS)} 项失败: {FAILS}", flush=True)
        return 1
    print("[smoke] all green", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
