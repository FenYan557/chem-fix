#!/usr/bin/env python
"""GotenNet 轨道 B（闭环修正栈）冒烟。需 torch_geometric；本机没有则
跳过（rc=0，打印 SKIP）。z 服务器 demol venv 有 pyg 2.8.1 + torch 2.9.1。

合成数据与手术计划复用 smoke_ic_basin 的 helper（rdkit 丁烷+丙醇、
合成盆地标签），小批、双卡空闲时跑 GPU 0，几分钟内结束。

检查项（任一不过退出码 1）：
  1. vendor 导入 + ic_proj 挂载（fork 增量）；
  2. tiny GotenNet（d=64, 2 层, n_ic_feats=23）闭环 R=2 前向；
  3. zero-init 恒等：ic_proj/修正头 zero-init ⇒ dtau≡0、坐标 drift≈0；
  4. ST 硬前向：偏置方向头 -> argmax 跳 2 号盆（gauche+）；
  5. 梯度通路：dir/mag 末层、x_inv、ic_proj、prop_head、骨干嵌入；
  6. r0_only 对照臂：未修正构象直读 prop 形状正确；
  7. --with-warmstart：HF QM9 官方 ckpt 下载 + strict=False 加载冒烟。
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

from demol.corrector import check_plan_order, collate_plans
from demol.geomhead import PLANE_SPSP
from demol.gotenet_track import (
    GotenTrack,
    GotenTrackConfig,
    _import_gotennet,
    build_goten_track,
    vendor_importable,
)
from demol.icfeat import ATOM_IC_WIDTH
from demol.qm9 import qm9_collate
from demol.trainer import set_seed

sys.path.insert(0, _HERE)
from smoke_ic_basin import _item, _plan_with_labels  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def _synthetic_batch(device):
    items = [
        _item("CCCC", 7, np.array([5.0] * 12, dtype=np.float32)),
        _item("CCCO", 13, np.array([6.0] * 12, dtype=np.float32)),
    ]
    pos_dfts = []
    for it in items:
        rng = np.random.default_rng(0)
        pos_dfts.append(
            it["pos"] + rng.normal(0, 0.05, it["pos"].shape).astype(np.float32))
    batch = qm9_collate(items)
    n_max = int(batch["atom_mask"].shape[1])
    pos_dfts = [np.pad(p, ((0, n_max - len(p)), (0, 0))).astype(np.float32)
                for p in pos_dfts]
    plan_items = [_plan_with_labels(it, dft) for it, dft in zip(items, pos_dfts)]
    plan = collate_plans(plan_items, n_max)
    batch = {k: v.to(device) for k, v in batch.items()}
    plan = {k: v.to(device) for k, v in plan.items()}
    return batch, plan, pos_dfts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--with-warmstart", action="store_true",
                    help="HF QM9 官方权重下载 + strict=False 加载冒烟（需外网）")
    args = ap.parse_args(argv)

    if not vendor_importable():
        print("[SKIP] torch_geometric 不可用（本机预期），轨道 B 冒烟仅在服务器跑")
        return 0

    set_seed(0)
    device = args.device
    Distance, GotenNetWrapper = _import_gotennet()

    n_ic = ATOM_IC_WIDTH(16)
    backbone = GotenNetWrapper(
        n_atom_basis=64, n_interactions=2, n_ic_feats=n_ic,
        max_num_neighbors=16)
    check("ic_proj 已挂载（fork 增量）",
          getattr(backbone, "n_ic_feats", 0) == n_ic
          and hasattr(backbone, "ic_proj"))
    cfg = GotenTrackConfig(head_hidden=64, n_classes=3)
    track = GotenTrack(backbone, cfg).to(device)

    batch, plan, _ = _synthetic_batch(device)

    # ---- 2/3. zero-init 恒等闭环 ----
    out = track(batch, plan, n_rounds=args.rounds)
    dtau_max = max((float(d.abs().max()) for d in out["dtau_rounds"]),
                   default=0.0)
    drift = float((out["pos_final"] - batch["pos"]).abs().max())
    check("zero-init dtau==0", dtau_max < 1e-6, f"max={dtau_max:.2e}")
    check("zero-init 坐标恒等", drift < 1e-5, f"drift={drift:.2e}")
    check("prop 形状 (B,n_targets)",
          tuple(out["prop"].shape) == (2, cfg.n_targets),
          f"{tuple(out['prop'].shape)}")

    # ---- 4. ST 硬前向 ----
    with torch.no_grad():
        track.head.dir_head[-1].bias.copy_(
            torch.tensor([0.0, 0.0, 5.0, 0.0], device=device))
    out = track(batch, plan, n_rounds=1)
    qm = plan["quad_mask"].bool()
    cls = out["refine_cls"]
    check("ST 硬前向 = argmax 跳盆（全 2 = gauche+）",
          bool((cls[qm] == 2).all()), f"cls={cls[qm].unique().tolist()}")
    with torch.no_grad():
        track.head.dir_head[-1].bias.zero_()
        track.head.dir_head[-1].bias[0] = 0.1

    # ---- 5. 梯度通路（ST tau=1.0）----
    track.zero_grad(set_to_none=True)
    out = track(batch, plan, n_rounds=args.rounds, gumbel_tau=1.0)
    loss = out["prop"].square().mean() + sum(
        h["refine_delta_applied"].square().mean()
        for h in out["head_rounds"])
    loss.backward()
    probes = {
        "方向头末层": track.head.dir_head[-1].weight,
        "幅度头末层": track.head.mag_head[-1].weight,
        "x_inv 末层": track.x_inv[-1].weight,
        "ic_proj 末层": track.backbone.ic_proj[-1].weight,
        "性质头末层": track.prop_head[-1].weight,
        "骨干嵌入": track.backbone.A_na.weight,
    }
    for name, p in probes.items():
        g = p.grad
        check(f"{name} 梯度非零",
              g is not None and float(g.abs().sum()) > 0,
              f"{'none' if g is None else f'{float(g.abs().sum()):.2e}'}")

    # ---- 6. r0_only 对照臂 ----
    with torch.no_grad():
        out0 = track(batch, plan, n_rounds=args.rounds, r0_only=True)
    check("r0_only 无修正轮", len(out0["dtau_rounds"]) == 0)
    check("r0_only prop 形状", tuple(out0["prop"].shape) == (2, cfg.n_targets))

    # ---- 7. warm start（可选）----
    if args.with_warmstart:
        _warmstart_smoke(device, cfg)

    print()
    if FAILS:
        print(f"[smoke] {len(FAILS)} 项失败: {FAILS}", flush=True)
        return 1
    print("[smoke] all green", flush=True)
    return 0


def _warmstart_smoke(device, cfg: GotenTrackConfig):
    """HF QM9 官方 ckpt -> load_from_checkpoint(strict=False) 冒烟。"""
    import urllib.request

    cache_dir = os.path.join(
        os.path.dirname(os.path.dirname(_HERE)), "vendor_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ckpt = os.path.join(cache_dir, "gotennet_qm9_small.ckpt")
    if not os.path.exists(ckpt):
        api = "https://huggingface.co/api/models/sarpaykent/GotenNet"
        with urllib.request.urlopen(api, timeout=30) as r:
            import json
            files = [s["rfilename"] for s in json.load(r)["siblings"]]
        ckpts = [f for f in files
                 if f.endswith(".ckpt") and f.startswith("pretrained/qm9/")]
        if not ckpts:
            check("HF 仓库有 QM9 ckpt", False, str(files[:8]))
            return
        pick = sorted(ckpts)[0]
        url = f"https://huggingface.co/sarpaykent/GotenNet/resolve/main/{pick}"
        print(f"[info] 下载 {url}", flush=True)
        urllib.request.urlretrieve(url, ckpt)
        print(f"[info] 已存 {ckpt} ({os.path.getsize(ckpt) / 1e6:.1f} MB)",
              flush=True)
    track = build_goten_track(ckpt, cfg, device=device)
    batch, plan, _ = _synthetic_batch(device)
    with torch.no_grad():
        out = track(batch, plan, n_rounds=1)
    check("warm start 闭环前向", torch.isfinite(out["prop"]).all().item())
    check("warm start ic_proj 仍 zero-init（缺键加载未动它）",
          float(track.backbone.ic_proj[-1].weight.abs().max()) == 0.0)


if __name__ == "__main__":
    raise SystemExit(main())
