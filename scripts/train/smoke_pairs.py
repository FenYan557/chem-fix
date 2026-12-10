#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pairs 管线出厂冒烟：PairsDataset + UnifiedTrainer（§7.3 纯 RDKit 协议）。

对标 smoke_unified.py，但走 pairs_to_cache 的产物（无 DFT cache）：
  1. zero-init 恒等：refine_forward 3 轮 dtau≡0、pos 不动；
  2. 梯度通路：prop->pos->Δτ 闭环 + basin 头参数梯度非零；
  3. 训练 3 步：CurriculumConfig(0,0) 纯 RDKit 输入（pos_dft 零占位 ->
     None 补丁路径），basin 几何损失有限，tau_err_deg_* 走标签重建记账；
  4. evaluate：无 DFT 坐标下 tau_err 逐成分记账不缺位；
  5. checkpoint 环回 + 续训 1 步。

用法：
  python scripts/train/smoke_pairs.py \
      --cache data/smoke_cache --plans data/smoke_plans
"""
from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        try:
            _reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass

import torch  # noqa: E402

from demol.coupled import CurriculumConfig  # noqa: E402
from demol.data import cycling_loader  # noqa: E402
from demol.losses import LossConfig  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.pairs import build_pairs_loaders  # noqa: E402
from demol.trainer import TrainConfig, set_seed  # noqa: E402
from demol.unified import UnifiedTrainer, refine_forward  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def _build_model(full=False):
    if full:
        # 生产尺寸（DeMolConfig 默认 12L/d768/d768/8H），仅显式开 basin 修正头
        cfg = DeMolConfig(refine_head=True, refine_head_type="basin",
                          refine_n_classes=3)
    else:
        cfg = DeMolConfig(
            n_layers=2, d_atom=64, d_bond=64, n_heads=4, n_kernels=16,
            ffn_mult=1, refine_head=True, refine_hidden=64,
            refine_head_type="basin", refine_n_classes=3,
        )
    return DeMol(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/smoke_cache")
    ap.add_argument("--plans", default="data/smoke_plans")
    ap.add_argument("--out-dir", default="runs/smoke_pairs")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--full", action="store_true",
                    help="生产尺寸模型（12L/d768）+ 吞吐/显存报告")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--amp", choices=("none", "bf16"), default="none")
    ap.add_argument("--detach-inter-rounds", action="store_true",
                    help="仅显存紧张环境冒烟用（生产训练保持 False，§6.5 红线）")
    args = ap.parse_args(argv)

    set_seed(0)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    datasets, loaders = build_pairs_loaders(
        args.cache, args.plans, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=0)
    print(f"[info] train={len(datasets['train'])} val={len(datasets['val'])}"
          f" batch={args.batch_size} full={args.full} amp={args.amp}",
          flush=True)
    batch0 = next(iter(loaders["train"]))

    def to_dev(b):
        out = {}
        for k, v in b.items():
            if isinstance(v, dict):
                out[k] = {kk: vv.to(device) for kk, vv in v.items()}
            else:
                out[k] = v.to(device)
        return out

    # ---- 1. zero-init 恒等 ----
    model = _build_model(args.full).to(device)
    if args.full:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[info] 生产模型参数量 {n_params/1e6:.1f}M", flush=True)
    b0 = to_dev(batch0)
    plan = b0.pop("plan")
    pos_dft = b0.pop("pos_dft")
    check("pos_dft 零占位", bool(pos_dft.abs().sum() == 0.0))
    check("plan 带 basin 标签",
          "quad_basin" in plan and bool((plan["quad_basin"] >= 1).any()))
    out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
        model, b0, plan, 3)
    dtau_max = max(float(d.detach().abs().max()) for d in dtau_rounds)
    pos_drift = float((pos_rounds[-1] - b0["pos"].float()).abs().max())
    check("zero-init dtau==0", dtau_max == 0.0, f"max={dtau_max:.2e}")
    # 容差 1e-5：A100/H100 默认 TF32 matmul，fp32 前向也有 ~1e-6 级漂移；
    # 该检查意图是"零初始化头 = 恒等映射"的功能性验证，非数值精度审计
    check("zero-init pos 恒等", pos_drift < 1e-5, f"drift={pos_drift:.2e}")
    check("basin 头 refine_logits 在位",
          bool(head_rounds) and "refine_logits" in head_rounds[-1])
    check("终态前向 prop 有限", bool(torch.isfinite(out["prop"]).all()))
    del model, out, pos_rounds, dtau_rounds, head_rounds, b0, plan
    import gc
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---- 2. 梯度通路（闭环红线 + basin 头） ----
    model = _build_model(args.full).to(device)
    b0 = to_dev(batch0)
    plan = b0.pop("plan")
    b0.pop("pos_dft")
    out, pos_rounds, _, head_rounds = refine_forward(model, b0, plan, 3)
    out["prop"].square().mean().backward()
    named = {n: p.grad for n, p in model.named_parameters()
             if "refine_basin" in n}
    any_basin_grad = any(g is not None and bool(g.abs().sum() > 0)
                         for g in named.values())
    check("prop 损失穿透闭环进 basin 头", any_basin_grad,
          f"{len(named)} 参数")
    del model, out, pos_rounds, head_rounds, b0, plan, named
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---- 3. fit 3 步（§7.3 纯 RDKit 课程） ----
    train_cfg = TrainConfig(
        total_steps=args.steps, batch_size=args.batch_size, accum_steps=1,
        lr=1e-3, warmup_steps=1, amp=args.amp, ema_decay=0.99,
        mask_ratio=0.15, coord_noise=0.1, eval_every=max(2, args.steps // 2),
        save_every=max(2, args.steps // 2), log_every=1,
        num_workers=args.num_workers, early_stop_patience=0,
        out_dir=args.out_dir,
    )
    val_ds = datasets["val"] if len(datasets["val"]) > 0 else datasets["train"]
    tiny_val = torch.utils.data.DataLoader(
        torch.utils.data.Subset(val_ds, range(min(16, len(val_ds)))),
        batch_size=8, shuffle=False,
        collate_fn=loaders["val"].collate_fn)
    loss_cfg = LossConfig(target_indices=(4,), target_weights=(1.0,))
    logs: list[str] = []
    trainer = UnifiedTrainer(
        _build_model(args.full), train_cfg, loss_cfg,
        curriculum=CurriculumConfig(label_prob=0.0, mid_prob=0.0),
        n_rounds=3, detach_inter_rounds=args.detach_inter_rounds,
        device=device,
    )
    import time as _time
    _t0 = _time.time()
    result = trainer.fit(cycling_loader(loaders["train"]), tiny_val,
                         log_fn=logs.append)
    _dt = _time.time() - _t0
    if args.full and device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"[info] 吞吐 {args.steps / _dt:.2f} step/s "
              f"({args.steps * args.batch_size / _dt:.0f} mol/s) "
              f"峰值显存 {peak:.2f} GiB", flush=True)
    check("fit 完成步数", result["steps"] == args.steps,
          f"steps={result['steps']}")
    joined = "\n".join(logs)
    check("train 日志含 geom", "geom=" in joined)
    check("train 日志含 tau_err 标签路记账", "tau_err_deg_" in joined)
    w = trainer.raw_model.refine_basin.mag_head[-1].weight
    check("basin 幅度头末层脱离零初始化", bool(w.abs().sum() > 0),
          f"|w|={float(w.abs().sum()):.2e}")

    # ---- 4. evaluate：无 DFT 坐标，tau_err 走标签重建 ----
    m = trainer.evaluate(tiny_val)
    tau_keys = [k for k in m if k.startswith("tau_err_deg_")]
    check("evaluate 协议（mae/dtau 诊断）",
          "mae" in m and len(m["dtau_deg_per_round"]) == 3,
          "dtau_deg=" + "/".join(f"{d:.3f}" for d in m["dtau_deg_per_round"]))
    check("evaluate tau_err 标签路记账", bool(tau_keys),
          ",".join(tau_keys))

    # 生产尺寸下先释放第 3 段 trainer（参数+梯度+Adam+EMA ~7GB 恒定），
    # 否则与 trainer2 双份驻留，24GB 卡必 OOM
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- 5. checkpoint 环回 ----
    ckpt = os.path.join(args.out_dir, "last.pt")
    check("last.pt 已写出", os.path.exists(ckpt))
    train_cfg2 = TrainConfig.from_dict({**train_cfg.to_dict(),
                                        "total_steps": args.steps + 1})
    trainer2 = UnifiedTrainer(
        _build_model(args.full), train_cfg2, loss_cfg,
        curriculum=CurriculumConfig(label_prob=0.0, mid_prob=0.0),
        n_rounds=3, detach_inter_rounds=args.detach_inter_rounds,
        device=device,
    )
    payload = trainer2.load_checkpoint(ckpt)
    check("resume step 一致", int(payload["step"]) == args.steps,
          f"step={payload['step']}")
    result2 = trainer2.fit(cycling_loader(loaders["train"]), None,
                           log_fn=None)
    check("续训 1 步", result2["steps"] == args.steps + 1,
          f"steps={result2['steps']}")

    if FAILS:
        print(f"[smoke] {len(FAILS)} 项失败: {FAILS}", flush=True)
        return 1
    print("[smoke] all green", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
