#!/usr/bin/env python
"""一体化管线出厂冒烟（设计见 UniMol化改造设计.md；对标耦合版 smoke 清单）。

检查项（任一不过即退出码非 0）：
  1. zero-init 恒等：新模型 refine_forward 3 轮后 dtau≡0、pos 不动（<1e-6）；
  2. 梯度通路：反向后 Δτ 头末层 / atom_emb / prop_head 梯度均非零；
  3. Δ 条件化臂：refine_delta_cond=True 时 delta_cond_proj 有梯度；
  4. 训练 3 步（UnifiedTrainer.fit）：loss 有限、dtau_deg 读出、头末层脱零；
  5. checkpoint 环回：save -> 新 trainer load -> step/权重一致，续训 1 步正常；
  6. evaluate 协议：返回 mae / coord_rmse / dtau_deg_per_round。

DDP / bf16 变体（服务器上跑，耦合启动夜的坑位复测）：
    python scripts/train/smoke_unified.py                 # 单卡 fp32
    python scripts/train/smoke_unified.py --amp bf16      # 单卡 bf16
    torchrun --nproc_per_node=4 --master_port=29574 \
        scripts/train/smoke_unified.py --amp bf16         # 4 卡 DDP bf16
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

from demol.coupled import build_coupled_loaders  # noqa: E402
from demol.data import cycling_loader  # noqa: E402
from demol.losses import LossConfig  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.trainer import TrainConfig, set_seed  # noqa: E402
from demol.unified import UnifiedTrainer, refine_forward  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def _tiny_model(delta_cond=False):
    cfg = DeMolConfig(
        n_layers=2, d_atom=64, d_bond=64, n_heads=4, n_kernels=16,
        ffn_mult=1, refine_head=True, refine_hidden=64,
        refine_delta_cond=delta_cond,
    )
    return DeMol(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/qm9_m3d_rdkit8_full")
    ap.add_argument("--dft-cache", default="data/qm9_m3d_cache")
    ap.add_argument("--plans", default="data/qm9_m3d_cache_plans")
    ap.add_argument("--out-dir", default="runs/smoke_unified")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--amp", choices=("none", "bf16"), default="none")
    args = ap.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1
    if ddp:
        import torch.distributed as dist
        from datetime import timedelta

        nccl_ok = torch.cuda.is_available() and dist.is_nccl_available()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl" if nccl_ok else "gloo",
                timeout=timedelta(minutes=10))
        if nccl_ok:
            torch.cuda.set_device(local_rank)
    set_seed(0)
    device = (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    datasets, loaders = build_coupled_loaders(
        args.cache, args.dft_cache, args.plans,
        batch_size=8, num_workers=0, seed=0, rank=rank, world_size=world_size)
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
    model = _tiny_model(delta_cond=True).to(device)
    b0 = to_dev(batch0)
    plan = b0.pop("plan")
    b0.pop("pos_dft")
    out, pos_rounds, dtau_rounds, _ = refine_forward(
        model, b0, plan, 3, delta_cond=True)
    dtau_max = max(float(d.detach().abs().max()) for d in dtau_rounds)
    pos_drift = float((pos_rounds[-1] - b0["pos"].float()).abs().max())
    check("zero-init dtau==0", dtau_max == 0.0, f"max={dtau_max:.2e}")
    check("zero-init pos 恒等", pos_drift < 1e-6, f"drift={pos_drift:.2e}")
    check("终态前向 prop 有限", bool(torch.isfinite(out["prop"]).all()))

    # ---- 2/3. 梯度通路（裸模型手动反向） ----
    from demol.corrector import batch_internal_coords
    from demol.unified import _masked_mse

    model = _tiny_model(delta_cond=True).to(device)
    b0 = to_dev(batch0)
    plan = b0.pop("plan")
    pos_dft = b0.pop("pos_dft").float()
    out, pos_rounds, dtau_rounds, _ = refine_forward(
        model, b0, plan, 3, delta_cond=True)
    with torch.no_grad():
        lab = batch_internal_coords(pos_dft, plan)
    geom = sum(
        _masked_mse(batch_internal_coords(pr, plan)["tau"], lab["tau"],
                    plan["quad_mask"])
        for pr in pos_rounds) / len(pos_rounds)
    loss = out["prop"].square().mean() + geom
    loss.backward()
    g_head = model.refine_dtau[-1].weight.grad
    g_emb = model.atom_emb[0].weight.grad
    g_prop = model.prop_head[0].weight.grad
    g_cond = model.delta_cond_proj.weight.grad
    check("dtau 头末层梯度非零", g_head is not None and bool(g_head.abs().sum() > 0))
    check("骨干嵌入梯度非零", g_emb is not None and bool(g_emb.abs().sum() > 0))
    check("prop_head 梯度非零", g_prop is not None and bool(g_prop.abs().sum() > 0))
    check("delta_cond 投影梯度非零",
          g_cond is not None and bool(g_cond.abs().sum() > 0))
    # prop->pos->dtau 穿透（闭环红线）：prop 损失单独反向，头末层须有梯度。
    # 注意 zero-init 下头第一层第一轮必然无梯度（dout/dw1 ∝ 末层权重=0，
    # 结构使然，第 2 步起非零），所以闭环检查读末层而非第一层。
    model.zero_grad(set_to_none=True)
    out, pos_rounds, _, _ = refine_forward(model, b0, plan, 3, delta_cond=True)
    out["prop"].square().mean().backward()
    g_last = model.refine_dtau[-1].weight.grad
    check("prop 损失穿透 pos 直达 dtau 头末层（闭环）",
          g_last is not None and bool(g_last.abs().sum() > 0))

    # ---- 4/5/6. fit / checkpoint 环回 / evaluate ----
    train_cfg = TrainConfig(
        total_steps=args.steps, batch_size=8, accum_steps=1, lr=1e-3,
        warmup_steps=1, amp=args.amp, ema_decay=0.99, mask_ratio=0.15,
        coord_noise=0.1, eval_every=2, save_every=2, log_every=1,
        num_workers=0, early_stop_patience=0, out_dir=args.out_dir,
    )
    tiny_val = torch.utils.data.DataLoader(
        torch.utils.data.Subset(datasets["val"], range(16)),
        batch_size=8, shuffle=False,
        collate_fn=loaders["val"].collate_fn)
    loss_cfg = LossConfig(target_indices=(4,), target_weights=(1.0,))
    trainer = UnifiedTrainer(
        _tiny_model(delta_cond=True), train_cfg, loss_cfg,
        n_rounds=3, delta_cond=True,
        device=device, ddp=ddp, rank=rank, local_rank=local_rank,
        world_size=world_size,
    )
    result = trainer.fit(cycling_loader(loaders["train"]), tiny_val,
                         log_fn=print if is_main else None)
    check("fit 完成步数", result["steps"] == args.steps,
          f"steps={result['steps']}")
    w = trainer.raw_model.refine_dtau[-1].weight
    check("训练后 dtau 头末层脱离零初始化", bool(w.abs().sum() > 0),
          f"|w|={float(w.abs().sum()):.2e}")
    m = trainer.evaluate(tiny_val)
    check("evaluate 协议（mae/dtau 诊断）",
          "mae" in m and len(m["dtau_deg_per_round"]) == 3,
          "dtau_deg=" + "/".join(f"{d:.3f}" for d in m["dtau_deg_per_round"]))

    ckpt = os.path.join(args.out_dir, "last.pt")
    if is_main:
        check("last.pt 已写出", os.path.exists(ckpt))
    if ddp:
        import torch.distributed as dist
        dist.barrier()
    train_cfg2 = TrainConfig.from_dict({**train_cfg.to_dict(),
                                        "total_steps": args.steps + 1})
    trainer2 = UnifiedTrainer(
        _tiny_model(delta_cond=True), train_cfg2, loss_cfg,
        n_rounds=3, delta_cond=True,
        device=device, ddp=ddp, rank=rank, local_rank=local_rank,
        world_size=world_size,
    )
    payload = trainer2.load_checkpoint(ckpt)
    check("resume step 一致", int(payload["step"]) == args.steps,
          f"step={payload['step']}")
    w0 = trainer.raw_model.refine_dtau[0].weight.detach().cpu()
    w1 = trainer2.raw_model.refine_dtau[0].weight.detach().cpu()
    check("resume 权重一致", bool(torch.allclose(w0, w1)))
    result2 = trainer2.fit(cycling_loader(loaders["train"]), None,
                           log_fn=print if is_main else None)
    check("续训 1 步", result2["steps"] == args.steps + 1,
          f"steps={result2['steps']}")

    if ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        if FAILS:
            print(f"[smoke] {len(FAILS)} 项失败: {FAILS}", flush=True)
            return 1
        print("[smoke] all green", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
