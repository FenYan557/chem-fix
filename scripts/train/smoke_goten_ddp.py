# -*- coding: utf-8 -*-
"""Track B（GotenTrack）DDP + bf16 冒烟（torchrun 启动）。

检查：
  1. DDP 初始化 + DistributedSampler（build_pairs_loaders rank/world 路径）
  2. bf16 autocast 下闭环 R=2 前向，prop MSE + basin CE 反传，损失有限
  3. zero-init 恒等（dtau≡0）
  4. 梯度同步：optimizer.step 后各 rank 参数逐位一致
  5. 双头/x_inv/ic_proj/骨干嵌入梯度非零

用法：
  torchrun --nproc_per_node=2 --master_port=29574 \
    scripts/train/smoke_goten_ddp.py --steps 5 --batch-size 16
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_pairs_cache")
    ap.add_argument("--plans", default="data/pcq_pairs_plans")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    import torch.distributed as dist
    from datetime import timedelta
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl", timeout=timedelta(minutes=10))
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() \
        else torch.device("cpu")

    from demol.pairs import build_pairs_loaders
    from demol.gotenet_track import (
        GotenTrack, GotenTrackConfig, _fresh_backbone)
    from demol.icfeat import ATOM_IC_WIDTH

    datasets, loaders = build_pairs_loaders(
        args.cache, args.plans, batch_size=args.batch_size,
        num_workers=2, rank=rank, world_size=world)
    if rank == 0:
        print(f"[info] world={world} train={len(datasets['train'])} "
              f"batch/rank={args.batch_size}", flush=True)

    torch.manual_seed(42)          # 各 rank 同种子 => 同初始化
    backbone = _fresh_backbone(n_atom_basis=128, n_interactions=3,
                               n_ic_feats=ATOM_IC_WIDTH(16))
    track = GotenTrack(backbone, GotenTrackConfig(
        head_hidden=128, n_classes=3)).to(device)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel
        track = DistributedDataParallel(track, device_ids=[local_rank])
    raw = track.module if ddp else track
    opt = torch.optim.AdamW(track.parameters(), lr=1e-4)

    it = iter(loaders["train"])
    losses = []
    for step in range(args.steps):
        batch = next(it)
        plan = batch["plan"]
        batch = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v
                 for k, v in batch.items()}
        plan = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v
                for k, v in plan.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            out = track(batch, plan, n_rounds=2)
        prop = out["prop"].float()
        tgt = batch["targets"][:, 4:5].float() / 1000.0   # gap meV->eV
        loss_prop = F.mse_loss(prop, torch.nan_to_num(tgt))
        logits = out["refine_logits"].float()             # (B,Q,C+1)
        basin = plan["quad_basin"].long()                 # -1=无标签
        qm = plan["quad_mask"].bool() & (basin > 0)
        if qm.any():
            loss_basin = F.cross_entropy(
                logits[qm], basin[qm].clamp(max=logits.shape[-1] - 1))
        else:
            loss_basin = prop.sum() * 0.0
        loss = loss_prop + loss_basin
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if rank == 0:
            print(f"[step {step}] loss={float(loss):.4f} "
                  f"prop={float(loss_prop):.4f} basin={float(loss_basin):.4f}",
                  flush=True)

    check("DDP+bf16 步进损失全程有限",
          all(torch.tensor(losses).isfinite().tolist()),
          f"losses={[f'{x:.3f}' for x in losses]}")

    # zero-init 恒等（此时头已被训练打破零初始化，用新模型检查）
    torch.manual_seed(7)
    fresh = GotenTrack(_fresh_backbone(n_atom_basis=64, n_interactions=2,
                                       n_ic_feats=ATOM_IC_WIDTH(16)),
                       GotenTrackConfig(head_hidden=64, n_classes=3)).to(device)
    with torch.no_grad():
        out0 = fresh(batch, plan, n_rounds=2)
    dtau_max = max((float(d.abs().max()) for d in out0["dtau_rounds"]),
                   default=0.0)
    check("zero-init dtau≡0", dtau_max < 1e-5, f"max={dtau_max:.1e}")
    check("zero-init prop 有限",
          bool(torch.isfinite(out0["prop"]).all()))
    del fresh, out0
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # 梯度通路（最后一次 backward 的梯度仍在 .grad 里）
    heads = {
        "dir末层": raw.head.dir_head[-1].weight,
        "mag末层": raw.head.mag_head[-1].weight,
        "x_inv末层": raw.x_inv[-1].weight,
        "ic_proj末层": raw.backbone.ic_proj[-1].weight,
        "prop末层": raw.prop_head[-1].weight,
        "骨干嵌入": raw.backbone.A_na.weight,
    }
    for name, p in heads.items():
        g = p.grad
        check(f"{name} 梯度非零",
              g is not None and bool((g != 0).any()),
              f"|g|max={float(g.abs().max()) if g is not None else 0:.2e}")

    # 梯度同步校验：step 后各 rank 参数应逐位一致
    if ddp:
        p = raw.head.dir_head[-1].weight.detach().float()
        p0 = p.clone()
        dist.broadcast(p0, src=0)
        check("DDP 参数跨 rank 一致",
              bool(torch.equal(p0, p)),
              f"maxdiff={float((p0 - p).abs().max()):.2e}")
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        if FAILS:
            print(f"[smoke] {len(FAILS)} 项失败: {FAILS}", flush=True)
            return 1
        print("[smoke] GOTEN_DDP all green", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
