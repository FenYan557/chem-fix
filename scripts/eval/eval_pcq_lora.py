#!/usr/bin/env python
# 评估 LoRA 微调后的 DeMol 在 PCQ valid 上的 gap MAE（eV / meV）。
#
# 为什么不能复用 eval_pcq_zeroshot.py：微调模型是 14 类词表、n_targets=1，
# 而且网络里插着 LoRALinear（state_dict 键带 .base. / lora_A / lora_B），
# 必须先按相同结构重建模型再载权重，零样本脚本的直连加载对不上。
#
# 用法（A100，单卡即可）：
#   ~/yangsensen/venvs/demol/bin/python scripts/eval_pcq_lora.py \
#       --ckpt runs/pcq_lora/last.pt \
#       --cache-dir data/pcq_cache_v2 --split val
#
# LoRA 的 rank/alpha 默认读 runs 目录 config.json 里的记录，可用
# --lora-rank / --lora-alpha 覆盖。检查点选 last.pt 时会优先用里面的 EMA
# 权重（EMA 是评估口径，和训练里的 evaluate 一致）。

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.benchmarks import pcq_comparison_table
from demol.lora import apply_lora
from demol.losses import TargetStandardizer
from demol.model import DeMol, DeMolConfig
from demol.qm9 import QM9Dataset, qm9_collate
from run_common import resolve_device


def load_finetuned(path: str, lora_rank: int | None, lora_alpha: float | None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("model_config")
    if cfg_dict is None:
        raise SystemExit(f"[err ] {path} 里没有 model_config")
    model = DeMol(DeMolConfig.from_dict(cfg_dict))

    # LoRA rank/alpha：命令行 > 同目录 config.json > 默认 8/16
    if lora_rank is None or lora_alpha is None:
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as fh:
                saved = json.load(fh).get("lora") or {}
            if lora_rank is None:
                lora_rank = saved.get("rank")
            if lora_alpha is None:
                lora_alpha = saved.get("alpha")
    if lora_rank is None:
        lora_rank = 8
    if lora_alpha is None:
        lora_alpha = 16.0

    weights = dict(payload.get("model", payload))
    if any("lora_" in k for k in weights):
        n = apply_lora(model, rank=lora_rank, alpha=lora_alpha)
        print(f"[info] 重建 LoRA 结构: {n} 个 adapter (rank={lora_rank}, alpha={lora_alpha})")
    # 优先 EMA（Trainer 检查点里 ema 是 float32 shadow，覆盖同名浮点权重）
    if isinstance(payload.get("ema"), dict):
        weights.update(payload["ema"])
        print("[info] 使用检查点内的 EMA 权重")
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing:
        print(f"[warn] 未覆盖参数 {len(missing)} 个: {list(missing)[:5]}")
    if unexpected:
        print(f"[warn] 多余权重 {len(unexpected)} 个: {list(unexpected)[:5]}")

    std = payload.get("standardizer")
    if std is None:
        sibling = os.path.join(os.path.dirname(os.path.abspath(path)),
                               "standardizer.json")
        with open(sibling, encoding="utf-8") as fh:
            std = json.load(fh)
    standardizer = TargetStandardizer(np.asarray(std["mean"]), np.asarray(std["std"]))
    return model, standardizer


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="runs/pcq_lora/last.pt 或 best.pt 等")
    ap.add_argument("--cache-dir", default=os.path.join("data", "pcq_cache_v2"))
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lora-rank", type=int, default=None)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    model, standardizer = load_finetuned(args.ckpt, args.lora_rank, args.lora_alpha)
    model.to(device).eval()
    print(f"[info] n_targets={model.cfg.n_targets}, "
          f"词表 {model.cfg.atom_field_sizes[0]} 类, device={device}")

    ds = QM9Dataset(args.cache_dir, split_ids=(0 if args.split == "train" else 1,))
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, collate_fn=qm9_collate)
    print(f"[info] {args.split} split: {len(ds)} molecules")

    preds, gts = [], []
    seen = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["prop"][:, 0].float().cpu().numpy()
        pred = pred * standardizer.std[0] + standardizer.mean[0]   # 反标准化 -> eV
        preds.append(pred)
        gts.append(batch["targets"][:, 0].float().cpu().numpy())
        seen += len(pred)
        if args.limit and seen >= args.limit:
            break
    pred = np.concatenate(preds)
    gt = np.concatenate(gts)
    if args.limit:
        pred, gt = pred[: args.limit], gt[: args.limit]

    mae_ev = float(np.abs(pred - gt).mean())
    naive_ev = float(np.abs(gt - gt.mean()).mean())
    print(f"[eval] split={args.split} n={len(gt)}")
    print(f"[eval] gap MAE = {mae_ev:.4f} eV = {mae_ev * 1000:.1f} meV "
          f"（平凡基线 {naive_ev:.4f} eV）")
    print("")
    print(pcq_comparison_table(mae_ev * 1000.0, "QM9-pre + LoRA"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
