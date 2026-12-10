#!/usr/bin/env python
"""一体化模型（骨干+内嵌 Δτ 修正头）零样本 PCQ valid 评估——门控裁判脚本。

协议与 ``eval_pcq_zeroshot.py`` / ``eval_pcq_zeroshot_coupled.py`` 完全一致
（同 cache、同 split、同词表降级、同 standardizer 反归一化、报 gap MAE meV），
推理 = R 轮修正 + 终态前向（无课程、无噪声）。

对照数字：纯 RDKit8 L8 零样本 **299.8 meV**；耦合 20k last.pt **277.9 meV**
（其 T0=278.0，§39）。门控双条件：① rounds=R < 277.9；② rounds=R 显著
优于 rounds=0（证明迭代修正本身在干活）。

检查点：一体化 run 的 best.pt/last.pt（model_config 里 refine_head=True；
EMA 优先，与基线口径一致）。

用法（单卡）::

    ~/yangsensen/venvs/demol/bin/python scripts/eval_pcq_zeroshot_unified.py \
        --ckpt runs/unified_L8_gate20k/last.pt \
        --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
        --split val --batch-size 128
    # T0 消融臂（修正头不启用）：
    ... --rounds 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from demol.corrector import collate_plans, load_plan_arrays, plan_row  # noqa: E402
from demol.losses import TargetStandardizer  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.pcq import VocabDowngradeDataset  # noqa: E402
from demol.qm9 import QM9Dataset, TARGET_NAMES, qm9_collate  # noqa: E402
from demol.unified import refine_forward  # noqa: E402
from run_common import resolve_device  # noqa: E402

GAP_INDEX = TARGET_NAMES.index("gap")       # 4


class _PlanWrap(torch.utils.data.Dataset):
    """VocabDowngradeDataset + 按行号附带手术计划。"""

    def __init__(self, inner, rows: np.ndarray, plans: dict):
        self.inner = inner
        self.rows = rows          # 底层 QM9Dataset.rows（k -> cache 行号）
        self.plans = plans

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, k: int) -> dict:
        item = self.inner[int(k)]
        item["plan"] = plan_row(self.plans, int(self.rows[int(k)]))
        return item


def _collate(items: list[dict]) -> dict:
    base = qm9_collate(items)
    base["plan"] = collate_plans([it["plan"] for it in items],
                                 int(base["atom_mask"].shape[1]))
    return base


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="一体化 run 的 best.pt / last.pt")
    ap.add_argument("--cache-dir", default="data/pcq_cache_v2")
    ap.add_argument("--plans", default="data/pcq_cache_v2_plans")
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=None,
                    help="修正轮数（默认读 ckpt 里的 n_rounds；0 = T0 消融）")
    ap.add_argument("--standardizer", default=None,
                    help="standardizer.json 路径（默认读 ckpt 内嵌或同目录文件）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_cfg = DeMolConfig.from_dict(payload["model_config"])
    if not getattr(model_cfg, "refine_head", False):
        raise SystemExit(f"[err ] {args.ckpt} 的 model_config 没有 refine_head，"
                         "不是 UnifiedTrainer 的检查点")

    model = DeMol(model_cfg)
    weights = payload.get("ema", payload.get("model"))
    model.load_state_dict(weights, strict=False)
    model.to(device).eval()
    # args.rounds 允许显式 0（T0 消融）；不能用 `args.rounds or ...`
    n_rounds = int(payload.get("n_rounds", 3)) if args.rounds is None else args.rounds
    delta_cond = bool(payload.get("delta_cond", False))
    used_ema = "ema" in payload

    std = payload.get("standardizer")
    if std is None:
        sibling = args.standardizer or os.path.join(
            os.path.dirname(os.path.abspath(args.ckpt)), "standardizer.json")
        with open(sibling, encoding="utf-8") as fh:
            std = json.load(fh)
    standardizer = TargetStandardizer(np.asarray(std["mean"]), np.asarray(std["std"]))
    print(f"[info] ckpt step={payload.get('step')} rounds={n_rounds} "
          f"ema={used_ema} delta_cond={delta_cond} 模型 "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    base = QM9Dataset(args.cache_dir,
                      split_ids=(0 if args.split == "train" else 1,))
    plans = load_plan_arrays(args.plans)
    dataset = _PlanWrap(VocabDowngradeDataset(base), base.rows, plans)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    preds, gts = [], []
    dtau_abs_sum = [0.0] * n_rounds
    dtau_cnt = 0
    seen = 0
    for batch in loader:
        plan = batch.pop("plan")
        batch = {k: v.to(device) for k, v in batch.items()}
        plan = {k: v.to(device) for k, v in plan.items()}
        out, _, dtau_rounds = refine_forward(
            model, batch, plan, n_rounds, delta_cond=delta_cond)
        qm = plan["quad_mask"]
        for r, dr in enumerate(dtau_rounds):
            dtau_abs_sum[r] += float(dr[qm].abs().sum())
        dtau_cnt += int(qm.sum())
        pred_z = out["prop"][:, GAP_INDEX].float().cpu().numpy()
        pred_mev = pred_z * standardizer.std[GAP_INDEX] + standardizer.mean[GAP_INDEX]
        preds.append(pred_mev / 1000.0)
        gts.append(batch["targets"][:, 0].float().cpu().numpy())
        seen += len(pred_mev)
        if seen % (args.batch_size * 40) < args.batch_size:
            print(f"[prog] {seen} mols", flush=True)
        if args.limit and seen >= args.limit:
            break
    pred = np.concatenate(preds)
    gt = np.concatenate(gts)
    if args.limit:
        pred, gt = pred[: args.limit], gt[: args.limit]

    mae_ev = float(np.abs(pred - gt).mean())
    naive_mae_ev = float(np.abs(gt - gt.mean()).mean())
    print(f"[eval] split={args.split} n={len(gt)} rounds={n_rounds}")
    if n_rounds > 0:
        per_round = "/".join(
            f"{math.degrees(s / max(1, dtau_cnt)):.2f}" for s in dtau_abs_sum)
        print(f"[eval] 每轮 |Δτ| 均值（°）: {per_round} "
              f"（<0.1° ≈ 近恒等，§39 复发信号）")
    print(f"[eval] 一体化零样本 gap MAE = {mae_ev * 1000:.1f} meV "
          f"（对照：纯 RDKit8 L8 299.8 / 耦合 277.9 meV）")
    print(f"[eval] 平凡基线（预测均值）MAE = {naive_mae_ev:.4f} eV")
    print(f"[eval] 预测分布: mean={pred.mean():.3f} std={pred.std():.3f} eV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
