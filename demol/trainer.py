"""Training loop for DeMol.

Implements the optimiser / schedule details of Appendix D.1 (pre-training) and
Appendix D.4 (QM9 fine-tuning): AdamW with eps 1e-8 and betas (0.9, 0.999),
gradient clipping at 5.0, linear warmup followed by linear decay to zero, EMA
with decay 0.999, weight decay 0.0 and label standardisation.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn

from .losses import DeMolLoss, LossConfig, TargetStandardizer
from .model import DeMol, DeMolConfig, count_parameters

__all__ = ["TrainConfig", "EMA", "build_scheduler", "Trainer", "set_seed"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    # optimiser (paper: AdamW, eps 1e-8, betas (0.9, 0.999), wd 0.0)
    lr: float = 7e-5                  # 2e-4 pre-training / 7e-5 QM9 fine-tuning
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 5.0

    # schedule
    total_steps: int = 600_000
    warmup_steps: int = 60_000
    min_lr_ratio: float = 0.0         # paper decays linearly to zero

    # data
    batch_size: int = 128
    num_workers: int = 0
    # 梯度累积：等效 batch = batch_size * accum_steps * world_size。
    # M3D 子集里最大分子 72 原子（QM9 只有 29），而 DeMol 的结构偏置是 O(N^2)，
    # batch_size=256 会 OOM；用 accum 把等效 batch 补回 256，训练动力学与
    # QM9 基线（runs/pretrain_paper）保持一致。accum_steps=1 时行为完全不变。
    accum_steps: int = 1

    # auxiliary pre-training tasks (set to 0 for plain fine-tuning)
    mask_ratio: float = 0.15
    coord_noise: float = 0.1

    # paired-view EMA-teacher distillation (mix55-v2; requires a paired cache
    # with train rows interleaved [dft_i, rdk_i], see build_mix55_cache.py).
    # Student (RDKit view, odd rows) gap prediction is pulled toward the
    # EMA teacher's gap prediction on the DFT view (even rows, stop-grad).
    # 0.0 disables; teacher = the existing EMA shadow (no extra memory).
    pair_distill_w: float = 0.0
    pair_distill_target: int = 7     # targets column: gap

    # misc
    ema_decay: float = 0.999
    amp: str = "none"                 # "none" | "bf16" | "fp16"
    # 早停：连续 early_stop_patience 次 val 无改善即停止训练（0 = 关闭）。
    # 判定基于 val loss（与 best.pt 同一指标），所有 rank 的 val 权重同步，
    # 结论一致，可以直接 break。
    early_stop_patience: int = 0
    seed: int = 42
    out_dir: str = "runs/demol"
    log_every: int = 100
    eval_every: int = 2000
    save_every: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["betas"] = list(self.betas)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in data.items() if k in known}
        if "betas" in kwargs:
            kwargs["betas"] = tuple(kwargs["betas"])
        return cls(**kwargs)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig):
    """Linear warmup then linear decay to ``min_lr_ratio * lr``."""

    def lr_lambda(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * (1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class EMA:
    """Exponential moving average of the model weights (decay 0.999)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.detach().clone().float() for k, v in state.items()}

    def copy_to(self, model: nn.Module) -> None:
        """Install EMA weights into ``model`` (call :meth:`restore` afterwards)."""
        self.backup = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if k in self.shadow
        }
        current = model.state_dict()
        current.update({k: v.to(current[k].dtype) for k, v in self.shadow.items() if k in current})
        model.load_state_dict(current)

    def restore(self, model: nn.Module) -> None:
        if not self.backup:
            return
        current = model.state_dict()
        current.update(self.backup)
        model.load_state_dict(current)
        self.backup = {}


class Trainer:
    """Owns model, optimiser, schedule, EMA, standardisation and checkpoints."""

    def __init__(
        self,
        model: DeMol,
        train_cfg: TrainConfig,
        loss_cfg: LossConfig | None = None,
        standardizer: TargetStandardizer | None = None,
        target_names: tuple[str, ...] | None = None,
        ddp_find_unused: bool = False,
        device: str | torch.device = "cuda",
        ddp: bool = False,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        self.cfg = train_cfg
        self.loss_cfg = loss_cfg or LossConfig()
        # 非 QM9 数据集（如 PCQM4Mv2 微调，targets 只有 gap 一列）的评估表头；
        # None 时按 QM9 的 TARGET_NAMES 前 n 个取。
        self.target_names = tuple(target_names) if target_names else None
        self.ddp = ddp and world_size > 1
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main = rank == 0
        if self.ddp and str(device).startswith("cuda") and torch.cuda.is_available():
            self.device = torch.device("cuda", local_rank)
        elif self.ddp:
            self.device = torch.device("cpu")   # gloo 后端的 CPU DDP（联调用）
        else:
            self.device = torch.device(
                device if torch.cuda.is_available() or str(device) == "cpu" else "cpu"
            )
        self.raw_model = model.to(self.device)
        if self.ddp:
            # 四个任务头每步都参与损失，不存在无梯度参数，关掉 find_unused 省一次遍历。
            from torch.nn.parallel import DistributedDataParallel

            if self.device.type == "cuda":
                self.model = DistributedDataParallel(
                    self.raw_model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    # LoRA 微调等场景存在"可训练但当步不参与损失"的参数，
                    # 由调用方显式打开 find_unused_parameters。
                    find_unused_parameters=ddp_find_unused,
                    # 一体化轮循环（demol/unified.py）每步多次 forward：
                    # 轮间坐标带梯度 -> GaussianBasis 的 centers buffer 会被
                    # 反向图保存，而 broadcast_buffers 每次 forward 前的
                    # inplace copy_ 会顶版本号炸反向（4 卡冒烟抓获）。
                    # 本 repo 全部 buffer 都是初始化即固定的静态量
                    # （basis centers 等，各 rank 同种子必然一致），广播纯属多余。
                    broadcast_buffers=False,
                )
            else:
                self.model = DistributedDataParallel(
                    self.raw_model, find_unused_parameters=ddp_find_unused,
                    broadcast_buffers=False,
                )
        else:
            self.model = self.raw_model
        self.criterion = DeMolLoss(self.loss_cfg)
        self.standardizer = standardizer
        self.no_decay = ("bias", "ln_", "layer_norm", "norm", "emb")
        self.optimizer = self._build_optimizer()
        self.scheduler = build_scheduler(self.optimizer, train_cfg)
        # EMA 与检查点始终作用于 *裸* 模型：DDP 包装会给 state_dict 的 key
        # 加上 "module." 前缀，直接存会破坏单卡恢复和微调加载。
        self.ema = EMA(self.raw_model, train_cfg.ema_decay) if train_cfg.ema_decay > 0 else None
        self.step = 0
        self.best_metric = math.inf
        self.amp_dtype = {
            "none": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[train_cfg.amp]
        # loss scaling only makes sense for fp16 on a CUDA device
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=train_cfg.amp == "fp16" and self.device.type == "cuda"
        )
        os.makedirs(train_cfg.out_dir, exist_ok=True)

    # -- setup ------------------------------------------------------------
    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or any(tok in name for tok in self.no_decay):
                no_decay.append(param)
            else:
                decay.append(param)
        groups = [
            {"params": decay, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=self.cfg.lr,
            betas=tuple(self.cfg.betas),
            eps=self.cfg.eps,
        )

    def to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def normalize_targets(self, targets: torch.Tensor) -> torch.Tensor:
        if self.standardizer is None:
            return targets
        return self.standardizer.normalize(targets)

    # -- steps ------------------------------------------------------------
    def train_step(
        self,
        batch: dict[str, torch.Tensor],
        accum_scale: float = 1.0,
        do_update: bool = True,
    ) -> dict[str, float]:
        """一个 micro-batch 的前向+反向。

        ``do_update=False`` 时只累积梯度，不动优化器 / 调度器 / EMA，也不推进
        ``self.step``；累积窗口结束后由 ``do_update=True`` 的那次统一更新。
        ``accum_scale`` 应为 1/accum_steps，保证累积梯度与"真的大 batch"等价。
        """
        self.model.train()
        batch = self.to_device(batch)
        batch = {**batch, "targets": self.normalize_targets(batch["targets"])}
        distill_anchor = None
        if self.cfg.pair_distill_w > 0 and self.ema is not None:
            # 教师前向：EMA 权重 + eval 模式（关 dropout）+ 无梯度。
            # 配对缓存里偶数行是 DFT 视图，教师在其上的 gap 预测作为锚点。
            self.model.eval()
            self.ema.copy_to(self.raw_model)
            try:
                with torch.no_grad(), torch.autocast(
                    self.device.type, dtype=self.amp_dtype,
                    enabled=self.amp_dtype is not None,
                ):
                    tout = self.model(batch, mask_ratio=0.0, coord_noise=0.0)
                col = self.cfg.pair_distill_target
                distill_anchor = tout["prop"][0::2, col].detach()
            finally:
                self.ema.restore(self.raw_model)
                self.model.train()
        with torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        ):
            out = self.model(
                batch,
                mask_ratio=self.cfg.mask_ratio,
                coord_noise=self.cfg.coord_noise,
            )
            loss, parts = self.criterion(out, batch)
            if distill_anchor is not None:
                col = self.cfg.pair_distill_target
                student = out["prop"][1::2, col]
                l_distill = torch.nn.functional.smooth_l1_loss(
                    student, distill_anchor.to(student.dtype))
                loss = loss + self.cfg.pair_distill_w * l_distill
                parts["distill"] = float(l_distill.detach())

        # 反向放在 zero_grad 之后、更新之前：累积模式下 zero_grad 只在窗口末尾
        # 做一次，否则前几个 micro-batch 的梯度会被清掉。
        self.scaler.scale(loss * accum_scale).backward()
        if not do_update:
            parts["lr"] = self.scheduler.get_last_lr()[0]
            return parts

        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.raw_model)
        self.step += 1
        parts["lr"] = self.scheduler.get_last_lr()[0]
        return parts

    @torch.no_grad()
    def evaluate(
        self, loader: Iterable[dict[str, torch.Tensor]], use_ema: bool = True
    ) -> dict[str, Any]:
        """Validation in physical units: MAE per target plus the training loss."""
        swap = use_ema and self.ema is not None
        if swap:
            self.ema.copy_to(self.raw_model)
        try:
            self.model.eval()
            loss_sum, loss_n = 0.0, 0
            coord_sq, coord_n = 0.0, 0
            preds: list[np.ndarray] = []
            gts: list[np.ndarray] = []
            for batch in loader:
                batch = self.to_device(batch)
                norm = self.normalize_targets(batch["targets"])
                out = self.model({**batch, "targets": norm}, mask_ratio=0.0, coord_noise=0.0)
                loss, _ = self.criterion(out, {**batch, "targets": norm})
                n_b = batch["targets"].shape[0]
                loss_sum += float(loss) * n_b
                loss_n += n_b
                pred = out["prop"].float()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)
                preds.append(pred.cpu().numpy())
                gts.append(batch["targets"].float().cpu().numpy())
                mask = out["atom_mask"]
                diff = (out["coord_pred"] - out["coord_target"]).pow(2).sum(-1)
                coord_sq += float((diff * mask).sum())
                coord_n += int(mask.sum())
        finally:
            if swap:
                self.ema.restore(self.raw_model)

        pred = np.concatenate(preds, axis=0)
        gt = np.concatenate(gts, axis=0)
        mae = np.abs(pred - gt).mean(axis=0)
        names = list(self.target_names) if self.target_names else self._target_names(gt.shape[1])
        return {
            "loss": loss_sum / max(1, loss_n),
            "mae": {name: float(mae[i]) for i, name in enumerate(names)},
            "mae_vector": mae.tolist(),
            "coord_rmse": math.sqrt(coord_sq / max(1, coord_n)),
            "n": int(gt.shape[0]),
        }

    @staticmethod
    def _target_names(n: int) -> list[str]:
        from .qm9 import TARGET_NAMES

        return list(TARGET_NAMES[:n])

    # -- loops ------------------------------------------------------------
    def fit(
        self,
        train_loader: Iterable[dict[str, torch.Tensor]],
        val_loader: Iterable[dict[str, torch.Tensor]] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run the training loop until ``cfg.total_steps`` is reached.

        ``train_loader`` must yield collated batches indefinitely (use
        :func:`cycling_loader` in the run scripts); a finite loader simply ends
        the run early, which is what the smoke test relies on.
        """
        log = log_fn or (lambda msg: None)
        if not self.is_main:
            # 非主 rank 静默跑同样的步数（DDP 集合通信要求步数对齐），
            # 日志与检查点只由 rank 0 产出。
            log = lambda msg: None
        history: list[dict[str, Any]] = []
        t0 = time.time()
        accum = max(1, int(getattr(self.cfg, "accum_steps", 1)))
        no_improve = 0
        if accum > 1:
            log(f"[info] 梯度累积 accum_steps={accum}，等效 batch="
                f"{self.cfg.batch_size * accum} / rank")
        micro = 0
        for batch in train_loader:
            micro += 1
            do_update = (micro % accum) == 0
            parts = self.train_step(batch, accum_scale=1.0 / accum,
                                    do_update=do_update)
            if not do_update:
                continue
            if self.step % self.cfg.log_every == 0:
                msg = " ".join(f"{k}={v:.5g}" for k, v in parts.items())
                log(f"[step {self.step}] {msg}")
            if val_loader is not None and self.step % self.cfg.eval_every == 0:
                metrics = self.evaluate(val_loader)
                history.append({"step": self.step, **metrics})
                mae_str = "  ".join(f"{k}_mae={v:.4g}" for k, v in metrics["mae"].items())
                log(
                    f"[step {self.step}] val loss={metrics['loss']:.5g} "
                    f"coord_rmse={metrics['coord_rmse']:.5g}  {mae_str}"
                )
                improved = metrics["loss"] < self.best_metric
                self.maybe_save_best(metrics)
                if self.cfg.early_stop_patience > 0:
                    no_improve = 0 if improved else no_improve + 1
                    if no_improve >= self.cfg.early_stop_patience:
                        log(f"[early-stop] no val improvement for {no_improve} evals, "
                            f"stop at step {self.step}")
                        break
            if self.step % self.cfg.save_every == 0:
                self.save_checkpoint(os.path.join(self.cfg.out_dir, "last.pt"))
            if self.step >= self.cfg.total_steps:
                break
        self.save_checkpoint(os.path.join(self.cfg.out_dir, "last.pt"))
        log(f"training finished in {(time.time() - t0) / 60:.1f} min ({self.step} steps)")
        return {"history": history, "steps": self.step}

    def maybe_save_best(self, metrics: dict[str, Any]) -> None:
        score = metrics["loss"]
        if score < self.best_metric:
            self.best_metric = score
            self.save_checkpoint(os.path.join(self.cfg.out_dir, "best.pt"), metrics=metrics)

    # -- checkpoints ------------------------------------------------------
    def _extra_checkpoint_state(self) -> dict[str, Any]:
        """子类钩子：往 checkpoint 里追加自有状态（如 CoupledTrainer 的修正器）。"""
        return {}

    def _load_extra_checkpoint_state(self, payload: dict[str, Any]) -> None:
        """子类钩子：恢复 :meth:`_extra_checkpoint_state` 写入的状态。"""

    def save_checkpoint(self, path: str, metrics: dict[str, Any] | None = None) -> None:
        if not self.is_main:
            return
        payload = {
            "step": self.step,
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "train_config": self.cfg.to_dict(),
            "loss_config": asdict(self.loss_cfg),
            "model_config": self.raw_model.cfg.to_dict(),
            "best_metric": self.best_metric,
            "metrics": metrics,
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        if self.standardizer is not None:
            payload["standardizer"] = self.standardizer.state_dict()
        payload.update(self._extra_checkpoint_state())
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, path: str, restore_optimizer: bool = True) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu")
        self.raw_model.load_state_dict(payload["model"])
        if restore_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        if self.ema is not None and "ema" in payload:
            self.ema.load_state_dict(payload["ema"])
            # checkpoint 是 map_location="cpu" 加载的，shadow 会留在 CPU；
            # 搬回模型所在设备，否则 resume 后第一次 ema.update 就设备不匹配
            device = next(self.raw_model.parameters()).device
            self.ema.shadow = {k: v.to(device) for k, v in self.ema.shadow.items()}
        self.step = int(payload.get("step", 0))
        self.best_metric = float(payload.get("best_metric", math.inf))
        if self.standardizer is None and "standardizer" in payload:
            self.standardizer = TargetStandardizer(
                np.asarray(payload["standardizer"]["mean"]),
                np.asarray(payload["standardizer"]["std"]),
            )
        self._load_extra_checkpoint_state(payload)
        return payload


def summarize_model(model: DeMol) -> dict[str, Any]:
    """Parameter budget per component, useful when comparing with the paper."""
    groups: dict[str, int] = {}
    for name, param in model.named_parameters():
        top = name.split(".")[0]
        groups[top] = groups.get(top, 0) + param.numel()
    return {
        "total": count_parameters(model, trainable_only=False),
        "by_component": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
    }
