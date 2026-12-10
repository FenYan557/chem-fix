"""耦合训练管线（设计见 `耦合修正器设计.md` v2，12-02 定稿）。

四件套：

1. :class:`CoupledDataset` / :func:`coupled_collate` —— 在 rdkit8 多构象
   cache（``QM9Dataset``）之上，按分子 id 反映射附加 DFT 坐标
   （``qm9_m3d_cache``，1 行/分子）与离线手术计划（建在 DFT cache 上；
   两个 cache 的原子/键顺序完全一致，verify 已验证，故每分子一份计划）。
2. :class:`CurriculumConfig` / :func:`sample_curriculum` —— Uni-Mol+ 输入
   构象课程（源码 `unimol_plus/data/pcq_dataset.py` L127–151 语义）：
   u<0.8 -> DFT+高斯噪声；0.8≤u<0.9 -> q·RDKit_aligned+(1−q)·noisy_DFT，
   q~U(0.4,0.6)；else -> 原始 RDKit。
3. :class:`CoupledTrainer` —— ``Trainer`` 子类：optimizer 并入修正器、
   修正器独立 EMA、aa_mask 按 pos_T 现算、每轮几何辅助损失（线性退火
   geom_w0→geom_w1）、evaluate 走修正器前向（无课程）、checkpoint 扩展。

与 Uni-Mol+ 课程的两处刻意偏离（设计文档 v2 第 2 条但书）：
  - 不做"目标坐标每 epoch 随机旋转增强"与"输入最终 Kabsch 对齐到目标系"：
    DeMol 骨干的几何编码（距离高斯基 / SPD / 二面角余弦）全部是刚体运动
    不变量，旋转与对齐对它不可见，这两步是白算；
  - Kabsch 只在插值支内部需要（把 RDKit 坐标变换到 DFT 坐标系后再做凸
    组合——不同坐标系下的线性插值没有物理意义）。
"""

from __future__ import annotations

import itertools
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn

from .chem import ATOM_MASK_CUTOFF_ANGSTROM
from .corrector import (
    ConformerCorrector,
    batch_internal_coords,
    collate_plans,
    correct_conformation,
    load_plan_arrays,
    plan_row,
)
from .encoding import pairwise_distance
from .qm9 import QM9Dataset, qm9_collate
from .trainer import EMA, Trainer

__all__ = [
    "CurriculumConfig",
    "kabsch_align",
    "sample_curriculum",
    "aa_mask_from_pos",
    "CoupledDataset",
    "coupled_collate",
    "build_coupled_loaders",
    "CoupledTrainer",
]


# --------------------------------------------------------------------------
# 输入构象课程（Uni-Mol+）
# --------------------------------------------------------------------------
@dataclass
class CurriculumConfig:
    """课程概率与幅度（默认值 = Uni-Mol+ 官方默认 label_prob=0.8 mid_prob=0.1）。"""

    label_prob: float = 0.8     # DFT+高斯噪声 支
    mid_prob: float = 0.1       # 插值支（其余 1−label−mid = 0.1 原始 RDKit）
    noise: float = 1.0          # DFT 支高斯噪声 std（Å，Uni-Mol+ --noise 默认）
    mid_lower: float = 0.4      # 插值系数 q ~ U(mid_lower, mid_upper)，q 乘 RDKit 侧
    mid_upper: float = 0.6      # （刻意不覆盖近 RDKit 段——那支由原始 RDKit 覆盖）


def kabsch_align(
    pos: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """把 pos 加权 Kabsch 对齐到 ref 的坐标系。行向量约定：返回 (pos−c_p) @ R + c_ref。

    R = U·diag(1,1,det(U·Vh))·Vh，其中 H = PᵀQ = U·S·Vh（P/Q 为去质心、
    mask 加权后的坐标）。只服务课程的插值支，请保持 fp32 调用（SVD 不宜
    进 autocast）。
    """
    w = mask.unsqueeze(-1).to(pos.dtype)                       # (B,N,1)
    n = w.sum(dim=1, keepdim=True).clamp_min(1.0)
    c_p = (pos * w).sum(dim=1, keepdim=True) / n
    c_q = (ref * w).sum(dim=1, keepdim=True) / n
    P = (pos - c_p) * w
    Q = (ref - c_q) * w
    H = P.transpose(1, 2) @ Q                                  # (B,3,3)
    U, _, Vh = torch.linalg.svd(H)
    d = torch.linalg.det(U @ Vh)
    D = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0).repeat(U.shape[0], 1, 1)
    D[:, 2, 2] = d
    R = U @ D @ Vh
    return (pos - c_p) @ R + c_q


def sample_curriculum(
    pos_rdkit: torch.Tensor,
    pos_dft: torch.Tensor,
    atom_mask: torch.Tensor,
    cfg: CurriculumConfig,
) -> torch.Tensor:
    """逐分子采样输入构象（Uni-Mol+ 语义）。返回零质心后的 (B,N,3) fp32。

    同一分子的 noisy_DFT 只采一次、label 支与 mid 支共用（Uni-Mol+ 同款）。
    请在 autocast 之外调用（内部有 SVD）。
    """
    b = pos_rdkit.shape[0]
    device, dtype = pos_rdkit.device, pos_rdkit.dtype
    w = atom_mask.unsqueeze(-1).to(dtype)
    noisy_dft = pos_dft + torch.randn(pos_dft.shape, device=device, dtype=dtype) * cfg.noise * w
    u = torch.rand(b, device=device)
    q = torch.rand(b, device=device) * (cfg.mid_upper - cfg.mid_lower) + cfg.mid_lower
    aligned = kabsch_align(pos_rdkit, pos_dft, atom_mask)
    mid = q.view(b, 1, 1) * aligned + (1.0 - q.view(b, 1, 1)) * noisy_dft
    is_label = (u < cfg.label_prob).view(b, 1, 1)
    is_mid = ((u >= cfg.label_prob) & (u < cfg.label_prob + cfg.mid_prob)).view(b, 1, 1)
    out = torch.where(is_label, noisy_dft, torch.where(is_mid, mid, pos_rdkit))
    # 零质心（Uni-Mol+ 同款；本管线模型全体刚体不变，这只是数值整洁）
    cen = (out * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (out - cen) * w
# --------------------------------------------------------------------------
# pair mask 现算（collate 的静态 aa_mask 基于原始 pos，pos_T 下已陈旧）
# --------------------------------------------------------------------------
def aa_mask_from_pos(
    pos: torch.Tensor,
    bond_gt: torch.Tensor,
    atom_mask: torch.Tensor,
    cutoff: float = ATOM_MASK_CUTOFF_ANGSTROM,
) -> torch.Tensor:
    """aa_mask = (dist < 5 Å) | 成键 | 对角线，按 pos_T 现算。

    bb_mask / ab_mask / spd 全部是拓扑静态量，不随坐标变，不用重算。
    """
    near = pairwise_distance(pos) < cutoff
    eye = torch.eye(pos.shape[1], dtype=torch.bool, device=pos.device).unsqueeze(0)
    aa = near | bond_gt.bool() | eye
    return aa & atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)


# --------------------------------------------------------------------------
# 数据集：rdkit8 多构象 + DFT 坐标 + 手术计划
# --------------------------------------------------------------------------
class CoupledDataset(QM9Dataset):
    """rdkit8 多构象 cache，附加 DFT 坐标与手术计划。

    行映射（服务器实测 2026-12-02）：rdkit8_full 的 index 列分成 267,770 个
    极大同值连续段（分子组：train 8 构象 / val/test 1 构象），与 DFT cache
    （qm9_m3d_cache，267,770 行）的 index 列**逐组完全相等**——组号即 DFT
    行号。注意两 cache 的 index 列都有重复 id（4039 个），不能用 id 反映射，
    只能用位置拉链。原子/键顺序两 cache 一致（verify 已验证），计划建在
    DFT cache 上、按 DFT 行号取。
    """

    def __init__(self, cache_dir: str, dft_cache_dir: str, plan_dir: str,
                 split_ids: tuple[int, ...] = (0,)):
        super().__init__(cache_dir, split_ids)
        self.dft_arrays = {
            name: np.load(os.path.join(dft_cache_dir, f"{name}.npy"), mmap_mode="r")
            for name in ("index", "pos", "atom_offsets")
        }
        dft_index = np.asarray(self.dft_arrays["index"])
        n_dft = len(dft_index)
        rdkit_index = np.asarray(self.arrays["index"])
        starts = np.concatenate(
            [[0], np.flatnonzero(np.diff(rdkit_index) != 0) + 1])
        gids = rdkit_index[starts]
        if len(gids) != n_dft or not np.array_equal(gids, dft_index):
            raise ValueError(
                f"拉链校验失败：{cache_dir} 的分子组序列（{len(gids)} 组）与 "
                f"{dft_cache_dir} 的 index 列（{n_dft} 行）不逐组相等")
        sizes = np.diff(np.concatenate([starts, [len(rdkit_index)]]))
        self.row_to_dft = np.repeat(
            np.arange(n_dft, dtype=np.int64), sizes)   # rdkit8 行 -> DFT 行
        self.plans = load_plan_arrays(plan_dir)
        n_planned = len(self.plans["n_atoms"])
        if n_planned < n_dft:
            raise ValueError(
                f"{plan_dir} 只覆盖 {n_planned} 行 < DFT cache {n_dft} 行，"
                "请先跑全量 build_surgery_plans.py")

    def close(self) -> None:
        super().close()
        for store in (self.dft_arrays, self.plans):
            for arr in store.values():
                mapping = getattr(arr, "_mmap", None)
                if mapping is not None:
                    mapping.close()
        self.dft_arrays = {}
        self.plans = {}

    def __getitem__(self, k: int) -> dict:
        item = super().__getitem__(k)
        row = int(self.rows[k])
        drow = int(self.row_to_dft[row])
        a0 = int(self.dft_arrays["atom_offsets"][drow])
        a1 = int(self.dft_arrays["atom_offsets"][drow + 1])
        pos_dft = np.asarray(self.dft_arrays["pos"][a0:a1], dtype=np.float32)
        if pos_dft.shape[0] != item["n"]:
            raise ValueError(
                f"rdkit8 行 {row}（DFT 行 {drow}）：DFT/RDKit cache 原子数不一致 "
                f"({pos_dft.shape[0]} vs {item['n']})，图同构假设破裂")
        item["pos_dft"] = pos_dft
        item["plan"] = plan_row(self.plans, drow)
        return item


def coupled_collate(items: list[dict]) -> dict:
    """``qm9_collate`` + ``pos_dft`` pad + 手术计划 collate（``plan`` 为嵌套 dict）。

    注意 aa_mask 仍是按原始 RDKit pos 算的静态值——训练/评估时由
    :class:`CoupledTrainer` 用 :func:`aa_mask_from_pos` 按 pos_T 重算。
    """
    base = qm9_collate(items)
    n_max = int(base["atom_mask"].shape[1])
    pos_dft = np.zeros((len(items), n_max, 3), dtype=np.float32)
    for k, it in enumerate(items):
        pos_dft[k, : it["n"]] = it["pos_dft"]
    base["pos_dft"] = torch.from_numpy(pos_dft)
    base["plan"] = collate_plans([it["plan"] for it in items], n_max)
    return base


def build_coupled_loaders(
    cache_dir: str,
    dft_cache_dir: str,
    plan_dir: str,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[dict[str, CoupledDataset], dict[str, torch.utils.data.DataLoader]]:
    """与 ``demol.data.build_loaders`` 同分片协议（DistributedSampler, drop_last）。"""
    datasets = {
        "train": CoupledDataset(cache_dir, dft_cache_dir, plan_dir, split_ids=(0,)),
        "val": CoupledDataset(cache_dir, dft_cache_dir, plan_dir, split_ids=(1,)),
        "test": CoupledDataset(cache_dir, dft_cache_dir, plan_dir, split_ids=(2,)),
    }
    common = dict(collate_fn=coupled_collate, num_workers=num_workers)
    if num_workers > 0:
        common.update(persistent_workers=True, pin_memory=True)
    sampler = None
    generator = None
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(
            datasets["train"], num_replicas=world_size, rank=rank,
            shuffle=True, seed=seed, drop_last=True,
        )
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
    loaders = {
        "train": torch.utils.data.DataLoader(
            datasets["train"], batch_size=batch_size,
            shuffle=sampler is None, sampler=sampler, drop_last=True,
            generator=generator, **common),
        "val": torch.utils.data.DataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False, **common),
        "test": torch.utils.data.DataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False, **common),
    }
    return datasets, loaders
# --------------------------------------------------------------------------
# 耦合 Trainer
# --------------------------------------------------------------------------
def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """逐元素 MSE，mask 广播到 pred 形状（分母 = 有效元素数）。"""
    m = mask.to(pred.dtype)
    while m.dim() < pred.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(pred)
    return ((pred - target).square() * m).sum() / m.sum().clamp_min(1.0)


class CoupledTrainer(Trainer):
    """Trainer + 耦合修正器（设计 v2）。

    相对基类的改动：optimizer 参数组并入修正器；修正器独立 EMA（同 decay）；
    train_step = 课程采样 -> 修正器 T 轮 -> aa_mask 按 pos_T 现算 -> 骨干
    四损失 + 每轮几何辅助损失（权重线性退火 geom_w0->geom_w1）；evaluate
    用修正器 eval 前向（无课程、无噪声）；checkpoint 增加 corrector* 键。
    """

    def __init__(
        self,
        model,
        corrector: ConformerCorrector,
        train_cfg,
        loss_cfg=None,
        *,
        standardizer=None,
        target_names=None,
        curriculum: CurriculumConfig | None = None,
        n_rounds: int = 3,
        geom_w0: float = 1.0,
        geom_w1: float = 0.2,
        ddp_find_unused: bool = False,
        device="cuda",
        ddp: bool = False,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        if train_cfg.pair_distill_w > 0:
            raise ValueError(
                "耦合管线不支持 pair_distill（EMA 教师分支未接入修正器），"
                "请保持 pair_distill_w=0")
        # 必须在 super().__init__ 之前挂上：_build_optimizer 由基类构造函数调用
        self.corrector_raw = corrector
        self.corrector = corrector
        self.curriculum = curriculum or CurriculumConfig()
        self.n_rounds = n_rounds
        self.geom_w0 = geom_w0
        self.geom_w1 = geom_w1
        super().__init__(
            model, train_cfg, loss_cfg, standardizer, target_names,
            ddp_find_unused, device, ddp, rank, local_rank, world_size,
        )
        # optimizer 已持有 corrector 参数引用；.to() 原地搬迁不影响引用有效性
        self.corrector_raw.to(self.device)
        if self.ddp:
            from torch.nn.parallel import DistributedDataParallel

            if self.device.type == "cuda":
                self.corrector = DistributedDataParallel(
                    self.corrector_raw, device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=ddp_find_unused,
                )
            else:
                self.corrector = DistributedDataParallel(
                    self.corrector_raw, find_unused_parameters=ddp_find_unused,
                )
        # 修正器独立 EMA（基类 EMA 只作用于裸骨干）
        self.ema_corrector = (
            EMA(self.corrector_raw, train_cfg.ema_decay)
            if train_cfg.ema_decay > 0 else None
        )

    # -- setup ------------------------------------------------------------
    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for mod in (self.raw_model, self.corrector_raw):
            for name, param in mod.named_parameters():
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
            groups, lr=self.cfg.lr, betas=tuple(self.cfg.betas), eps=self.cfg.eps,
        )

    def to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, dict):      # 嵌套的 plan
                out[k] = {kk: vv.to(self.device, non_blocking=True)
                          for kk, vv in v.items()}
            else:
                out[k] = v.to(self.device, non_blocking=True)
        return out

    # -- 几何辅助损失 -------------------------------------------------------
    def _geom_weight(self) -> float:
        """线性退火 geom_w0 -> geom_w1（随 self.step 占总步数比例）。"""
        t = min(1.0, self.step / max(1, self.cfg.total_steps))
        return self.geom_w0 + (self.geom_w1 - self.geom_w0) * t

    def _geometry_loss(
        self,
        pos_rounds: list[torch.Tensor],
        pos_dft: torch.Tensor,
        plan: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """每轮内坐标对 DFT 标签的监督：τ 走 (cos,sin) MSE（免缠绕），
        键长 MSE，键角 cos MSE。标签侧 detach（DFT 是常数）。
        修正器 torsions_only 时 r/θ 被 Rodrigues 结构性冻结
        （常数项、无梯度），只留 tau 项。"""
        torsions_only = getattr(self.corrector_raw.cfg, "torsions_only", False)
        with torch.no_grad():
            lab = batch_internal_coords(pos_dft, plan)
        total = pos_dft.new_zeros((), dtype=pos_rounds[-1].dtype)
        for pr in pos_rounds:
            ic = batch_internal_coords(pr, plan)
            total = total + _masked_mse(ic["tau"], lab["tau"], plan["quad_mask"])
            if not torsions_only:
                total = total + (
                    _masked_mse(ic["blen"], lab["blen"], plan["stretch_mask"])
                    + _masked_mse(ic["angle_cos"], lab["angle_cos"],
                                  plan["angle_mask"])
                )
        return total / len(pos_rounds)
    # -- steps ------------------------------------------------------------
    def train_step(
        self,
        batch: dict[str, Any],
        accum_scale: float = 1.0,
        do_update: bool = True,
    ) -> dict[str, float]:
        self.model.train()
        self.corrector.train()
        batch = self.to_device(batch)
        plan = batch.pop("plan")
        pos_dft = batch.pop("pos_dft").float()
        batch = {**batch, "targets": self.normalize_targets(batch["targets"])}
        atom_mask = batch["atom_mask"].bool()
        bond_gt = batch["bond_gt"].bool()

        # 课程采样含 SVD，不进 autocast（fp32）
        pos0 = sample_curriculum(
            batch["pos"].float(), pos_dft, atom_mask, self.curriculum)

        with torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        ):
            pos_t, pos_rounds, _ = correct_conformation(
                self.corrector, pos0, batch["atom_class"], atom_mask,
                batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
                plan, n_rounds=self.n_rounds)
            aa_mask = aa_mask_from_pos(pos_t.float(), bond_gt, atom_mask)
            out = self.model(
                {**batch, "pos": pos_t, "aa_mask": aa_mask},
                mask_ratio=self.cfg.mask_ratio,
                coord_noise=self.cfg.coord_noise,
            )
            loss, parts = self.criterion(out, batch)
            geom = self._geometry_loss(pos_rounds, pos_dft, plan)
            w_geom = self._geom_weight()
            loss = loss + w_geom * geom
            parts["geom"] = float(geom.detach())
            parts["w_geom"] = w_geom

        self.scaler.scale(loss * accum_scale).backward()
        if not do_update:
            parts["lr"] = self.scheduler.get_last_lr()[0]
            return parts

        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                itertools.chain(self.raw_model.parameters(),
                                self.corrector_raw.parameters()),
                self.cfg.grad_clip,
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.raw_model)
        if self.ema_corrector is not None:
            self.ema_corrector.update(self.corrector_raw)
        self.step += 1
        parts["lr"] = self.scheduler.get_last_lr()[0]
        return parts

    @torch.no_grad()
    def evaluate(
        self, loader: Iterable[dict[str, Any]], use_ema: bool = True
    ) -> dict[str, Any]:
        """评估走修正器前向（无课程、无 mask/noise），与推理协议一致。"""
        swap = use_ema and self.ema is not None
        swap_c = use_ema and self.ema_corrector is not None
        if swap:
            self.ema.copy_to(self.raw_model)
        if swap_c:
            self.ema_corrector.copy_to(self.corrector_raw)
        try:
            self.model.eval()
            self.corrector.eval()
            loss_sum, loss_n = 0.0, 0
            coord_sq, coord_n = 0.0, 0
            preds: list[np.ndarray] = []
            gts: list[np.ndarray] = []
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                batch.pop("pos_dft")           # eval 不需要 DFT 标签
                norm = self.normalize_targets(batch["targets"])
                batch = {**batch, "targets": norm}
                atom_mask = batch["atom_mask"].bool()
                pos_t, _, _ = correct_conformation(
                    self.corrector, batch["pos"].float(), batch["atom_class"],
                    atom_mask, batch["bond_idx"], batch["bond_mask"],
                    batch["bond_class"], plan, n_rounds=self.n_rounds)
                aa_mask = aa_mask_from_pos(pos_t.float(), batch["bond_gt"].bool(),
                                           atom_mask)
                out = self.model({**batch, "pos": pos_t, "aa_mask": aa_mask},
                                 mask_ratio=0.0, coord_noise=0.0)
                loss, _ = self.criterion(out, batch)
                n_b = batch["targets"].shape[0]
                loss_sum += float(loss) * n_b
                loss_n += n_b
                pred = out["prop"].float()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)
                preds.append(pred.cpu().numpy())
                gts.append(batch["targets"].float().cpu().numpy())
                diff = (out["coord_pred"] - out["coord_target"]).pow(2).sum(-1)
                coord_sq += float((diff * atom_mask).sum())
                coord_n += int(atom_mask.sum())
        finally:
            if swap:
                self.ema.restore(self.raw_model)
            if swap_c:
                self.ema_corrector.restore(self.corrector_raw)

        pred = np.concatenate(preds, axis=0)
        gt = np.concatenate(gts, axis=0)
        # prop 头是 12 列宽（gap-only 靠 target_indices 掩码进损失），
        # 而 target_names 只有 ("gap",)——不选列的话 mae[0] 是 mu 却被
        # 打印成 gap_mae（gate20k 启动夜抓获：打印 3.77 实为 mu 列，
        # 真 gap 列 MAE ~0.09 eV）。训练损失与 best.pt 选择不经过这里，
        # 此处纯报告口径修正。
        ti = list(getattr(self.criterion.cfg, "target_indices", ()) or ())
        if ti and gt.shape[1] > len(ti):
            pred = pred[:, ti]
            gt = gt[:, ti]
        mae = np.abs(pred - gt).mean(axis=0)
        names = list(self.target_names) if self.target_names else self._target_names(gt.shape[1])
        return {
            "loss": loss_sum / max(1, loss_n),
            "mae": {name: float(mae[i]) for i, name in enumerate(names)},
            "mae_vector": mae.tolist(),
            "coord_rmse": math.sqrt(coord_sq / max(1, coord_n)),
            "n": int(gt.shape[0]),
        }

    # -- checkpoints ------------------------------------------------------
    def _extra_checkpoint_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "corrector": self.corrector_raw.state_dict(),
            "corrector_config": asdict(self.corrector_raw.cfg),
            "curriculum": asdict(self.curriculum),
            "n_rounds": self.n_rounds,
            "geom_w0": self.geom_w0,
            "geom_w1": self.geom_w1,
        }
        if self.ema_corrector is not None:
            state["ema_corrector"] = self.ema_corrector.state_dict()
        return state

    def _load_extra_checkpoint_state(self, payload: dict[str, Any]) -> None:
        if "corrector" in payload:
            self.corrector_raw.load_state_dict(payload["corrector"])
        if self.ema_corrector is not None and "ema_corrector" in payload:
            self.ema_corrector.load_state_dict(payload["ema_corrector"])
            # 与基类同理：map_location="cpu" 加载后 shadow 要搬回设备
            device = next(self.corrector_raw.parameters()).device
            self.ema_corrector.shadow = {
                k: v.to(device) for k, v in self.ema_corrector.shadow.items()
            }
