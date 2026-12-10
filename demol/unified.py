"""Uni-Mol+ 式一体化训练管线（设计见 `UniMol化改造设计.md`，12-03）。

与 coupled.py 的关系：数据 / 课程 / 几何监督整套复用（CoupledDataset、
sample_curriculum、aa_mask_from_pos、batch_internal_coords、手术计划），
本质差别只有一个——**修正器不再是独立模块**：Δτ 头长在骨干末层 atom 表示上
（model.py `refine_head`，zero-init），R 轮共享权重迭代，四损失打在
**最后一轮修正之后**的几何上（闭环：prop 梯度经 pos_R 直达 Δτ 头）。

轮循环语义（R=3，对齐设计文档"pos_R -> 四损失"）：

    pos_0 ──forward──> Δτ_0 ──apply──> pos_1 ──forward──> Δτ_1 ──apply──>
    pos_2 ──forward──> Δτ_2 ──apply──> pos_3 ──forward──> 四损失

即 R 个修正前向（无 mask/noise 增强）+ 1 个终态前向（带 mask/noise，
四损失全算）。几何监督每轮都有（τ 对 DFT 内坐标，退火 geom_w0→geom_w1）。
与 Uni-Mol+ 的两处刻意差异：① 修正走 Δτ + Rodrigues（它们走 Δxyz 自由坐标，
§28/§38 双证伪裸坐标回归）；② 轮间坐标**不 detach**（默认），prop 梯度
穿透全部 R 轮——耦合 v2 红线"最后一轮到 gap loss 的通路必须活着"的强化版
（Uni-Mol+ 自己在 3D bias 上是 dist.detach() 的，我们不学这一条）。
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn

from .corrector import (
    apply_corrections,
    batch_internal_coords,
    batch_torsion_cossin,
)
from .coupled import (
    CurriculumConfig,
    aa_mask_from_pos,
    sample_curriculum,
)
from .encoding import pairwise_distance
from .geomhead import (
    PLANE_CONJ,
    PLANE_RING,
    PLANE_SP2SP3,
    PLANE_SPSP,
    default_centers,
    masked_basin_ce,
    valid_class_mask,
)
from .trainer import Trainer

__all__ = [
    "accumulate_delta_cond",
    "refine_forward",
    "UnifiedTrainer",
]


# --------------------------------------------------------------------------
# 轮循环（训练 / 评估共用）
# --------------------------------------------------------------------------
def accumulate_delta_cond(
    dtau: torch.Tensor,
    quads: torch.Tensor,
    quad_mask: torch.Tensor,
    n_atoms: int,
    prev: torch.Tensor | None = None,
) -> torch.Tensor:
    """每原子累计已施加 Δτ 的 (sin,cos)（quad 四原子各记一份），detach。

    这是"操作记录"（下轮输入特征），不是梯度通路——detach 是有意的。
    padding quad 被 mask 清零；dtau=0 时贡献 (0,1)，zero-init 投影保证
    起步不可见（model.py `delta_cond_proj`）。
    """
    b, q = dtau.shape
    sc = torch.stack([torch.sin(dtau), torch.cos(dtau)], dim=-1)  # (B,Q,2)
    sc = sc * quad_mask.unsqueeze(-1).to(sc.dtype)
    acc = dtau.new_zeros(b, n_atoms, 2)
    for i in range(4):
        idx = quads[..., i].clamp_min(0).unsqueeze(-1).expand(b, q, 2)
        acc.scatter_add_(1, idx, sc)
    if prev is not None:
        acc = acc + prev
    return acc.detach()


def refine_forward(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    plan: dict[str, torch.Tensor],
    n_rounds: int,
    *,
    delta_cond: bool = False,
    detach_inter_rounds: bool = False,
    final_mask_ratio: float = 0.0,
    final_coord_noise: float = 0.0,
    gumbel_tau: float = 0.0,
):
    """R 轮修正 + 终态前向。返回 ``(out_final, pos_rounds, dtau_rounds)``。

    - 修正轮的前向不带 mask/noise（修正通路尽量接近推理分布）；
      终态前向带 ``final_*`` 增强（四损失的训练任务需要）。
    - 轮间默认不 detach（全程可微）；显存吃紧再开 ``detach_inter_rounds``
      （砍跨轮梯度，末轮 prop->pos->Δτ 通路保持活着）。
    - ``n_rounds=0`` -> 原始构象直读（T0 消融臂，修正头不参与）。
    - ``gumbel_tau``（仅 basin 头，§6.4）：训练期 ST-Gumbel 温度
      （1.0→0.5 退火由 trainer 传入）；0 = 推理协议硬 argmax。
      前向永远硬——软概率只走反向梯度。
    - batch 里多余键（targets 等）model.forward 不读，原样透传无碍。
    """
    atom_mask = batch["atom_mask"].bool()
    bond_gt = batch["bond_gt"].bool()
    pos = batch["pos"].float()
    cond = None
    pos_rounds: list[torch.Tensor] = []
    dtau_rounds: list[torch.Tensor] = []
    head_rounds: list[dict[str, torch.Tensor]] = []
    plane_type = plan.get("quad_type")
    for r in range(n_rounds):
        aa = aa_mask_from_pos(pos, bond_gt, atom_mask)
        feats = {**batch, "pos": pos, "aa_mask": aa,
                 "refine_quads": plan["quads"],
                 "refine_quad_mask": plan["quad_mask"]}
        if plane_type is not None:
            feats["refine_plane_type"] = plane_type
            if plan.get("quad_ring") is not None:
                feats["refine_ring_size"] = plan["quad_ring"]
        if gumbel_tau > 0.0:
            feats["gumbel_tau"] = gumbel_tau
        if cond is not None:
            feats["delta_cond"] = cond
        out_r = model(feats, mask_ratio=0.0, coord_noise=0.0)
        dtau = out_r["dtau"].float()
        pos = apply_corrections(pos, plan, {"dtau": dtau}, atom_mask)
        pos_rounds.append(pos)
        dtau_rounds.append(dtau)
        head_rounds.append({k: v for k, v in out_r.items()
                            if k.startswith("refine_")})
        if delta_cond:
            cond = accumulate_delta_cond(
                dtau, plan["quads"], plan["quad_mask"], pos.shape[1], cond)
        if detach_inter_rounds and r < n_rounds - 1:
            pos = pos.detach()
    aa = aa_mask_from_pos(pos, bond_gt, atom_mask)
    feats = {**batch, "pos": pos, "aa_mask": aa}
    # 终态前向同样带面计划：内坐标键特征（§6.2 改造点 1）在末轮修正后
    # 几何上解析重算；不传 gumbel_tau（头输出无人消费，走 argmax）
    feats["refine_quads"] = plan["quads"]
    feats["refine_quad_mask"] = plan["quad_mask"]
    if plane_type is not None:
        feats["refine_plane_type"] = plane_type
        if plan.get("quad_ring") is not None:
            feats["refine_ring_size"] = plan["quad_ring"]
    if cond is not None:
        # 终态前向同样带上修正记录（Δ 条件化在训练/推理两侧协议一致）
        feats["delta_cond"] = cond
    out = model(feats, mask_ratio=final_mask_ratio,
                coord_noise=final_coord_noise)
    return out, pos_rounds, dtau_rounds, head_rounds


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """逐元素 MSE，mask 广播到 pred 形状（分母 = 有效元素数）。"""
    m = mask.to(pred.dtype)
    while m.dim() < pred.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(pred)
    return ((pred - target).square() * m).sum() / m.sum().clamp_min(1.0)


# --------------------------------------------------------------------------
# 防撞损失（§6.5 防线②）
# --------------------------------------------------------------------------
def clash_loss(
    pos: torch.Tensor,
    atom_class: torch.Tensor,
    atom_mask: torch.Tensor,
    spd: torch.Tensor,
    d_min: float = 2.0,
) -> torch.Tensor:
    """单边铰链 L_clash = Σ max(0, d_min − r_ij)² / n。

    只算重原子（atom_class 0 = H）非 1-2/1-3 对（键图 SPD > 2）——1-2/1-3
    的合法距离天然 < 2 Å，必须排除。训练期专用；输入（16 选 1 MMFF）无
    clash，防的是训练早期方向头不准 / 中间轮多键组合的非键重叠。
    """
    heavy = (atom_class > 0) & atom_mask.bool()
    d = pairwise_distance(pos)
    viol = (float(d_min) - d).clamp_min(0.0).square()
    n = pos.shape[1]
    triu = torch.triu(
        torch.ones(n, n, dtype=torch.bool, device=pos.device), diagonal=1)
    pair = (heavy.unsqueeze(2) & heavy.unsqueeze(1)) & triu.unsqueeze(0)
    m = pair & (spd.long() > 2)
    if not bool(m.any()):
        return viol.sum() * 0.0
    return (viol * m).sum() / m.sum().clamp_min(1)


# --------------------------------------------------------------------------
# 一体化 Trainer
# --------------------------------------------------------------------------
class UnifiedTrainer(Trainer):
    """Trainer + Uni-Mol+ 式一体化修正（修正头在骨干内部，无独立模块）。

    相对基类的改动：数据走 CoupledDataset（rdkit8 + DFT + 手术计划，
     loaders 用 coupled.build_coupled_loaders 建）；train_step = 课程采样 ->
    R 轮 refine_forward -> 终态四损失 + 每轮几何辅助损失（退火
    geom_w0->geom_w1）；evaluate 同协议（无课程、无噪声）并输出每轮
    |Δτ| 诊断。optimizer/EMA/checkpoint 全部走基类（修正头就是骨干的
    一部分，天然被覆盖——这正是本方案相对耦合版的结构红利）。
    """

    def __init__(
        self,
        model,
        train_cfg,
        loss_cfg=None,
        standardizer=None,
        target_names=None,
        *,
        curriculum: CurriculumConfig | None = None,
        n_rounds: int = 3,
        geom_w0: float = 1.0,
        geom_w1: float = 0.2,
        delta_cond: bool = False,
        detach_inter_rounds: bool = False,
        gumbel_tau0: float = 1.0,
        gumbel_tau1: float = 0.5,
        w_clash: float = 0.05,
        clash_dmin: float = 2.0,
        r0_calib_w: float = 0.1,
        r0_detach: bool = True,
        ddp_find_unused: bool = False,
        device="cuda",
        ddp: bool = False,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        if not getattr(model.cfg, "refine_head", False):
            raise ValueError(
                "UnifiedTrainer 要求 DeMolConfig.refine_head=True"
                "（Δτ 头在骨干内部；run_unified_pretrain.py 会显式打开）")
        if getattr(train_cfg, "pair_distill_w", 0.0) > 0:
            raise ValueError(
                "一体化管线不支持 pair_distill（EMA 教师分支未接入轮循环），"
                "请保持 pair_distill_w=0")
        self.curriculum = curriculum or CurriculumConfig()
        self.n_rounds = n_rounds
        self.geom_w0 = geom_w0
        self.geom_w1 = geom_w1
        self.delta_cond = delta_cond
        self.detach_inter_rounds = detach_inter_rounds
        # ST-Gumbel 温度退火（§6.4）：1.0 -> 0.5 线性
        self.gumbel_tau0 = gumbel_tau0
        self.gumbel_tau1 = gumbel_tau1
        # 防撞（§6.5 防线②）与 r=0 校准头（§6.5，机制门前提）
        self.w_clash = w_clash
        self.clash_dmin = clash_dmin
        self.r0_calib_w = r0_calib_w
        # 声明写进配置（§6.5）：r=0 辅助损失的骨干侧 detach 与否
        self.r0_detach = r0_detach
        super().__init__(
            model, train_cfg, loss_cfg, standardizer, target_names,
            ddp_find_unused, device, ddp, rank, local_rank, world_size,
        )

    # -- setup ------------------------------------------------------------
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

    def _gumbel_tau(self) -> float:
        """ST-Gumbel 温度线性退火 tau0 -> tau1（§6.4）。"""
        t = min(1.0, self.step / max(1, self.cfg.total_steps))
        return self.gumbel_tau0 + (self.gumbel_tau1 - self.gumbel_tau0) * t

    def _geometry_loss(
        self,
        pos_rounds: list[torch.Tensor],
        pos_dft: torch.Tensor | None,
        plan: dict[str, torch.Tensor],
        head_rounds: list[dict[str, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """几何监督（§6.4/§6.5）：盆地标签在 = 方向 CE + 幅度 L1；
        无标签 = 退回每轮 τ (cos,sin) MSE（免缠绕；标签侧 detach）。

        方向 CE（自同构消歧后的 DFT 盆地标签）+ 幅度 L1
        （δ_true = wrap(τ_DFT − μ_c*)，hurdle 式仅真类别计入，
        plan 离线预计算）。逐面类型记账返回在 parts（eval 日志硬要求）。
        只留 tau 项（torsions_only 结论，§38：r/θ 监督信号≈0）。
        """
        if not pos_rounds:
            # n_rounds=0（T0 消融臂）：无修正轮 -> 无几何损失
            return plan["quad_mask"].new_zeros((), dtype=torch.float32)
        labels = plan.get("quad_basin")
        use_basin = (
            head_rounds
            and labels is not None
            and bool((labels > 0).any())  # 标签 1 基（0=stay 槽、-1=无标签）
            and any("refine_logits" in h for h in head_rounds)
        )
        if use_basin:
            return self._basin_geometry_loss(plan, head_rounds)
        if pos_dft is None:
            raise RuntimeError(
                "几何监督退回 τ-MSE 路径需要 pos_dft；pairs 协议（无 DFT 坐标）"
                "应始终命中 basin 标签路径——检查 plan 是否带 quad_basin")
        with torch.no_grad():
            lab = batch_internal_coords(pos_dft, plan)
        total = pos_dft.new_zeros((), dtype=pos_rounds[-1].dtype)
        for pr in pos_rounds:
            ic = batch_internal_coords(pr, plan)
            total = total + _masked_mse(ic["tau"], lab["tau"], plan["quad_mask"])
        return total / len(pos_rounds)

    def _basin_geometry_loss(
        self,
        plan: dict[str, torch.Tensor],
        head_rounds: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """方向 CE + 幅度 L1（hurdle 式），逐面类型记账。"""
        plane_type = plan.get("quad_type")
        # logits 宽 = n_classes+1（0 号"保持"槽）；valid_class_mask 以
        # 盆地数入参，返回 C+1 宽
        valid = valid_class_mask(
            plane_type, head_rounds[0]["refine_logits"].shape[-1] - 1)
        unit_mask = plan["quad_mask"].bool() & (plan["quad_basin"] > 0)
        total = head_rounds[0]["refine_logits"].sum() * 0.0
        n_r = 0
        for h in head_rounds:
            if "refine_logits" not in h:
                continue
            n_r += 1
            total = total + masked_basin_ce(
                h["refine_logits"], plan["quad_basin"], valid, unit_mask)
            dl = h["refine_delta_applied"].float()
            dt_true = plan["quad_delta"].float()
            m = unit_mask.to(dl.dtype)
            total = total + ((dl - dt_true).abs() * m).sum() / m.sum().clamp_min(1.0)
        return total / max(1, n_r)

    def _geom_parts_by_type(
        self,
        pos_final: torch.Tensor,
        pos_dft: torch.Tensor | None,
        plan: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """逐成分面角误差（度）——eval 日志硬要求（v4.4 ②）：
        末轮 τ 对 DFT τ 的有向圆弧残差，按 ①/②③/④ 分开记账。

        ``pos_dft=None``（pairs 协议，无 DFT 坐标）时 τ_DFT 由 plan 的
        预计算标签重建：τ_DFT = μ_{c*} + δ_true（弧度，quad_basin/quad_delta）。
        """
        with torch.no_grad():
            cos_p, sin_p = batch_torsion_cossin(pos_final, plan["quads"])
            if pos_dft is not None:
                cos_d, sin_d = batch_torsion_cossin(
                    pos_dft.float(), plan["quads"])
            else:
                basin = plan["quad_basin"].long()
                # 宽度须容纳最大盆地数（②③ 三盆地），不能只按批内标签峰值
                nc = max(3, int(basin.max().item())) \
                    if bool((basin > 0).any()) else 3
                centers = default_centers(
                    plan["quad_type"].long(), plan.get("quad_ring"),
                    nc, device=basin.device, dtype=torch.float32)
                mu = centers.gather(
                    -1, basin.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                tau_d_lab = mu + plan["quad_delta"].float()
                cos_d, sin_d = torch.cos(tau_d_lab), torch.sin(tau_d_lab)
            tau_p = torch.atan2(sin_p, cos_p)
            tau_d = torch.atan2(sin_d, cos_d)
            err = torch.rad2deg(
                torch.atan2(torch.sin(tau_p - tau_d),
                            torch.cos(tau_p - tau_d))).abs()
            m = plan["quad_mask"].bool()
            if pos_dft is None:
                # 标签重建路径：无盆地标签（−1）的单位 τ_DFT 无意义，掩掉
                m = m & (plan["quad_basin"].long() > 0)
            pt = plan.get("quad_type")
            out: dict[str, float] = {}
            groups = {"conj": [PLANE_CONJ], "spsp": [PLANE_SPSP, PLANE_SP2SP3],
                      "ring": [PLANE_RING]}
            for name, ts in groups.items():
                if pt is None:
                    mm = m
                else:
                    mm = m & torch.stack([(pt == t) for t in ts]).any(0)
                if bool(mm.any()):
                    out[f"tau_err_deg_{name}"] = float(err[mm].mean())
            return out

    # -- steps ------------------------------------------------------------
    def train_step(
        self,
        batch: dict[str, Any],
        accum_scale: float = 1.0,
        do_update: bool = True,
    ) -> dict[str, float]:
        self.model.train()
        batch = self.to_device(batch)
        plan = batch.pop("plan")
        # pairs 协议（§7.3 纯 RDKit 输入）没有 DFT 坐标：pos_dft 缺席或全零
        # 占位（PairsDataset/coupled_collate），一律视为 None——几何监督走
        # plan 预计算的 basin/delta 标签路径。
        pos_dft = batch.pop("pos_dft", None)
        if pos_dft is not None:
            pos_dft = pos_dft.float()
            if not bool(pos_dft.abs().sum() > 0.0):
                pos_dft = None
        batch = {**batch, "targets": self.normalize_targets(batch["targets"])}
        atom_mask = batch["atom_mask"].bool()

        cur = self.curriculum
        if cur.label_prob == 0.0 and cur.mid_prob == 0.0:
            # §7.3 课程定稿：训练输入 100% = RDKit best-of-16 构象，跳过
            # Uni-Mol+ 混合课程（其 SVD/噪声在该协议下恒等无用）。零质心
            # 与 sample_curriculum 出口口径一致。
            pos = batch["pos"].float()
            w = atom_mask.unsqueeze(-1).to(pos.dtype)
            cen = (pos * w).sum(dim=1, keepdim=True) / \
                w.sum(dim=1, keepdim=True).clamp_min(1.0)
            batch["pos"] = (pos - cen) * w
        else:
            if pos_dft is None:
                raise ValueError(
                    "混合课程（label_prob/mid_prob>0）需要 pos_dft；"
                    "pairs 协议请设 label_prob=0、mid_prob=0")
            # 课程采样含 SVD，不进 autocast（fp32）
            batch["pos"] = sample_curriculum(
                batch["pos"].float(), pos_dft, atom_mask, cur)
        pos0 = batch["pos"]          # r=0 校准头的输入构象（课程后）

        with torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        ):
            out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
                self.model, batch, plan, self.n_rounds,
                delta_cond=self.delta_cond,
                detach_inter_rounds=self.detach_inter_rounds,
                final_mask_ratio=self.cfg.mask_ratio,
                final_coord_noise=self.cfg.coord_noise,
                gumbel_tau=self._gumbel_tau(),
            )
            loss, parts = self.criterion(out, batch)
            # r=0 校准头（§6.5 机制门前提）：同一性质头在未修正构象上的
            # 辅助读出；骨干侧 detach 与否是显式声明的配置（r0_detach）。
            if self.r0_calib_w > 0.0:
                aa0 = aa_mask_from_pos(pos0, batch["bond_gt"].bool(), atom_mask)
                out0 = self.model(
                    {**batch, "pos": pos0, "aa_mask": aa0},
                    mask_ratio=0.0, coord_noise=0.0,
                    detach_backbone=self.r0_detach,
                )
                loss_r0 = self.criterion.property_loss(
                    out0["prop"], batch["targets"])
                loss = loss + self.r0_calib_w * loss_r0
                parts["r0_prop"] = float(loss_r0.detach())
            # 防撞（§6.5 防线②）：每轮修正后坐标的单边铰链，仅训练期
            if self.w_clash > 0.0 and pos_rounds:
                clash = sum(
                    clash_loss(pr, batch["atom_class"], atom_mask,
                               batch["spd"], self.clash_dmin)
                    for pr in pos_rounds) / len(pos_rounds)
                loss = loss + self.w_clash * clash
                parts["clash"] = float(clash.detach())
            w_geom = self._geom_weight()
            if pos_rounds:
                geom = self._geometry_loss(pos_rounds, pos_dft, plan, head_rounds)
                loss = loss + w_geom * geom
                parts["geom"] = float(geom.detach())
                with torch.no_grad():
                    qm = plan["quad_mask"]
                    parts["dtau_deg"] = float(
                        torch.rad2deg(dtau_rounds[-1][qm].abs().mean()))
                    if head_rounds and "refine_conf" in head_rounds[-1]:
                        conf = head_rounds[-1]["refine_conf"][qm]
                        parts["dir_conf"] = float(conf.mean())
                    parts.update(self._geom_parts_by_type(
                        pos_rounds[-1], pos_dft, plan))
            else:
                parts["geom"] = 0.0
                parts["dtau_deg"] = 0.0
            parts["w_geom"] = w_geom

        self.scaler.scale(loss * accum_scale).backward()
        if not do_update:
            parts["lr"] = self.scheduler.get_last_lr()[0]
            return parts

        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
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
        self, loader: Iterable[dict[str, Any]], use_ema: bool = True
    ) -> dict[str, Any]:
        """评估 = 推理协议（无课程、无噪声、R 轮修正），附每轮 |Δτ| 诊断。"""
        swap = use_ema and self.ema is not None
        if swap:
            self.ema.copy_to(self.raw_model)
        try:
            self.model.eval()
            loss_sum, loss_n = 0.0, 0
            coord_sq, coord_n = 0.0, 0
            dtau_sum = [0.0] * self.n_rounds
            dtau_cnt = 0
            tau_err = {"conj": [0.0, 0], "spsp": [0.0, 0], "ring": [0.0, 0]}
            conf_sum, conf_cnt = 0.0, 0
            r0_abs, r0_n = 0.0, 0
            preds: list[np.ndarray] = []
            gts: list[np.ndarray] = []
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                # DFT 几何在 = 逐成分面角误差记账（v4.4 硬要求②）；
                # PCQ valid 选择集没有 DFT 几何（零占位），容忍缺省
                pos_dft = batch.pop("pos_dft", None)
                raw_targets = batch["targets"]
                norm = self.normalize_targets(raw_targets)
                batch = {**batch, "targets": norm}
                atom_mask = batch["atom_mask"].bool()
                out, pos_rounds, dtau_rounds, head_rounds = refine_forward(
                    self.model, batch, plan, self.n_rounds,
                    delta_cond=self.delta_cond,
                )
                qm = plan["quad_mask"]
                for r, dr in enumerate(dtau_rounds):
                    dtau_sum[r] += float(dr[qm].abs().sum())
                dtau_cnt += int(qm.sum())
                if head_rounds and "refine_conf" in head_rounds[-1]:
                    conf_sum += float(head_rounds[-1]["refine_conf"][qm].sum())
                    conf_cnt += int(qm.sum())
                has_dft = (
                    pos_dft is not None
                    and bool(plan["quad_mask"].any())
                    and float(pos_dft.abs().sum()) > 0.0
                )
                parts_t: dict[str, float] = {}
                # n_rounds=0（T0 臂）时无修正轮：末态坐标 = 输入坐标
                pos_final = pos_rounds[-1] if pos_rounds else batch["pos"]
                if has_dft:
                    parts_t = self._geom_parts_by_type(
                        pos_final, pos_dft.float(), plan)
                elif (bool(plan["quad_mask"].any())
                      and "quad_basin" in plan
                      and bool((plan["quad_basin"] > 0).any())):
                    # pairs 协议：无 DFT 坐标，τ_DFT 由 plan 盆地标签重建，
                    # tau_err 逐成分记账不缺位（v4.4 硬要求②）
                    parts_t = self._geom_parts_by_type(
                        pos_final, None, plan)
                for k, v in parts_t.items():
                    grp = k.rsplit("_", 1)[-1]
                    tau_err[grp][0] += v * 1.0
                    tau_err[grp][1] += 1
                if has_dft:
                    # r=0 校准头读出（同 ckpt r0-vs-r3 机制门自检的 eval 侧）
                    aa0 = aa_mask_from_pos(batch["pos"].float(),
                                           batch["bond_gt"].bool(), atom_mask)
                    out0 = self.model(
                        {**batch, "aa_mask": aa0},
                        mask_ratio=0.0, coord_noise=0.0,
                        detach_backbone=True,
                    )
                    p0 = out0["prop"].float()
                    p3 = out["prop"].float()
                    if self.standardizer is not None:
                        p0 = self.standardizer.denormalize(p0)
                        p3 = self.standardizer.denormalize(p3)
                    ti = list(getattr(self.criterion.cfg, "target_indices", ()) or ())
                    pp0, pp3, tt = p0, p3, raw_targets
                    if ti and tt.shape[1] > len(ti):
                        cols = torch.as_tensor(ti, device=tt.device)
                        pp0, pp3 = p0.index_select(-1, cols), p3.index_select(-1, cols)
                        tt = tt.index_select(-1, cols)
                    r0_abs += float((pp0 - tt).abs().sum())
                    r0_n += tt.numel()
                loss, _ = self.criterion(out, batch)
                n_b = batch["targets"].shape[0]
                loss_sum += float(loss) * n_b
                loss_n += n_b
                # 全 12 列拼接（列选择统一在汇总后做），DFT 侧 prop 已反归一化
                pred = p3 if has_dft else out["prop"].float()
                if has_dft:
                    pass
                elif self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)
                preds.append(pred.cpu().numpy())
                # gt 必须留原始单位（pred 已反归一化）——之前误存归一化值，
                # val gap_mae 打印恒为 ~mean(gap)（~5400 meV 假象，12-03 抓获）
                gts.append(raw_targets.float().cpu().numpy())
                diff = (out["coord_pred"] - out["coord_target"]).pow(2).sum(-1)
                coord_sq += float((diff * atom_mask).sum())
                coord_n += int(atom_mask.sum())
        finally:
            if swap:
                self.ema.restore(self.raw_model)

        pred = np.concatenate(preds, axis=0)
        gt = np.concatenate(gts, axis=0)
        # prop 头 12 列宽 × target_indices 选列（耦合 gate20k 的列错位教训：
        # 不选列 mae[0] 是 mu 却被打印成 gap_mae）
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
            "dtau_deg_per_round": [
                math.degrees(s / max(1, dtau_cnt)) for s in dtau_sum],
            "dir_conf": conf_sum / max(1, conf_cnt),
            "tau_err_deg_by_type": {
                k: (v[0] / v[1]) for k, v in tau_err.items() if v[1] > 0},
            "r0_mae": (r0_abs / r0_n) if r0_n > 0 else None,
            "n": int(gt.shape[0]),
        }

    # -- checkpoints ------------------------------------------------------
    def _extra_checkpoint_state(self) -> dict[str, Any]:
        return {
            "curriculum": asdict(self.curriculum),
            "n_rounds": self.n_rounds,
            "geom_w0": self.geom_w0,
            "geom_w1": self.geom_w1,
            "delta_cond": self.delta_cond,
            "detach_inter_rounds": self.detach_inter_rounds,
            "gumbel_tau0": self.gumbel_tau0,
            "gumbel_tau1": self.gumbel_tau1,
            "w_clash": self.w_clash,
            "clash_dmin": self.clash_dmin,
            "r0_calib_w": self.r0_calib_w,
            "r0_detach": self.r0_detach,
        }

    def _load_extra_checkpoint_state(self, payload: dict[str, Any]) -> None:
        # 训练侧超参以 chain 脚本显式声明为准（红线 §35），这里只校验一致性
        for key in ("n_rounds", "delta_cond"):
            if key in payload and payload[key] != getattr(self, key):
                raise ValueError(
                    f"checkpoint 的 {key}={payload[key]} 与本次启动 "
                    f"{getattr(self, key)} 不一致——按红线显式对齐后再 resume")
