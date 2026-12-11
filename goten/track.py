"""轨道 B：GotenNet + 内坐标注入 + 盆地修正头（§6.3/§6.4，全量几何修正架构）。

组成：

1. **fork 骨干**（vendor/gotennet，MIT）：节点输入嵌入注入内坐标特征
   （键长 RBF / 键角 (cos,sin) / 面角 (cos,sin)，demol.icfeat 词表，
   §6.3 改造点 1，zero-init 投影不冲击官方 warm start 权重）。
2. **闭环驱动** ``GotenTrack.forward``：R 轮共享权重迭代——每轮手术后
   重算半径图 edge_index/edge_diff/edge_vec + 内坐标特征
   （§6.3 改造点 3），坐标侧修正复用 corrector.apply_corrections
   （Rodrigues 手术，键长键角精确保持）。
3. **修正头挂载**（§6.3 改造点 4）：读末层 (h, X)——按键四元组汇聚
   端点表示，X 经不变性压缩（各球谐分量模长）后与 h 拼接，进
   geomhead.BasinRefineHead（方向盆地分类 × 幅度偏移 + ST-Gumbel
   硬前向，与 DeMol 轨共享同一套头与损失词表）。
4. **性质头**：修正后几何上的池化 MLP（Δε/gap 单目标；rMD17 能量/力
   后续接 gotennet 原配输出头）。

依赖 torch_geometric（fork 需要）；未装 TG 的机器上本模块仍可导入，
仅在构建/前向时抛清晰错误。
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from demol.corrector import apply_corrections, batch_torsion_cossin
from demol.geomhead import (
    N_PLANE_TYPES,
    BasinRefineHead,
    default_centers,
    valid_class_mask,
)
from demol.icfeat import ATOM_IC_WIDTH, atom_ic_features

__all__ = [
    "GotenTrackConfig",
    "GotenTrack",
    "build_goten_track",
    "vendor_importable",
]

_VENDOR_PKG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "vendor", "gotennet")


def vendor_importable() -> bool:
    """fork 骨干的依赖（torch_geometric 等）是否可用。"""
    try:
        import torch_geometric  # noqa: F401
        return True
    except Exception:
        return False


def _import_gotennet():
    if _VENDOR_PKG not in sys.path:
        sys.path.insert(0, _VENDOR_PKG)
    try:
        import torch_geometric  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "轨道 B 需要 torch_geometric（fork 的 GotenNet 依赖）："
            "pip install torch-geometric，或在服务器 venv 运行"
        ) from e
    from gotennet.models.components.layers import Distance
    from gotennet.models.representation.gotennet import GotenNetWrapper
    return Distance, GotenNetWrapper


def _fresh_backbone(n_atom_basis: int = 128, n_interactions: int = 4,
                    n_ic_feats: int = 0, max_num_neighbors: int = 32):
    """新建 GotenNet 骨干。

    注意用内层 ``GotenNet`` 而不是 ``GotenNetWrapper``：GotenTrack 以
    ``(z, edge_index, edge_diff, edge_vec, ic_feats=...)`` 直接调骨干，
    这是 GotenNet.forward 的签名；wrapper 的 forward 是 mapping 风格，
    且其内部 Distance 与 GotenTrack 自备的重复。另：vendor 版
    GotenNet.__init__ 的 cutoff_fn 无默认值，必须显式给 CosineCutoff。
    max_num_neighbors 参数仅为调用点兼容而保留（wrapper 层概念，这里不用）。
    """
    _import_gotennet()
    from gotennet.models.components.layers import CosineCutoff
    from gotennet.models.representation.gotennet import GotenNet
    return GotenNet(
        n_atom_basis=n_atom_basis, n_interactions=n_interactions,
        n_ic_feats=n_ic_feats, cutoff_fn=CosineCutoff(cutoff=5.0))


# atom_class（features.ATOM_VOCAB 序）-> 原子序数 Z；OTHER 占位 C
_CLASS_TO_Z = (1, 6, 7, 8, 9, 6, 5, 14, 15, 16, 17, 35, 53, 34)


@dataclass
class GotenTrackConfig:
    """轨道 B 修正栈超参（§6.3/§6.4；骨干本体超参走 gotennet 自己的配置）。"""

    n_targets: int = 1           # Δε / gap 单目标（训练前自行标准化）
    n_ic_rbf: int = 16           # 键长 RBF 基数（icfeat）
    head_hidden: int = 256       # 修正头隐藏宽
    n_classes: int = 3           # C_max（②③ 三分类）
    mag_limit_deg: float = 60.0  # 单轮 Δ 限幅 ±60°（§6.5；δ 回归域 ±30° 不变）
    max_neighbors: int = 32      # 半径图邻居上限（GotenNetWrapper 同默认）
    max_dtau_deg: float = 60.0   # 单轮合成限幅 clip(wrap(τ_target−τ_r), ±60°)
    detach_inter_rounds: bool = False   # §6.5 梯度红线：默认全程可微


class GotenTrack(nn.Module):
    """GotenNet 闭环修正栈。构造需一个 fork GotenNet（带 ic_proj）实例。"""

    def __init__(self, backbone: nn.Module, cfg: GotenTrackConfig | None = None):
        super().__init__()
        self.cfg = cfg or GotenTrackConfig()
        self.backbone = backbone
        d = backbone.n_atom_basis
        lmax = getattr(backbone, "lmax", None)
        if lmax is None:
            lmax = backbone.sphere.l
        equi_dim = ((int(lmax) + 1) ** 2) - 1
        # X 不变性压缩（§6.3.4）：各球谐分量模长 -> d
        self.x_inv = nn.Sequential(
            nn.Linear(equi_dim, d), nn.SiLU(), nn.Linear(d, d))
        # 每 quad 端点特征宽 = [h; x_inv] 每端 2d
        self.head = BasinRefineHead(
            2 * d, self.cfg.head_hidden, self.cfg.n_classes,
            N_PLANE_TYPES, self.cfg.mag_limit_deg)
        # 性质头：修正后几何上的池化读出（mean h + mean X-norm）
        self.prop_head = nn.Sequential(
            nn.Linear(2 * d, d), nn.SiLU(),
            nn.Linear(d, self.cfg.n_targets))
        Distance, _ = _import_gotennet()
        self.distance = Distance(
            backbone.cutoff, max_num_neighbors=self.cfg.max_neighbors, loop=True)
        self.register_buffer(
            "class_to_z", torch.tensor(_CLASS_TO_Z, dtype=torch.long))
        self.max_dtau = math.radians(self.cfg.max_dtau_deg)

    # -- helpers ------------------------------------------------------------
    def _flat(self, batch: dict[str, torch.Tensor]):
        """dense batch -> 紧凑扁平 (z,pos,batch_vec)：只含真实原子。

        必须把 padding 原子排除在半径图之外：padding 全挤在坐标原点，
        会在 Distance 里产生大量"不同索引、零距离"的边，GotenNet.forward
        里 edge_vec/r0 对非自环零长边是 0/0=NaN（只豁免了自环）。
        返回 (z_flat[ΣN], pos_flat[ΣN,3], batch_vec[ΣN],  dense pos, atom_mask)。
        """
        b, n, _ = batch["pos"].shape
        atom_mask = batch["atom_mask"].bool()
        pos = batch["pos"].float()
        if "z" in batch:
            z = batch["z"].long()
        else:
            z = self.class_to_z[
                batch["atom_class"].long().clamp(0, len(_CLASS_TO_Z) - 1)]
        z_flat = z[atom_mask]
        pos_flat = pos[atom_mask]
        batch_vec = torch.arange(
            b, device=pos.device).view(-1, 1).expand(b, n)[atom_mask]
        return z_flat, pos_flat, batch_vec, pos, atom_mask

    def _ic_flat(self, pos, batch, plan, atom_mask=None):
        ic = atom_ic_features(
            pos, batch["bond_idx"].long(), batch["bond_mask"].bool(),
            batch["atom_mask"].bool(),
            quads=plan.get("quads"), quad_mask=plan.get("quad_mask"),
            n_rbf=self.cfg.n_ic_rbf)
        if atom_mask is None:
            atom_mask = batch["atom_mask"].bool()
        return ic[atom_mask]          # 紧凑 [ΣN, W]，与 _flat 对齐

    def _x_norms(self, X: torch.Tensor) -> torch.Tensor:
        """[ΣN, equi_dim, hidden] -> 各分量模长 [ΣN, equi_dim]（不变量）。"""
        return X.norm(dim=-1)

    def _pool(self, x_flat, batch_vec, n_graphs):
        """flat [ΣN, D] -> [B, D] 均值（分子内节点归一）。"""
        d = x_flat.shape[-1]
        acc = x_flat.new_zeros(n_graphs, d)
        acc.index_add_(0, batch_vec, x_flat)
        cnt = x_flat.new_zeros(n_graphs)
        cnt.index_add_(0, batch_vec, torch.ones_like(batch_vec, dtype=x_flat.dtype))
        return acc / cnt.clamp_min(1.0).unsqueeze(-1)

    def _unpool(self, x_flat, batch):
        """紧凑 [ΣN_real, D] -> dense [B, N, D]（padding 位 0）。"""
        b, n = batch["atom_mask"].shape
        d = x_flat.shape[-1]
        out = x_flat.new_zeros(b, n, d)
        mask = batch["atom_mask"].bool()
        out[mask] = x_flat
        return out

    def _head_forward(self, h_d, xi_d, pos, batch, plan, gumbel_tau):
        """(h, X) dense -> 每 quad 特征 -> BasinRefineHead。"""
        quads = plan["quads"].long()
        quad_mask = plan["quad_mask"].bool()
        b = pos.shape[0]
        ar = torch.arange(b, device=pos.device).unsqueeze(1)
        g = torch.cat([h_d, xi_d], dim=-1)               # (B,N,2d)
        gq = torch.cat([g[ar, quads[..., i]] for i in range(4)], dim=-1)
        with torch.no_grad():
            cos_t, sin_t = batch_torsion_cossin(pos, quads)
        plane_type = plan.get("quad_type")
        if plane_type is None:
            plane_type = torch.zeros_like(quad_mask, dtype=torch.long) + 2
        type_oh = F.one_hot(
            plane_type.clamp(0, N_PLANE_TYPES), N_PLANE_TYPES + 1,
        )[..., 1:].to(gq.dtype)
        centers = default_centers(
            plane_type, plan.get("quad_ring"), self.cfg.n_classes,
            device=pos.device, dtype=torch.float32)
        valid = valid_class_mask(plane_type, self.cfg.n_classes)
        feat = torch.cat([
            gq, cos_t.unsqueeze(-1).to(gq.dtype),
            sin_t.unsqueeze(-1).to(gq.dtype), type_oh], dim=-1)
        dtau, info = self.head(
            feat, cos_t, sin_t, centers, valid,
            gumbel_tau=gumbel_tau, unit_mask=quad_mask)
        return dtau, info

    # -- 主循环 -------------------------------------------------------------
    def forward(
        self,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor],
        n_rounds: int = 3,
        *,
        gumbel_tau: float = 0.0,
        detach_inter_rounds: bool | None = None,
        r0_only: bool = False,
    ) -> dict[str, Any]:
        """R 轮闭环修正 + 末轮性质读出。返回 dict（prop/pos_rounds/...）。

        ``r0_only`` = rounds=0 对照臂（未修正构象直读）。
        """
        if detach_inter_rounds is None:
            detach_inter_rounds = self.cfg.detach_inter_rounds
        z_flat, pos_flat, batch_vec, pos, atom_mask = self._flat(batch)
        pos_rounds: list[torch.Tensor] = []
        dtau_rounds: list[torch.Tensor] = []
        head_rounds: list[dict[str, torch.Tensor]] = []
        rounds = 0 if r0_only else n_rounds
        for r in range(rounds):
            edge_index, edge_diff, edge_vec = self.distance(pos_flat, batch_vec)
            ic = self._ic_flat(pos, batch, plan, atom_mask)
            h, X = self.backbone(
                z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
            h_d = self._unpool(h, batch)
            xi_d = self._unpool(self.x_inv(self._x_norms(X)), batch)
            dtau, info = self._head_forward(
                h_d, xi_d, pos, batch, plan, gumbel_tau)
            dtau = dtau.clamp(-self.max_dtau, self.max_dtau)
            pos = apply_corrections(pos, plan, {"dtau": dtau}, atom_mask)
            pos_flat = pos[atom_mask]        # 紧凑表示：与 _flat 口径一致
            pos_rounds.append(pos)
            dtau_rounds.append(dtau)
            head_rounds.append(info)
            if detach_inter_rounds and r < rounds - 1:
                pos = pos.detach()
                pos_flat = pos_flat.detach()
        # ---- 末轮（性质损失只算在末轮修正后几何上，§6.5）----
        edge_index, edge_diff, edge_vec = self.distance(pos_flat, batch_vec)
        ic = self._ic_flat(pos, batch, plan, atom_mask)
        h, X = self.backbone(
            z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
        xi = self.x_inv(self._x_norms(X))   # 压缩到 d，与 prop_head(2d) 对齐
        graph = torch.cat([
            self._pool(h, batch_vec, pos.shape[0]),
            self._pool(xi, batch_vec, pos.shape[0]),
        ], dim=-1)
        prop = self.prop_head(graph)
        out: dict[str, Any] = {
            "prop": prop, "pos_final": pos, "pos_rounds": pos_rounds,
            "dtau_rounds": dtau_rounds, "head_rounds": head_rounds,
        }
        if head_rounds:
            for k, v in head_rounds[-1].items():
                out[k] = v
        return out


def build_goten_track(
    representation_ckpt: str | None = None,
    cfg: GotenTrackConfig | None = None,
    device: str = "cpu",
) -> GotenTrack:
    """工厂：从 fork 构造 GotenTrack，可 warm start HF/官方 ckpt（§6.3.5）。

    ``representation_ckpt`` 给了就 ``load_from_checkpoint(strict=False)``
    ——ic_proj/x_inv/修正头不在官方权重里，缺键容忍；ic_proj zero-init
    起步恒等（不冲击预训练骨干），修正头独立随机起步。
    """
    cfg = cfg or GotenTrackConfig()
    _, GotenNetWrapper = _import_gotennet()
    n_ic = ATOM_IC_WIDTH(cfg.n_ic_rbf)
    if representation_ckpt:
        backbone = GotenNetWrapper.load_from_checkpoint(
            representation_ckpt, device=device, strict=False,
            n_ic_feats=n_ic)
    else:
        backbone = _fresh_backbone(n_ic_feats=n_ic)
    return GotenTrack(backbone, cfg)
