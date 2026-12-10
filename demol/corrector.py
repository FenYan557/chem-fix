"""Coupled conformation corrector（耦合构象修正器，设计见 `耦合修正器设计.md` v2）。

三件套：

1. :class:`ConformerCorrector` —— 10–20M 的重原子图 GNN（消息传递 + virtual node），
   每轮输出三类限幅修正：每根可旋转键 Δτ（tanh×±30°）、每根非环键 Δr（tanh×±0.1 Å）、
   每个树键参照键角 Δθ（tanh×±5°）。三个头的最后一层全部 zero-init（v2 第 1 条：
   起步 = 恒等修正，可直接 warm start 已有骨干而不破坏它）。
2. :func:`apply_corrections` —— 可微几何重建。离线手术计划
   （`scripts/data/build_surgery_plans.py` 生成：旋转键四元组、子树掩码、BFS 深度序）
   + 纯张量 Rodrigues 复合。铁律：全程 tensor 可微，梯度断即死。
3. :func:`correct_conformation` —— T 轮迭代驱动（共享权重，按 RNN 展开）。
   v2 第 3 条：轮间 pos detach（砍掉二阶梯度路径省显存）；最后一轮到 gap loss
   的梯度通路必须活着——本实现里最后一轮 apply 的输入 pos 是 detach 的，
   但 delta 张量本身带梯度，gap loss → pos_T → Δ（最后一轮）→ 头/GNN 参数
   的通路完整。

与已证伪路线的区别（设计文档"失败史"表）：预训练期耦合（非 §19 外部矫正）、
内坐标参数化 + 解析重建（非 §28 原始坐标回归，输出恒为化学合法构象）、
gap loss 穿透（非 §25/26 纯几何监督）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import N_ATOM_CLASSES, N_BOND_CLASSES

__all__ = [
    "CorrectorConfig",
    "ConformerCorrector",
    "apply_corrections",
    "apply_xyz",
    "correct_conformation",
    "batch_torsion_cossin",
    "batch_angle_cos",
    "batch_internal_coords",
    "PLAN_ARRAYS",
    "V2_ARRAYS",
    "load_plan_arrays",
    "plan_row",
    "collate_plans",
    "check_plan_order",
]


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
@dataclass
class CorrectorConfig:
    """修正器超参（默认 dim=256 / 14 层 ≈ 10M 参数，以 verify 脚本参数普查为准）。"""

    dim: int = 256
    n_layers: int = 14
    n_rbf: int = 32
    cutoff: float = 5.0             # RBF 距离编码截断（Å）
    max_dtau_deg: float = 30.0      # 每轮每根可旋转键的限幅（±30°）
    max_dr: float = 0.1             # 每轮每根非环键键长限幅（±0.1 Å）
    max_dtheta_deg: float = 5.0     # 每轮每个参照键角限幅（±5°）
    # A/B 对照臂（scripts/train/train_corrector_geo.py）：
    # "torsion" = Δτ/Δr/Δθ + Rodrigues 重建（耦合主线设计）；
    # "xyz"     = 每原子 Δxyz 回归（Uni-Mol+ 式 / §28 参数化）。
    # 两臂共用同一主干；唯一变量 = 输出头参数化。
    head_type: str = "torsion"
    max_dxyz: float = 0.5           # xyz 臂每轮每原子限幅（Å）
    # 只修二面角（12-02 探针期间用户拍板）：砍掉 Δr/Δθ 头与对应重建 op。
    # 依据：训练损失分解 blen≈1e-4 / angle≈2e-3 vs tau≈0.7（监督信号≈0，
    # §33 归因：键长键角本来就对）；Rodrigues 刚性旋转结构上保 r/θ，
    # 不需要"锚定"头。附带收益：stretch/angle 是 apply 循环里 op 数最大
    # 的部分（~20+/分子 vs quad ~3.5），砍掉后串行 kernel 数降一个量级。
    # 默认值 False 保持既有行为（旧 checkpoint 可无损 resume）。
    torsions_only: bool = False
    n_atom_types: int = N_ATOM_CLASSES
    n_bond_types: int = N_BOND_CLASSES

    @property
    def max_dtau(self) -> float:
        return float(np.radians(self.max_dtau_deg))

    @property
    def max_dtheta(self) -> float:
        return float(np.radians(self.max_dtheta_deg))
# --------------------------------------------------------------------------
# batched geometry helpers（符号约定与 scripts/eval/torsion_surgery.py 一致）
# --------------------------------------------------------------------------
def batch_torsion_cossin(pos: torch.Tensor, quads: torch.Tensor):
    """pos (B,N,3), quads (B,Q,4)=(a,f,r,d) -> (cos τ, sin τ) 各 (B,Q)。

    τ = atan2(cross(b1,v)·w, v·w)，b1 = (r−f) 单位向量，
    v/w 为 a−f、d−r 去掉轴向分量（同 torsion_surgery.dihedral）。
    """
    ar = torch.arange(pos.shape[0], device=pos.device)
    p = pos[ar.view(-1, 1, 1), quads]                     # (B,Q,4,3)
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1n = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    x = (v * w).sum(-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(-1)
    # 先 clamp 再 sqrt：反过来（sqrt 后 clamp）在零点会出 0·inf=NaN
    # （sqrt 的反向 1/(2√0)=inf 被 clamp 的 0 梯度截断时相乘），padding
    # 四元组恰好是零点——同 _safe_norm 的坑。
    nrm = (x.square() + y.square()).clamp_min(1e-16).sqrt()
    return x / nrm, y / nrm


def batch_angle_cos(pos: torch.Tensor, triples: torch.Tensor) -> torch.Tensor:
    """pos (B,N,3), triples (B,K,3)=(i,j,k)，j 为顶点 -> cos ∠(i,j,k) (B,K)。"""
    ar = torch.arange(pos.shape[0], device=pos.device).unsqueeze(1)
    pi = pos[ar, triples[..., 0]]
    pj = pos[ar, triples[..., 1]]
    pk = pos[ar, triples[..., 2]]
    u = F.normalize(pi - pj, dim=-1)
    v = F.normalize(pk - pj, dim=-1)
    return (u * v).sum(-1)


def _safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """零点可微的 L2 范数。``.norm()`` 在零向量处反向是 0/0=NaN，
    经 0·NaN=NaN 规则会把 NaN 撒向整个计算图（padding 位恰好是零向量）；
    clamp 后 sqrt 在零点梯度为 0，非零处数值与 .norm() 完全一致。"""
    return x.square().sum(dim).clamp_min(1e-24).sqrt()


def batch_internal_coords(pos: torch.Tensor, plan: dict[str, torch.Tensor]):
    """当前几何的内坐标（几何辅助监督的预测侧；标签侧由离线双侧 cache 算）。

    返回 dict：``tau`` (B,Q,2) 单位 (cos,sin)、``blen`` (B,S)、``angle_cos`` (B,K)。
    不做 detach——调用方决定梯度边界（轮间监督用 detach 的 pos 算，
    最后一轮可直接挂在活梯度图上）。
    """
    cos_t, sin_t = batch_torsion_cossin(pos, plan["quads"])
    ar = torch.arange(pos.shape[0], device=pos.device).unsqueeze(1)
    st = plan["stretch"]
    blen = _safe_norm(pos[ar, st[..., 1]] - pos[ar, st[..., 0]])
    return {
        "tau": torch.stack([cos_t, sin_t], dim=-1),
        "blen": blen,
        "angle_cos": batch_angle_cos(pos, plan["angles"]),
    }
# --------------------------------------------------------------------------
# corrector GNN（消息传递 + virtual node）
# --------------------------------------------------------------------------
class RBF(nn.Module):
    def __init__(self, n_rbf: int = 32, cutoff: float = 5.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, n_rbf))
        self.gamma = (n_rbf / cutoff) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:  # (E,) -> (E,n_rbf)
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers.view(1, -1)).square())


class MPLayerVN(nn.Module):
    """一层消息传递 + virtual node 全局汇聚/广播（两轮 MP 即全图通信）。

    ``update_vn=False``（只用于最后一层）：跳过 vn 写回。末层 vn 更新不会
    被任何下游读取——留着它纯属浪费计算，且这些"存在但无梯度"的参数会
    直接触发 DDP 的 unused-parameters 报错（4 卡冒烟实测抓获）。
    """

    def __init__(self, dim: int, n_rbf: int, cutoff: float, n_bond_types: int,
                 update_vn: bool = True):
        super().__init__()
        self.update_vn = update_vn
        self.rbf = RBF(n_rbf, cutoff)
        self.bond_emb = nn.Embedding(n_bond_types, dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * dim + n_rbf, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.node_norm = nn.LayerNorm(dim)
        if update_vn:
            self.vn_mlp = nn.Sequential(
                nn.Linear(2 * dim, dim), nn.SiLU(),
                nn.Linear(dim, dim),
            )
            self.vn_norm = nn.LayerNorm(dim)

    def forward(self, h, vn, pos_flat, src, dst, edge_bond_class,
                batch_of_node, inv_deg, inv_ngraph, node_mask):
        d = (pos_flat[src] - pos_flat[dst]).norm(dim=-1)
        m = self.edge_mlp(torch.cat([
            h[src], h[dst], self.bond_emb(edge_bond_class), self.rbf(d),
        ], dim=-1))
        # autocast 下 m 是 bf16 而 h 保持 fp32（Embedding/LayerNorm 不走
        # autocast），zeros 必须跟 m 的 dtype，否则 index_add_ 类型不匹配
        agg = torch.zeros(h.shape, dtype=m.dtype,
                          device=h.device).index_add_(0, dst, m) * inv_deg
        h = self.node_norm(h + self.node_mlp(
            torch.cat([h, agg, vn[batch_of_node]], dim=-1)))
        if not self.update_vn:
            return h, vn
        # padding 原子在更新后会带上 vn 的非零贡献，汇聚进 virtual node 前必须清零
        h_valid = h * node_mask
        pooled = torch.zeros_like(vn).index_add_(0, batch_of_node, h_valid) * inv_ngraph
        vn = self.vn_norm(vn + self.vn_mlp(torch.cat([vn, pooled], dim=-1)))
        return h, vn


def _zero_head(d_in: int, d_hidden: int) -> nn.Sequential:
    """MLP 头，最后一层 zero-init（起步 = 恒等修正，v2 第 1 条）。"""
    head = nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.SiLU(),
        nn.Linear(d_hidden, d_hidden), nn.SiLU(),
        nn.Linear(d_hidden, 1),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ConformerCorrector(nn.Module):
    """单轮修正器：dense batch（与 qm9_collate 对齐）+ 手术计划 -> 三类限幅修正量。

    返回 dict：``dtau`` (B,Q) 弧度、``dr`` (B,S) Å、``dtheta`` (B,K) 弧度，
    padding 位严格为 0（zero-init + mask 双保险，起步时全体为 0 = 恒等）。
    """

    def __init__(self, cfg: CorrectorConfig | None = None):
        super().__init__()
        self.cfg = cfg or CorrectorConfig()
        d = self.cfg.dim
        self.z_emb = nn.Embedding(self.cfg.n_atom_types, d)
        nn.init.normal_(self.z_emb.weight, std=0.02)
        self.vn0 = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList([
            MPLayerVN(d, self.cfg.n_rbf, self.cfg.cutoff, self.cfg.n_bond_types,
                      update_vn=(i < self.cfg.n_layers - 1))
            for i in range(self.cfg.n_layers)
        ])
        # 头部几何标量特征（cosτ/sinτ/键长/键角cos）输入处 detach：
        # v2 第 3 条砍轮间二阶梯度 + torsion2 的教训（近共线四元组归一化
        # 的反向不稳定）。头部梯度经 h（未 detach）回流，通路不受影响。
        # 头创建保持在主干之后：同 seed 下两臂主干初始化逐参数一致
        # （A/B 唯一变量 = 输出头参数化）。
        if self.cfg.head_type == "xyz":
            # 对照臂：每原子 Δxyz 回归（tanh 限幅 ±max_dxyz/轮，zero-init）。
            self.head_dxyz = nn.Sequential(
                nn.Linear(d, d), nn.SiLU(),
                nn.Linear(d, d), nn.SiLU(),
                nn.Linear(d, 3),
            )
            nn.init.zeros_(self.head_dxyz[-1].weight)
            nn.init.zeros_(self.head_dxyz[-1].bias)
        elif self.cfg.head_type == "torsion":
            self.head_dtau = _zero_head(4 * d + 3, d)
            if not self.cfg.torsions_only:
                self.head_dr = _zero_head(2 * d + 1, d)
                self.head_dtheta = _zero_head(3 * d + 1, d)
        else:
            raise ValueError(f"未知 head_type: {self.cfg.head_type!r}")

    def _encode(
        self,
        pos: torch.Tensor,           # (B,N,3) 当前构象
        atom_class: torch.Tensor,    # (B,N) long
        atom_mask: torch.Tensor,     # (B,N) bool
        bond_idx: torch.Tensor,      # (B,M,2) long
        bond_mask: torch.Tensor,     # (B,M) bool
        bond_class: torch.Tensor,    # (B,M) long
    ) -> torch.Tensor:
        """主干：原子/键嵌入 + 消息传递 + virtual node -> h (B,N,d)。
        两个输出头臂共用（从 forward 中机械抽出，torsion 路径行为不变）。"""
        cfg = self.cfg
        b, n, _ = pos.shape
        device = pos.device
        node_mask = atom_mask.reshape(-1).bool()
        node_mask_f = node_mask.unsqueeze(-1).float()
        off = (torch.arange(b, device=device) * n).view(b, 1, 1)
        edges = (bond_idx.long() + off)[bond_mask.bool()]         # (E,2)
        ebc = bond_class.long()[bond_mask.bool()].clamp(0, cfg.n_bond_types - 1)
        src = torch.cat([edges[:, 0], edges[:, 1]])
        dst = torch.cat([edges[:, 1], edges[:, 0]])
        ebc = torch.cat([ebc, ebc])
        deg = torch.zeros(b * n, device=device).index_add_(
            0, dst, torch.ones_like(dst, dtype=torch.float32))
        inv_deg = (deg.clamp(min=1.0).reciprocal()
                   * node_mask.float()).unsqueeze(-1)
        batch_of_node = (torch.arange(b, device=device)
                         .view(b, 1).expand(b, n).reshape(-1))
        inv_ngraph = (atom_mask.float().sum(dim=1).clamp(min=1.0)
                      .reciprocal().unsqueeze(-1))                # (B,1)

        h = self.z_emb(atom_class.long().reshape(-1)
                       .clamp(0, cfg.n_atom_types - 1))
        h = h * node_mask_f
        vn = self.vn0.unsqueeze(0).expand(b, -1).contiguous()
        pos_flat = pos.reshape(b * n, 3)
        for layer in self.layers:
            h, vn = layer(h, vn, pos_flat, src, dst, ebc,
                          batch_of_node, inv_deg, inv_ngraph, node_mask_f)
            h = h * node_mask_f
        return h.view(b, n, -1)

    def forward(
        self,
        pos: torch.Tensor,           # (B,N,3) 当前构象
        atom_class: torch.Tensor,    # (B,N) long
        atom_mask: torch.Tensor,     # (B,N) bool
        bond_idx: torch.Tensor,      # (B,M,2) long
        bond_mask: torch.Tensor,     # (B,M) bool
        bond_class: torch.Tensor,    # (B,M) long
        plan: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        b, n, _ = pos.shape
        device = pos.device
        h = self._encode(pos, atom_class, atom_mask,
                         bond_idx, bond_mask, bond_class)

        if cfg.head_type == "xyz":
            dxyz = torch.tanh(self.head_dxyz(h)) * cfg.max_dxyz
            dxyz = dxyz * atom_mask.unsqueeze(-1).float()
            return {"dxyz": dxyz}

        ar = torch.arange(b, device=device).unsqueeze(1)
        pos_g = pos.detach()  # 头部几何标量特征不参与反向（见上注）

        quads = plan["quads"]                                     # (B,Q,4)
        cos_t, sin_t = batch_torsion_cossin(pos_g, quads)
        len_fr = (pos_g[ar, quads[..., 2]] - pos_g[ar, quads[..., 1]]).norm(dim=-1)
        feat_t = torch.cat([
            h[ar, quads[..., 0]], h[ar, quads[..., 1]],
            h[ar, quads[..., 2]], h[ar, quads[..., 3]],
            torch.stack([cos_t, sin_t, len_fr], dim=-1),
        ], dim=-1)
        dtau = torch.tanh(self.head_dtau(feat_t).squeeze(-1)) * cfg.max_dtau
        dtau = dtau * plan["quad_mask"].float()

        if cfg.torsions_only:
            return {"dtau": dtau}

        st = plan["stretch"]                                      # (B,S,2)
        len_pc = (pos_g[ar, st[..., 1]] - pos_g[ar, st[..., 0]]).norm(dim=-1)
        feat_r = torch.cat([
            h[ar, st[..., 0]], h[ar, st[..., 1]], len_pc.unsqueeze(-1),
        ], dim=-1)
        dr = torch.tanh(self.head_dr(feat_r).squeeze(-1)) * cfg.max_dr
        dr = dr * plan["stretch_mask"].float()

        ang = plan["angles"]                                      # (B,K,3)
        cos_a = batch_angle_cos(pos_g, ang)
        feat_a = torch.cat([
            h[ar, ang[..., 0]], h[ar, ang[..., 1]], h[ar, ang[..., 2]],
            cos_a.unsqueeze(-1),
        ], dim=-1)
        dtheta = torch.tanh(self.head_dtheta(feat_a).squeeze(-1)) * cfg.max_dtheta
        dtheta = dtheta * plan["angle_mask"].float()

        return {"dtau": dtau, "dr": dr, "dtheta": dtheta}
# --------------------------------------------------------------------------
# differentiable reconstruction（Rodrigues + 子树掩码，BFS 深度序由计划保证）
# --------------------------------------------------------------------------
def _rotate_subtree(pos, pivot, axis, theta, sub, op_mask):
    """绕过 pivot（(B,3)）、方向 axis（单位向量 (B,3)）的轴转 theta（弧度，(B,)）。

    与 torsion_surgery.rotate_points 同一公式同一符号约定：
    对二面角四元组 (a,f,r,d)，axis=normalize(r−f)、sub=subtree(r) 时，
    +theta 使 τ 增加 theta（surgery 1e-11° 残差已验证该约定）。
    """
    b, n, _ = pos.shape
    th = (theta * op_mask.float()).view(b, 1, 1)
    cos, sin = torch.cos(th), torch.sin(th)
    p = pos - pivot.unsqueeze(1)
    ax = axis.unsqueeze(1)
    up = (ax * p).sum(-1, keepdim=True)
    rot = p * cos + torch.cross(ax.expand_as(p), p, dim=-1) * sin \
        + ax * up * (1.0 - cos)
    cand = pivot.unsqueeze(1) + rot
    return torch.where(sub.unsqueeze(-1), cand, pos)


def apply_corrections(
    pos: torch.Tensor,
    plan: dict[str, torch.Tensor],
    deltas: dict[str, torch.Tensor],
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """把三类修正量翻译成坐标。全程可微（梯度只被 op_mask/sub 掩码截断）。

    作用顺序 = 键长伸缩 → 键角弯曲 → 二面角旋转，各自按 BFS 深度升序
    （离线计划已排序）：浅层操作整体搬动深层子树，深层操作用更新后的
    坐标现算转轴/方向，已设好的自由度不会被后续操作扰动——与
    torsion_surgery.py 的逐项验证逻辑同构。

    torsions_only 模式下 deltas 只含 ``dtau``，stretch/angle 两段循环
    直接跳过（它们正是串行 op 数的大头，见 CorrectorConfig 注释）。
    """
    b, n, _ = pos.shape
    ar = torch.arange(b, device=pos.device)
    new = pos

    stretch, angles, quads = plan["stretch"], plan["angles"], plan["quads"]

    # 1) 键长：非环树键 (p->c)，subtree(c) 沿键轴平移 dr（+dr = 拉长）
    for s in range(stretch.shape[1] if "dr" in deltas else 0):
        p, c = stretch[:, s, 0], stretch[:, s, 1]
        u = F.normalize(new[ar, c] - new[ar, p], dim=-1)          # (B,3)
        mag = (deltas["dr"][:, s] * plan["stretch_mask"][:, s].float()).view(b, 1, 1)
        m = (plan["stretch_sub"][:, s] & atom_mask).unsqueeze(-1).float()
        new = new + m * (mag * u.unsqueeze(1))

    # 2) 键角：参照角 (i,j,k)，j 顶点、k 是 j 的树子节点，subtree(k) 绕
    #    过 j、垂直于 (i,j,k) 平面的轴转 dtheta。正方向由轴定义
    #    u = normalize(cross(p_i−p_j, p_k−p_j)) 固定；verify 脚本实测核对。
    for k in range(angles.shape[1] if "dtheta" in deltas else 0):
        i, j, kk = angles[:, k, 0], angles[:, k, 1], angles[:, k, 2]
        pi, pj, pk = new[ar, i], new[ar, j], new[ar, kk]
        cr = torch.cross(pi - pj, pk - pj, dim=-1)
        cr_norm = _safe_norm(cr)   # 零点可微（_safe_norm 注释：0·NaN 污染）
        u = cr / (cr_norm.unsqueeze(-1) + 1e-12)
        # 近共线角（cross≈0，转轴未定义）：该 op 退化为恒等，
        # 防止零范数转轴下 rot=p·cosθ 的坐标收缩
        valid = (cr_norm > 1e-6) & plan["angle_mask"][:, k]
        new = _rotate_subtree(new, pj, u, deltas["dtheta"][:, k],
                              plan["angle_sub"][:, k] & atom_mask, valid)

    # 3) 二面角：四元组 (a,f,r,d)，subtree(r) 绕轴 f->r 转 dtau
    for q in range(quads.shape[1]):
        f, r = quads[:, q, 1], quads[:, q, 2]
        u = F.normalize(new[ar, r] - new[ar, f], dim=-1)
        new = _rotate_subtree(new, new[ar, f], u, deltas["dtau"][:, q],
                              plan["quad_sub"][:, q] & atom_mask,
                              plan["quad_mask"][:, q])
    return new


def apply_xyz(
    pos: torch.Tensor,
    dxyz: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """xyz 对照臂的"重建"：pos + Δxyz（mask 外不动）。

    与 torsion 臂的 apply_corrections 对照：这里不做任何几何约束，
    坐标可自由漂移——正是 §28 坍缩风险所在，A/B 实验要测的就是这个。
    """
    return pos + dxyz * atom_mask.unsqueeze(-1).to(pos.dtype)


def correct_conformation(
    model: ConformerCorrector,
    pos: torch.Tensor,
    atom_class: torch.Tensor,
    atom_mask: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_mask: torch.Tensor,
    bond_class: torch.Tensor,
    plan: dict[str, torch.Tensor],
    n_rounds: int = 3,
):
    """T 轮迭代（共享权重，RNN 展开）。返回 ``(pos_T, pos_rounds, deltas_per_round)``。

    轮间 detach（v2 第 3 条）：前 T−1 轮的输出坐标 detach 后再进下一轮，
    砍掉跨轮二阶梯度；最后一轮的 deltas 保留到 apply 的完整梯度，
    gap loss 经 pos_T 直达最后一轮头部与 GNN 参数。

    ``pos_rounds[t]`` 是第 t 轮 apply 之后、轮间 detach 之前的坐标——带当轮
    头部/GNN 的活梯度（与前轮的计算图已切断），供每轮几何辅助监督使用；
    ``pos_T is pos_rounds[-1]``。
    """
    new = pos.detach()  # 输入构象来自数据，本身无梯度；显式 detach 划清边界
    all_deltas = []
    pos_rounds = []
    # DDP 包装不转发自定义属性，先解包再读 cfg
    # （4 卡 smoke 在 head_type 分派引入前是绿的，此坑由 gate20k 启动抓获）
    mod = getattr(model, "module", model)
    xyz_mode = getattr(mod.cfg, "head_type", "torsion") == "xyz"
    for t in range(n_rounds):
        deltas = model(new, atom_class, atom_mask, bond_idx, bond_mask,
                       bond_class, plan)
        if xyz_mode:
            new = apply_xyz(new, deltas["dxyz"], atom_mask)
        else:
            new = apply_corrections(new, plan, deltas, atom_mask)
        all_deltas.append(deltas)
        pos_rounds.append(new)
        if t < n_rounds - 1:
            new = new.detach()
    return new, pos_rounds, all_deltas
# --------------------------------------------------------------------------
# surgery plan IO（scripts/data/build_surgery_plans.py 的产物）
# --------------------------------------------------------------------------
# 全部 ragged 平铺 + offsets；子树掩码按分子块平铺。注意 N 随分子变，
# sub 的偏移由独立的 suboffsets 记录（单位 = bool 个数），
# 不能用 offsets[row]*N 反推（N 一变就错位——verify 第 5 项抓过这个 bug）。
PLAN_ARRAYS = (
    "n_atoms",
    "quad_atoms", "quad_offsets", "quad_suboffsets", "quad_sub",
    "stretch_atoms", "stretch_offsets", "stretch_suboffsets", "stretch_sub",
    "angle_atoms", "angle_offsets", "angle_suboffsets", "angle_sub",
)
# v2 面计划扩展数组（build_plane_plans v2 产物；缺省 = 旧行为）：
#   quad_type   int8  (Σops,)  面类型词表见 geomhead（1=① 2=② 3=③ 4=④）
#   quad_basin  int8  (Σops,)  DFT 盆地标签（−1 = 无标签）
#   quad_delta  f32   (Σops,)  δ_true = wrap(τ_DFT − μ_c*)（弧度，hurdle 监督）
#   quad_ring   int8  (Σops,)  ④ 的环尺寸（其余 0）
#   quad_depth  int16 (Σops,)  子树最大 BFS 深度（计划序校验信息）
V2_ARRAYS = ("quad_type", "quad_basin", "quad_delta", "quad_ring", "quad_depth")


def load_plan_arrays(plan_dir: str) -> dict:
    """Memory-map 手术计划数组（与 cache 行序一一对应）。"""
    missing = [n for n in PLAN_ARRAYS
               if not os.path.exists(os.path.join(plan_dir, f"{n}.npy"))]
    if missing:
        raise FileNotFoundError(
            f"{plan_dir} 不是完整的手术计划目录，缺少: {missing[:4]}")
    arrays = {n: np.load(os.path.join(plan_dir, f"{n}.npy"), mmap_mode="r")
              for n in PLAN_ARRAYS}
    for n in V2_ARRAYS:
        p = os.path.join(plan_dir, f"{n}.npy")
        if os.path.exists(p):
            arrays[n] = np.load(p, mmap_mode="r")
    return arrays


def plan_row(arrays: dict, row: int) -> dict:
    """取第 row 个分子的计划（numpy，局部原子序号）。"""
    n = int(arrays["n_atoms"][row])
    out = {"n": n}
    for stem, width in (("quad", 4), ("stretch", 2), ("angle", 3)):
        o0 = int(arrays[f"{stem}_offsets"][row])
        o1 = int(arrays[f"{stem}_offsets"][row + 1])
        s0 = int(arrays[f"{stem}_suboffsets"][row])
        s1 = int(arrays[f"{stem}_suboffsets"][row + 1])
        out[f"{stem}_atoms"] = np.asarray(
            arrays[f"{stem}_atoms"][o0:o1], dtype=np.int64).reshape(-1, width)
        out[f"{stem}_sub"] = np.asarray(
            arrays[f"{stem}_sub"][s0:s1]).reshape(o1 - o0, n).astype(bool)
    if "quad_type" in arrays:
        o0 = int(arrays["quad_offsets"][row])
        o1 = int(arrays["quad_offsets"][row + 1])
        out["quad_type"] = np.asarray(
            arrays["quad_type"][o0:o1], dtype=np.int64)
        out["quad_basin"] = np.asarray(
            arrays["quad_basin"][o0:o1], dtype=np.int64)
        out["quad_delta"] = np.asarray(
            arrays["quad_delta"][o0:o1], dtype=np.float32)
        out["quad_ring"] = np.asarray(
            arrays["quad_ring"][o0:o1], dtype=np.int64)
        out["quad_depth"] = np.asarray(
            arrays["quad_depth"][o0:o1], dtype=np.int64)
    return out


def collate_plans(items: list[dict], n_max: int) -> dict[str, torch.Tensor]:
    """把 ragged 计划 pad 成 dense 张量（atom 维 pad 到批内最大 n_max）。

    Q/S/K 至少 pad 到 1（保证 apply 循环与张量形状合法；mask 全 False 时
    对应操作为恒等）。
    """
    b = len(items)
    q_max = max(1, max(it["quad_atoms"].shape[0] for it in items))
    s_max = max(1, max(it["stretch_atoms"].shape[0] for it in items))
    k_max = max(1, max(it["angle_atoms"].shape[0] for it in items))
    has_v2 = "quad_type" in items[0]

    quads = np.zeros((b, q_max, 4), dtype=np.int64)
    quad_mask = np.zeros((b, q_max), dtype=bool)
    quad_sub = np.zeros((b, q_max, n_max), dtype=bool)
    stretch = np.zeros((b, s_max, 2), dtype=np.int64)
    stretch_mask = np.zeros((b, s_max), dtype=bool)
    stretch_sub = np.zeros((b, s_max, n_max), dtype=bool)
    angles = np.zeros((b, k_max, 3), dtype=np.int64)
    angle_mask = np.zeros((b, k_max), dtype=bool)
    angle_sub = np.zeros((b, k_max, n_max), dtype=bool)

    for k, it in enumerate(items):
        n = it["n"]
        q = it["quad_atoms"].shape[0]
        if q:
            quads[k, :q] = it["quad_atoms"]
            quad_mask[k, :q] = True
            quad_sub[k, :q, :n] = it["quad_sub"]
        s = it["stretch_atoms"].shape[0]
        if s:
            stretch[k, :s] = it["stretch_atoms"]
            stretch_mask[k, :s] = True
            stretch_sub[k, :s, :n] = it["stretch_sub"]
        a = it["angle_atoms"].shape[0]
        if a:
            angles[k, :a] = it["angle_atoms"]
            angle_mask[k, :a] = True
            angle_sub[k, :a, :n] = it["angle_sub"]

    to_t = lambda arr: torch.from_numpy(np.ascontiguousarray(arr))  # noqa: E731
    out: dict[str, torch.Tensor] = {
        "quads": to_t(quads), "quad_mask": to_t(quad_mask),
        "quad_sub": to_t(quad_sub),
        "stretch": to_t(stretch), "stretch_mask": to_t(stretch_mask),
        "stretch_sub": to_t(stretch_sub),
        "angles": to_t(angles), "angle_mask": to_t(angle_mask),
        "angle_sub": to_t(angle_sub),
    }
    if has_v2:
        # 面类型词表 0=pad；无面型计划的旧数据默认 ②（主体成分），盆地
        # 标签 −1 = 无监督（退回 τ-MSE 几何损失），保持旧计划可喂新头
        quad_type = np.full((b, q_max), 2, dtype=np.int64)
        quad_basin = np.full((b, q_max), -1, dtype=np.int64)
        quad_delta = np.zeros((b, q_max), dtype=np.float32)
        quad_ring = np.zeros((b, q_max), dtype=np.int64)
        quad_depth = np.zeros((b, q_max), dtype=np.int64)
        for k, it in enumerate(items):
            q = it["quad_atoms"].shape[0]
            if q:
                quad_type[k, :q] = it["quad_type"]
                quad_basin[k, :q] = it["quad_basin"]
                quad_delta[k, :q] = it["quad_delta"]
                quad_ring[k, :q] = it["quad_ring"]
                quad_depth[k, :q] = it["quad_depth"]
        out.update({
            "quad_type": to_t(quad_type),
            "quad_basin": to_t(quad_basin),
            "quad_delta": to_t(quad_delta),
            "quad_ring": to_t(quad_ring),
            "quad_depth": to_t(quad_depth),
        })
    return out


def check_plan_order(plan: dict) -> bool:
    """深度排序校验（§2.2 硬约束）：对已 collate 的 plan 检查
    "axis(j) ⊆ subtree(i) ⇒ i 在 j 之前"——SO(3) 不可交换，旋转子树 i
    会搬动子树内 j 的转轴/基点，必须串行在前。real-real 对已由离线
    BFS 深度序保证，本检查覆盖虚拟对角键插入后的全体对。
    """
    quads, quad_sub, quad_mask = plan["quads"], plan["quad_sub"], plan["quad_mask"]
    b, q, n = quad_sub.shape
    eye = torch.eye(q, dtype=torch.bool, device=quads.device).unsqueeze(0)
    sub_f = quad_mask.unsqueeze(-1) & quad_sub                       # (B,Q,N)
    axis_oh = torch.zeros(b, q, n, dtype=torch.bool, device=quads.device)
    for i in range(4):
        axis_oh.scatter_(2, quads[..., i].clamp_min(0).unsqueeze(-1),
                         quad_mask.unsqueeze(-1))
    contains = (sub_f.unsqueeze(2) & axis_oh.unsqueeze(1)).all(-1)   # (B,Qi,Qj)
    contains &= quad_mask.unsqueeze(1) & quad_mask.unsqueeze(2) & ~eye
    later = contains & torch.arange(q, device=quads.device).view(1, -1, 1) \
        > torch.arange(q, device=quads.device).view(1, 1, -1)
    return not bool(later.any())
