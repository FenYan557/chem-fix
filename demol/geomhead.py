"""盆地吸引子修正头（§6.4 方向 × 幅度双头 + ST-Gumbel 硬前向）。

v4.2 头部：替换 unified.py 的连续 Δτ 回归头。核心语义（两条实验换来的红线）：

1. **方向头输出绝对目标盆地**（不是相对旋转方向）：②③ 三分类
   {anti(180°), gauche+(+60°), gauche−(−60°)}；① 二分类 {toward(共面 0°),
   away(垂直 90°)}；④ 褶皱模式二分类 {+, −}（中心按环尺寸查表）。
   同一 anti 类别从 gauche± 出发符号相反——增量只能由
   ``wrap(τ_target − τ_r)`` 现算，禁止"类别中心符号"概念。
2. **禁止类别概率线性加权合成**（Σ p_c·s_c·mag 作废）：50/50 概率下线性
   期望恒为 0 = 双峰塌零的伪装。前向必须硬：训练期 ST-Gumbel
   （前向 one-hot 硬选，反向软梯度，温度退火 1.0→0.5），推理期 argmax。

合成公式（每轮每个可修面间角）::

    c* = argmax_c Gumbel(logits_c)      # ST：前向硬 one-hot，反向软梯度
    τ_target = μ_{c*} + δ_{c*}          # 盆地中心 + 盆地内偏移
    Δ_r = clip(wrap(τ_target − τ_r), ±limit)   # 最短圆弧差，单轮限幅

**0 号"保持"槽位（起步恒等的机制保证）**：方向/幅度头各多出 0 号槽
（μ_stay ≡ 当前 τ_r）。zero-init（dir 末层 weight≡0、bias = [+0.1, 0…]，
mag 末层 bias≡0）时 argmax 恒选 0 号 ⇒ Δ = δ₀ = 0 ⇒ **严格恒等**——
否则 δ≡0 时 Δ = wrap(μ_{c*} − τ_r) 会把所有面角吸附到 0 号盆地，
"幅度头 zero-init ⇒ 起步恒等"不成立（v4.2 公式与红线的修补，v4.5）。
真实盆地占 1..C 槽，CE 监督语义不变（标签永不为 0；DFT 面角必落盆地，
"已在盆里"由模型选对应盆地类 + δ≈0 表达，无需 stay 监督）。
监督：方向 CE（自同构消歧后的 DFT 盆地标签，§5.2）+ 幅度 L1
（δ_true = wrap(τ_DFT − μ_c*)，hurdle 式仅真类别计入）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "PLANE_PAD",
    "PLANE_CONJ",
    "PLANE_SPSP",
    "PLANE_SP2SP3",
    "PLANE_RING",
    "N_PLANE_TYPES",
    "RING_PUCKER_CENTERS_DEG",
    "BasinRefineHead",
    "st_gumbel",
    "angle_wrap",
    "default_centers",
    "valid_class_mask",
    "nearest_basin",
    "basin_delta_true",
    "masked_basin_ce",
    "compose_from_info",
]

# 面类型编号（build_plane_plans v2 的 quad_type 同一词表；0 = pad/不可修）
PLANE_PAD = 0
PLANE_CONJ = 1    # ① 常规共轭面间（sp² 核心 ∩ sp² 核心，不同共轭分量）
PLANE_SPSP = 2    # ② sp³ 三角面间（主体成分）
PLANE_SP2SP3 = 3  # ③ sp²-sp³ 混合面间（残差最大）
PLANE_RING = 4    # ④ 饱和环褶皱（虚拟对角键轴）
N_PLANE_TYPES = 4

# 每类面的盆地中心（弧度）。**2026-12-11 数据校准版**（basin_calib 对
# QM9 16.6 万 + PCQ 1185 万平面的 τ_DFT 圆周统计，见
# scripts/eval/basin_calib*.py 与 runs/basin_calib_*.json）：
#   ① 共轭面：真实盆地是**顺式/反式两个平面态** {0°, 180°}（旧先验
#     {0°, 90°} 错误——90° 是能垒不是盆地，曾致 ① 类约半数平面被错标）
#   ② 丁烷型 staggered {180°, ±66°}（gauche 位阻外扩 6°，数据实测）
#   ③ sp²-sp³ {180°, ±73°}（链式 sp3 侧，阱宽 ±33°；QM9 的甲基型
#     0/±120 组分为少数族，服从全局表）
#   ④ 按环尺寸查 RING_PUCKER_CENTERS_DEG（经验半角，平面=180° 口径）
_BASIN_CENTERS = {
    PLANE_CONJ: (0.0, math.pi),
    PLANE_SPSP: (math.pi, math.radians(66.0), -math.radians(66.0)),
    PLANE_SP2SP3: (math.pi, math.radians(73.0), -math.radians(73.0)),
}
# ④ 褶皱盆地中心半角（度）：QM9+PCQ 一致经验值
# （ring4≈20°、ring5≈25°、环己烷椅式 44°、ring7≈47°；旧先验 30/45/55/60
# 系统性过估 1.5-1.7×）
RING_PUCKER_CENTERS_DEG = {4: 20.0, 5: 25.0, 6: 44.0, 7: 47.0}
RING_PUCKER_N_CLASSES = 2


def angle_wrap(d: torch.Tensor) -> torch.Tensor:
    """任意弧度角差 wrap 到 (−π, π]。"""
    return torch.atan2(torch.sin(d), torch.cos(d))


# --------------------------------------------------------------------------
# ST-Gumbel（前向硬 one-hot，反向软梯度）
# --------------------------------------------------------------------------
def st_gumbel(
    logits: torch.Tensor,
    tau: float | torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Straight-Through Gumbel-Softmax。

    前向值 = 硬 one-hot（argmax，带 Gumbel 噪声当 tau>0），反向梯度 =
    软 softmax 梯度。``tau`` 可逐元素；推理协议传 ``tau=0`` 等价于纯
    argmax（噪声随 tau→0 消失，这里 tau<=0 时直接走 argmax，避免 0/0）。
    ``valid`` (B,Q,C) bool 把无效类别的 logits 置 −inf（各类别数不同的
    面型共用一个 C_max 宽输出时的屏蔽）。
    """
    lg = logits
    if valid is not None:
        lg = lg.masked_fill(~valid, torch.finfo(lg.dtype).min)
    tau_t = torch.as_tensor(tau, dtype=lg.dtype, device=lg.device)
    if bool((tau_t <= 0).all()):
        idx = lg.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(lg).scatter(-1, idx, 1.0)
    g = -torch.log(-torch.log(torch.rand_like(lg) + 1e-10) + 1e-10)
    y_soft = F.softmax((lg + g) / tau_t, dim=-1)
    idx = y_soft.argmax(dim=-1, keepdim=True)
    y_hard = torch.zeros_like(lg).scatter(-1, idx, 1.0)
    return y_hard - y_soft.detach() + y_soft


# --------------------------------------------------------------------------
# 盆地中心 / 有效类别掩码（按面类型 + 环尺寸）
# --------------------------------------------------------------------------
def default_centers(
    plane_type: torch.Tensor,          # (B,Q) long, 0=pad
    ring_size: torch.Tensor | None,    # (B,Q) long（仅 ④ 用）
    n_classes: int,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """每单位盆地中心 (B,Q,C+1)。**0 号槽 = 保持**（中心占位 0，前向时由
    BasinRefineHead 覆写为当前 τ_r）；真实盆地占 1..C 槽：
    ②③ 三盆地；①/④ 二盆地（C≥2 槽位，其余 0）。"""
    b, q = plane_type.shape
    centers = torch.zeros(b, q, n_classes + 1, device=device, dtype=dtype)
    for t, cs in _BASIN_CENTERS.items():
        m = (plane_type == t).unsqueeze(-1)
        row = torch.zeros(n_classes + 1, device=device, dtype=dtype)
        row[1: len(cs) + 1] = torch.as_tensor(cs, device=device, dtype=dtype)
        centers = torch.where(m, row.view(1, 1, -1), centers)
    if ring_size is not None:
        m = (plane_type == PLANE_RING).unsqueeze(-1)
        mag = torch.zeros(b, q, device=device, dtype=dtype)
        for s, deg in RING_PUCKER_CENTERS_DEG.items():
            mag = torch.where(ring_size == int(s),
                              torch.as_tensor(math.radians(deg),
                                              device=device, dtype=dtype), mag)
        row = torch.stack([mag, -mag], dim=-1)  # (B,Q,2) -> 槽 1..2
        row = F.pad(row, (1, max(0, n_classes - 2)))
        centers = torch.where(m, row[..., :n_classes + 1], centers)
    return centers


def valid_class_mask(
    plane_type: torch.Tensor,
    n_classes: int,
) -> torch.Tensor:
    """(B,Q,C+1) bool：有效类别槽位。**0 号"保持"槽恒有效**（推理可用），
    真实盆地占 1..C（槽 k ↔ 第 k 个盆地中心）；pad 单位（type=0）全 False。"""
    slots = torch.arange(n_classes + 1, device=plane_type.device)
    n = torch.zeros(*plane_type.shape, n_classes + 1, dtype=torch.bool,
                    device=plane_type.device)
    n = n | (slots.view(1, 1, -1) == 0)          # 0 号"保持"槽恒有效
    for t, cs in _BASIN_CENTERS.items():
        row = (slots == 0) | ((slots >= 1) & (slots <= len(cs)))
        n = torch.where((plane_type == t).unsqueeze(-1),
                        row.view(1, 1, -1), n)
    row = (slots == 0) | ((slots >= 1) & (slots <= RING_PUCKER_N_CLASSES))
    n = torch.where((plane_type == PLANE_RING).unsqueeze(-1),
                    row.view(1, 1, -1), n)
    return n


def nearest_basin(
    cos_t: torch.Tensor,      # (B,Q)
    sin_t: torch.Tensor,      # (B,Q)
    centers: torch.Tensor,    # (B,Q,C+1)（0 号槽占位，不参与）
    valid: torch.Tensor,      # (B,Q,C+1) bool
) -> torch.Tensor:
    """τ 的最近盆地类别，返回 **1..C** 槽号（wrap 圆弧距离）。
    0 号"保持"槽不参与选盆（标签 = DFT 落在哪个真实盆地）；无有效
    盆地返回 −1（调用方按无标签掩掉）。"""
    tau = torch.atan2(sin_t, cos_t)
    d = angle_wrap(centers - tau.unsqueeze(-1)).abs()
    vb = valid.clone()
    vb[..., 0] = False                         # stay 槽永不作标签
    d = d.masked_fill(~vb, torch.finfo(d.dtype).max)
    has = vb.any(-1)
    cls = d.argmin(-1)
    return torch.where(has, cls, torch.full_like(cls, -1))


def basin_delta_true(
    cos_dft: torch.Tensor,    # (B,Q) DFT 目标 τ
    sin_dft: torch.Tensor,
    centers: torch.Tensor,    # (B,Q,C+1)
    true_cls: torch.Tensor,   # (B,Q) long
) -> torch.Tensor:
    """δ_true = wrap(τ_DFT − μ_{c_true})（hurdle 式幅度监督目标，§6.4）。
    true_cls ≤ 0（无标签/stay）的行返回 0——调用方按 unit_mask 掩掉。"""
    tau_dft = torch.atan2(sin_dft, cos_dft)
    mu = centers.gather(-1, true_cls.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return angle_wrap(tau_dft - mu) * (true_cls > 0).to(mu.dtype)


def masked_basin_ce(
    logits: torch.Tensor,      # (B,Q,C)
    true_cls: torch.Tensor,    # (B,Q) long
    valid: torch.Tensor,       # (B,Q,C) bool
    unit_mask: torch.Tensor,   # (B,Q) bool（有标签且可修）
    plane_type: torch.Tensor | None = None,  # (B,Q) 逐面类型记账（§九硬要求）
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """方向头 CE：无效类别屏蔽，无标签单位不计入。

    ``plane_type`` 给了则返回 ``(loss, per_type_parts)``——eval 日志要
    逐成分（①/②③/④）记账（v4.4 全量 run 硬要求）。
    """
    lg = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    nll = F.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(),
        true_cls.reshape(-1).clamp_min(0),
        reduction="none",
    ).reshape(logits.shape[:2])
    m = unit_mask.to(nll.dtype)
    loss = (nll * m).sum() / m.sum().clamp_min(1.0)
    if plane_type is None:
        return loss
    parts: dict[str, float] = {}
    for t in (PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3, PLANE_RING):
        mt = m * (plane_type == t).to(m.dtype)
        if float(mt.sum()) > 0:
            parts[f"dir_ce_t{t}"] = float(
                ((nll * mt).sum() / mt.sum()).detach())
    return loss, parts


def compose_from_info(
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    centers: torch.Tensor,
    one_hot: torch.Tensor,    # ST 选择（硬前向软反向）
    delta: torch.Tensor,      # (B,Q,C) 每类幅度偏移
    limit: float,
) -> torch.Tensor:
    """τ_target = μ_{c*} + δ_{c*}；Δ = clip(wrap(τ_target − τ_r), ±limit)。"""
    mu = (one_hot * centers).sum(-1)
    dl = (one_hot * delta).sum(-1)
    tau = torch.atan2(sin_t, cos_t)
    return angle_wrap(mu + dl - tau).clamp(-limit, limit)


# --------------------------------------------------------------------------
# 双头模块
# --------------------------------------------------------------------------
class BasinRefineHead(nn.Module):
    """方向 × 幅度双头（§6.4）。输入 = 骨干末层表示拼接特征
    （[h_a,h_f,h_r,h_d] + 当前 (cosτ,sinτ) + 面类型 one-hot）。

    输出槽位 = **0 号"保持" + 1..C 真实盆地**（v4.5，起步恒等的机制
    保证，见模块 docstring）。末层：dir weight zero-init + bias
    [+0.1, 0…]（保持先验，argmax 起步必落 0 号）、mag weight/bias
    zero-init（δ₀≡0）⇒ 起步 Δτ≡0 恒等修正。前向永远硬（ST-Gumbel /
    argmax），软概率只走反向。单轮限幅 ±60°（§6.5）。
    """

    def __init__(
        self,
        d_atom: int,
        hidden: int,
        n_classes: int = 3,
        n_types: int = N_PLANE_TYPES,
        mag_limit_deg: float = 60.0,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.mag_limit = math.radians(mag_limit_deg)
        in_dim = 4 * d_atom + 2 + n_types
        self.dir_head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_classes + 1),
        )
        self.mag_head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_classes + 1),
        )
        for head in (self.dir_head, self.mag_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        # 保持先验：dir 末层 bias[0] = +0.1 ⇒ 零特征下 argmax 稳定落
        # 0 号"保持"槽（不依赖 argmax 并列返回首索引的实现细节）
        with torch.no_grad():
            self.dir_head[-1].bias[0] = 0.1

    def forward(
        self,
        feat: torch.Tensor,        # (B,Q,in_dim)
        cos_t: torch.Tensor,       # (B,Q) 当前面角
        sin_t: torch.Tensor,
        centers: torch.Tensor,     # (B,Q,C+1) default_centers 输出（0 号槽占位）
        valid: torch.Tensor,       # (B,Q,C+1) bool（0 号"保持"槽已由 valid_class_mask 置有效）
        gumbel_tau: float | torch.Tensor = 0.0,
        unit_mask: torch.Tensor | None = None,   # (B,Q) 施加掩码（quad_mask）
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 0 号"保持"槽：μ_stay ≡ 当前 τ_r ⇒ Δ_stay = δ₀
        tau = torch.atan2(sin_t, cos_t)
        centers = torch.cat([tau.unsqueeze(-1), centers[..., 1:]], dim=-1)
        logits = self.dir_head(feat)
        delta = self.mag_head(feat)
        one_hot = st_gumbel(logits, gumbel_tau, valid=valid)
        dtau = compose_from_info(
            cos_t, sin_t, centers, one_hot, delta, self.mag_limit)
        applied = (one_hot * delta).sum(-1)      # 可微：幅度 L1 监督经它回流
        with torch.no_grad():
            lg = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            prob = F.softmax(lg.float(), dim=-1)
            cls = one_hot.argmax(-1)
        info = {
            "refine_logits": logits,
            "refine_delta": delta,
            "refine_one_hot": one_hot,
            "refine_cls": cls,
            "refine_conf": prob.max(-1).values.to(logits.dtype),
            "refine_delta_applied": applied,
        }
        if unit_mask is not None:
            dtau = dtau * unit_mask.to(dtau.dtype)
            info["refine_conf"] = info["refine_conf"] * unit_mask.to(
                info["refine_conf"].dtype)
        return dtau, info
