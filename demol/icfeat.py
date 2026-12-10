"""内坐标特征编码器（§6.1 内坐标化原则：键长 r / 键角 θ / 面角 τ 显式喂入骨干）。

两轨共用——DeMol 键节点注入（§6.2 改造点 1）与 GotenNet 节点注入
（§6.3 改造点 1）从同一函数取特征。从当前坐标 + 键表（+ 可选面计划
quads）解析计算固定宽度特征：

键级 bond_ic_features (B,M,n_rbf+6)：
    [r 的 RBF(n_rbf) | cosθ̄, sinθ̄, n_θ/8 | cosτ̄, sinτ̄, n_τ/4]
    θ = 与该键在共享端点相邻的键角（θ∈[0,π]，(cos,sin) 均值 = 均值方向，
    全部向量化自线图共享原子矩阵）；τ = 以该键为轴的面间角四元组的
    (cos,sin) 有向均值。
原子级 atom_ic_features (B,N,n_rbf+7)：
    [关联键长 RBF 均值 | n_键/6 | 顶点球角 (cos,sin) 均值, n/6 |
     触碰四元组 τ (cos,sin) 均值, n/6]

闭环中每轮手术后由调用方用当前坐标重算（解析重算，精确廉价；内坐标
状态不靠模型从坐标里自己重建）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .encoding import shared_atom_index, torsion_cosine

__all__ = [
    "BOND_IC_WIDTH",
    "ATOM_IC_WIDTH",
    "bond_ic_features",
    "atom_ic_features",
]

# 键长 RBF 域：覆盖 C-H(1.09)..C-C(1.54) 及轻微扰动；芳香 C-C ~1.39
RBF_MIN = 0.8
RBF_MAX = 2.2


def BOND_IC_WIDTH(n_rbf: int) -> int:  # noqa: N802
    return n_rbf + 6


def ATOM_IC_WIDTH(n_rbf: int) -> int:  # noqa: N802
    return n_rbf + 7


def _rbf(x: torch.Tensor, n_rbf: int) -> torch.Tensor:
    """高斯 RBF 展开，centers/width 固定（非学习，跨轮稳定）。"""
    centers = torch.linspace(RBF_MIN, RBF_MAX, n_rbf, device=x.device, dtype=x.dtype)
    gamma = (n_rbf / (RBF_MAX - RBF_MIN)) ** 2
    view = [1] * x.dim() + [n_rbf]
    return torch.exp(-gamma * (x.unsqueeze(-1) - centers.view(*view)).square())


def _pair_key(idx: torch.Tensor, n: int) -> torch.Tensor:
    """(B,X,2) 无序键 -> (B,X) 排序对键（quad->bond 轴匹配的 O(1) 字典）。"""
    lo, hi = idx[..., 0], idx[..., 1]
    lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
    return lo * n + hi


def _quad_cossin(pos: torch.Tensor, quads: torch.Tensor,
                 quad_mask: torch.Tensor):
    """四元组 (a,f,r,d) 的有向二面角 (cosτ, sinτ)（corrector 同式同约定）。"""
    b = pos.shape[0]
    # (B,1)：与 (B,Q) 高级索引广播出 (B,Q,3)；(B,1,1) 会广播成 (B,B,Q)
    ar = torch.arange(b, device=pos.device).view(-1, 1)
    qq = quads.clamp(min=0)
    b0 = pos[ar, qq[..., 0]] - pos[ar, qq[..., 1]]
    b1 = pos[ar, qq[..., 2]] - pos[ar, qq[..., 1]]
    b2 = pos[ar, qq[..., 3]] - pos[ar, qq[..., 2]]
    b1n = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    x = (v * w).sum(-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(-1)
    # 先 clamp 再 sqrt：反过来在零点出 0·inf=NaN（padding 位恰是零点）
    nrm = (x.square() + y.square()).clamp_min(1e-16).sqrt()
    m = quad_mask.float()
    return (x / nrm) * m, (y / nrm) * m


def _neighbor_angle_mats(pos, bond_idx, bond_mask):
    """线图邻接键角矩阵：cosθ (B,M,M)（共享端点处两键夹角，非邻接位 0）、
    邻接掩码 (B,M,M)。θ∈[0,π] ⇒ sinθ = √(1−cos²) 非负，(cos,sin) 即
    该角的单位圆坐标。"""
    shared = shared_atom_index(bond_idx)
    cos_th = torsion_cosine(pos, bond_idx, shared)          # 邻居位 = cosθ
    neigh = (shared >= 0) & bond_mask.unsqueeze(2) & bond_mask.unsqueeze(1)
    cos_th = cos_th * neigh.to(cos_th.dtype)
    sin_th = torch.sqrt((1.0 - cos_th.square()).clamp_min(0.0)) * neigh.to(cos_th.dtype)
    return cos_th, sin_th, neigh


def bond_ic_features(
    pos: torch.Tensor,            # (B,N,3)
    bond_idx: torch.Tensor,       # (B,M,2) long
    bond_mask: torch.Tensor,      # (B,M) bool
    quads: torch.Tensor | None = None,      # (B,Q,4) long（面计划四元组）
    quad_mask: torch.Tensor | None = None,  # (B,Q) bool
    n_rbf: int = 16,
) -> torch.Tensor:
    """键级内坐标特征 (B,M,n_rbf+6)。quads 缺省 = τ 通道全 0（无面计划降级）。"""
    b, n, _ = pos.shape
    m = bond_idx.shape[1]
    device = pos.device
    ar = torch.arange(b, device=device).unsqueeze(1)
    bi = bond_idx.clamp(min=0)
    r = (pos[ar, bi[..., 1]] - pos[ar, bi[..., 0]]).norm(dim=-1)
    out = torch.cat([_rbf(r, n_rbf), r.new_zeros(b, m, 6)], dim=-1)

    cos_th, sin_th, neigh = _neighbor_angle_mats(pos, bond_idx, bond_mask)
    ncnt = neigh.float().sum(-1)                            # (B,M)
    out[..., n_rbf + 0] = cos_th.sum(-1) / ncnt.clamp_min(1.0)
    out[..., n_rbf + 1] = sin_th.sum(-1) / ncnt.clamp_min(1.0)
    out[..., n_rbf + 2] = ncnt.clamp(max=8.0) / 8.0

    if quads is not None and quad_mask is not None:
        cos_t, sin_t = _quad_cossin(pos, quads, quad_mask)  # (B,Q)
        axis = _pair_key(quads[..., 1:3].clamp(min=0), n)   # (B,Q) 轴键
        keys = _pair_key(bi, n)                             # (B,M)
        # (B,M,Q) 命中矩阵（M、Q 均小，广播可接受）
        hit = (axis.unsqueeze(1) == keys.unsqueeze(-1)) & quad_mask.unsqueeze(1)
        tcos = (cos_t.unsqueeze(1) * hit).sum(-1)
        tsin = (sin_t.unsqueeze(1) * hit).sum(-1)
        tcnt = hit.float().sum(-1)
        out[..., n_rbf + 3] = tcos / tcnt.clamp_min(1.0)
        out[..., n_rbf + 4] = tsin / tcnt.clamp_min(1.0)
        out[..., n_rbf + 5] = tcnt.clamp(max=4.0) / 4.0
    return out * bond_mask.unsqueeze(-1).to(out.dtype)


def atom_ic_features(
    pos: torch.Tensor,            # (B,N,3)
    bond_idx: torch.Tensor,       # (B,M,2) long
    bond_mask: torch.Tensor,      # (B,M) bool
    atom_mask: torch.Tensor,      # (B,N) bool
    quads: torch.Tensor | None = None,
    quad_mask: torch.Tensor | None = None,
    n_rbf: int = 16,
) -> torch.Tensor:
    """原子级内坐标特征 (B,N,n_rbf+7)。"""
    b, n, _ = pos.shape
    m = bond_idx.shape[1]
    device = pos.device
    ar = torch.arange(b, device=device)
    bi = bond_idx.clamp(min=0)
    r = (pos[ar.unsqueeze(1), bi[..., 1]]
         - pos[ar.unsqueeze(1), bi[..., 0]]).norm(dim=-1)
    rbf = _rbf(r, n_rbf) * bond_mask.unsqueeze(-1).to(r.dtype)   # (B,M,n_rbf)

    # 关联键长 RBF 均值 + 键数（两端点散射）
    rbf_acc = rbf.new_zeros(b * n, n_rbf)
    cnt = r.new_zeros(b * n)
    for e in range(2):
        flat = (bi[..., e] + ar.view(-1, 1) * n)[bond_mask]
        rbf_acc.index_add_(0, flat, rbf[bond_mask])
        cnt.index_add_(0, flat, r.new_ones(b, m)[bond_mask])
    r_mean = rbf_acc.view(b, n, n_rbf) / cnt.clamp_min(1.0).view(b, n, 1)
    r_mean = r_mean * (cnt > 0).float().view(b, n, 1)
    nb = cnt.clamp(max=6.0).view(b, n) / 6.0

    # 顶点球角：邻接键对 (s,t) 的共享原子散射 (cos,sin)
    cos_th, sin_th, neigh = _neighbor_angle_mats(pos, bond_idx, bond_mask)
    shared = shared_atom_index(bi)
    sa = shared.clamp(min=0) + ar.view(-1, 1, 1) * n           # (B,M,M) 原子槽
    w = neigh.float()
    cos_acc = r.new_zeros(b * n)
    sin_acc = r.new_zeros(b * n)
    th_cnt = r.new_zeros(b * n)
    cos_acc.index_add_(0, sa.reshape(-1), (cos_th * w).reshape(-1))
    sin_acc.index_add_(0, sa.reshape(-1), (sin_th * w).reshape(-1))
    th_cnt.index_add_(0, sa.reshape(-1), w.reshape(-1))
    cos_m = cos_acc.view(b, n) / th_cnt.clamp_min(1.0).view(b, n)
    sin_m = sin_acc.view(b, n) / th_cnt.clamp_min(1.0).view(b, n)
    zmask = (th_cnt > 0).float().view(b, n)
    cos_m, sin_m = cos_m * zmask, sin_m * zmask
    th_n = th_cnt.clamp(max=6.0).view(b, n) / 6.0

    # 触碰四元组的 τ（原子任居 quad 四角）
    qcos = r.new_zeros(b * n)
    qsin = r.new_zeros(b * n)
    qcnt = r.new_zeros(b * n)
    if quads is not None and quad_mask is not None:
        cos_t, sin_t = _quad_cossin(pos, quads, quad_mask)     # (B,Q)
        for i in range(4):
            flat = (quads[..., i].clamp(min=0) + ar.view(-1, 1) * n).reshape(-1)
            qcos.index_add_(0, flat, cos_t.reshape(-1))
            qsin.index_add_(0, flat, sin_t.reshape(-1))
            qcnt.index_add_(0, flat, quad_mask.float().reshape(-1))
    qcos_m = qcos.view(b, n) / qcnt.clamp_min(1.0).view(b, n)
    qsin_m = qsin.view(b, n) / qcnt.clamp_min(1.0).view(b, n)
    qz = (qcnt > 0).float().view(b, n)
    qcos_m, qsin_m = qcos_m * qz, qsin_m * qz
    q_n = qcnt.clamp(max=6.0).view(b, n) / 6.0

    out = torch.cat([
        r_mean, nb.unsqueeze(-1),
        cos_m.unsqueeze(-1), sin_m.unsqueeze(-1), th_n.unsqueeze(-1),
        qcos_m.unsqueeze(-1), qsin_m.unsqueeze(-1), q_n.unsqueeze(-1),
    ], dim=-1)
    return out * atom_mask.bool().unsqueeze(-1).to(out.dtype)
