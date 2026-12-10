"""TauNet（τ 网）：内坐标 + 键图 + 闭环二面角修正的极简机制探针（2026-12-03）。

设计（对话定稿，"无中生有"版）：

* **一张图**：键中心图（线图 L(G)）。键 = 节点（键型 + 键长 r），共享原子的
  键对 = 边（键角 θ 作 attention bias + 线图 SPD bias）。没有原子通道、
  没有双图 cross-attention（骨架信息无损由 Whitney 定理背书，见对话）。
* **一个状态**：每个可旋转键的当前二面角 τ（sin/cos）。数学事实：绕可旋转
  键刚体旋转 Δτ，内坐标中仅该中心二面角改变——所以闭环修正 = τ 空间逐键
  标量加法（``tau_add``，无坐标、无 Rodrigues、无手术子树掩码）。
* **一个骨干**：d=256 x 4 层 biased-attention transformer（~2.3M），R 轮共享
  权重，末轮状态上出 gap（闭环：prop loss 算在修正后几何上）。
* **两个头**：Δτ 头（zero-init，tanh x ±max_dtau，读中心键 + 两侧键表示与
  当前 τ）与 gap 头（mask 均值池化 + 线性）。
* **两项 loss**：|Δgap| + λ_tau · |Δτ_cum − (τ_DFT − τ_RDKit)|（配对数据直接
  监督修正量；不绕坐标、防近恒等坍缩、兼做几何表示预任务）。

评测四臂（机制判决矩阵，同一 checkpoint 的评测期开关，全部在 pairs132k
val 切片上做，输入几何为配对数据自带）：

* A rounds=0 + RDKit 输入（T0，"τ 盲捷径"基线）
* B rounds=R + RDKit 输入（机制主臂）
* C rounds=0 + DFT 输入（oracle 天花板）
* D rounds=0 + RDKit 输入但 τ 分子内 shuffle（τ 敏感度）

税回收率 = (B−A)/(C−A)；Δτ 留出精度（度）单独报告。
训练分布 = 推理分布（输入就是 RDKit 构象），无课程、无噪声、无 mask/bond/
coord 辅助损失。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corrector import batch_torsion_cossin
from .qm9 import QM9Dataset

__all__ = [
    "TauNetConfig",
    "TauNet",
    "TauPairDataset",
    "taunet_collate",
    "build_geom_feats",
    "tau_add",
    "angle_wrap",
    "shuffle_tau",
    "taunet_loss",
    "eval_arms",
]


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
@dataclass
class TauNetConfig:
    """显式声明全部关键字段（红线 §35：不许只写 preset 名）。"""

    dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: int = 2
    n_bond_types: int = 5          # 0=pad/unk, 1..4 = SINGLE/DOUBLE/TRIPLE/AROMATIC
    n_rbf: int = 16                # 键长 RBF 基数
    rbf_min: float = 0.8           # 键长编码范围 Å（覆盖 C-H..C-C 共价键）
    rbf_max: float = 2.0
    n_th_fourier: int = 4          # 键角 θ 的 Fourier 频率数（bias 用）
    spd_cap: int = 8               # 线图 SPD 偏置截断（>=cap 共用一档）
    max_dtau_deg: float = 60.0     # 每轮每根可旋转键限幅（v2 拍板 ±60°）
    lambda_gap: float = 1.0        # gap 损失权重；0=纯 Δτ 修正器（不背 gap，
                                   # 供"修正后坐标交外部裁判"实验，§50）
    lambda_tau: float = 20.0       # Δτ 辅助损失权重（meV/rad，~6% 梯度占比）
    vm_k: int = 0                  # >0 = Δτ 头改 von Mises 混合分布（K 分量），
                                   # τ loss 换混合 NLL（lambda_tau 变 NLL 权重）
    detach_dtau_gap: bool = False  # True=gap loss 不回传修正头（修正只吃 Δτ 监督）
    atom_feat: bool = False        # True=键节点加端点原子类型嵌入（Whitney 充分
                                   # 构造，A1）；参数 +n_atom_types×dim（~4K）
    n_atom_types: int = 16         # atom_class 实测 0..13（两 cache 同词表）
    atom_graph: bool = False       # True=双图：加原子通道 + 原子/键 cross-attn
                                   #（DeMol 式拓扑；τ 状态仍只在键节点上）
    eucl_feat: bool = False        # True=原子图 self-attn 加欧氏距离 RBF 偏置
                                   #（活动输入几何的穿空间距离，补拓扑 SPD 看不到
                                   # 的非键三维上下文：位阻/氢键/穿空间共轭；§56
                                   # 用户拍板"②欧氏3D特征"破 idiosyncratic 信息墙）
    n_eucl_rbf: int = 16           # 欧氏距离 RBF 基数
    eucl_max: float = 5.0          # 欧氏距离编码上限 Å（>5Å 穿空间效应可忽略）
    plane_tau: bool = False        # True=τ 通道换面间角臂：quad-τ 替换为拓扑
                                   # 划面的面间角 θ（build_plane_plans.py 计划，
                                   # collate 现场算）。状态=有向 θ（可加，
                                   # rounds>0 闭环修正良态）；特征=偶不变量
                                   # [cos2θ,|sin2θ|]+面描述符；监督=轨道 loss
                                   #（商空间 α=|wrap_p180 θ|，对称性由 loss 商掉）
    rounds: int = 1                # 训练期闭环轮数（推理可自由扫 0..R）
    plane_dir_dft: bool = False    # True=学长方案"DFT 定方向"（12-08 用户拍板）：
                                   # 方向固定 = DFT 系统偏好（§53 全平面型更共面）
                                   # −sign(wrap_p180 θ)，模型只学步长幅度
                                   # sigmoid(head)∈[0,1]×当前限幅；限幅可由训练
                                   #  loop 余弦退火（先大修后小修）。仅 plane_tau。
    plane_orbit_head: bool = False # True=轨道空间修正头（12-08 §57 方向 bug 修复）：
                                   # 学镜像不变 Δα（toward/away），δ_θ=sign(θ)·Δα。
                                   # Δα>0 远离共面、<0 压向；学的量镜像不变→轨道 loss
                                   # 干净回归无互抵→不塌零（plain 有符号 θ 头塌，§53）；
                                   # 两方向都能修（修 dir_dft 硬编码 40% 修反）。仅 plane_tau。
    plane_hurdle_head: bool = False # True=hurdle 两部分头（12-08 §58 用户"二分类回归"）：
                                   # 符号头 sigmoid(head_sign)=P(away) 分类 + 幅度头
                                   # sigmoid(head_dtau)×cap≥0 回归，Δα=(2P−1)·mag。
                                   # 幅度恒正无正负抵消→治单 tanh 有符号回归的 toward
                                   # 大跳跃收缩；符号不确定性隔离在分类头不污染幅度。
                                   # 镜像不变→不塌。仅 plane_tau（优先于 orbit/dir）。
    orbit_asym: float = 1.0        # >1 加重"修不够"惩罚（|Δα_pred|<|Δα_true| 的幅度
                                   # 欠修额外罚 orbit_asym−1 倍）→鼓励大修，治 toward
                                   # 收缩。=1 对称（原 L1）。plane_tau / hybrid 用。
    hybrid_orbit: bool = False     # True=混合监督（12-09 用户"三个都要修，面间用最有效
                                   # 监督"）：quad 槽位装全部扭转（有向 cos/sin 特征区分
                                   # 镜像→不塌），is_plane 掩码（中心键∈ipb）分流 loss：
                                   # ③面间→轨道 loss |α(θ_fin)−α(θ_tgt)|（§60 最有效面间
                                   # 监督）；④⑤非面间→有向 L1 |wrap(Δτ−真值)|。两者均加
                                   # orbit_asym 非对称鼓励大修。plane_tau=False（有向特征）。
    plane_loss_w: float = 1.0      # hybrid 下③面间 loss 相对④⑤非面间的权重（面间仅
                                   # 11.5% 且误差轻，可调低聚焦主导非面间折叠）。
    energy_head: bool = False      # 能量头指导修正（§62 轮8，用户拍板"加能量头去指导"）：
                                   # E(graph,geom) 排序监督 E_DFT<E_RDKit（DFT 是极小，
                                   # 免费排序标签，无需绝对能量数据——PCQM4Mv2 只有 gap）；
                                   # DFT 能量锚 0；修正后能量→0（沿能量梯度下降找局部极小，
                                   # 非回归均值→天然避双模态塌零）。可微修正（cls_bins=0）。
    energy_margin: float = 1.0     # 排序 hinge 间隔 E_RDKit−E_DFT≥margin
    lambda_rank: float = 1.0       # 排序+锚 loss 权重
    lambda_ecorr: float = 1.0      # 修正后能量→0 loss 权重（能量下降指导修正）
    gan: bool = False              # GAN 几何修正（§62 轮9，用户拍板"参考GAN思路"）：
                                   # 生成器=修正器，判别器=DFT像不像分类器（学DFT流形，
                                   # 梯度告诉修正器几何看不出的方向）。BCE对抗梯度强
                                   # （能量排序平方loss塌E≈0已败）。D判tau-only（real/fake
                                   # 同RDKit pos仅tau不同，防D靠pos区分而G改不了pos饱和）。
    lambda_d: float = 1.0          # 判别器 BCE loss 权重
    lambda_g: float = 1.0          # 生成器 fool-D BCE loss 权重
    cls_bins: int = 0              # >0 = Δτ 头改离散 bin 分类（K bin 均分±180°，CE
                                   # 预测 mode 非 mean，治连续回归双模态塌零/过冲，
                                   # §62 轮5）。dt=argmax bin 中心（硬 mode，rounds=1
                                   # 预测全量Δτ）；CE 强梯度直接搬 logits（VM NLL 均匀
                                   # 塌缩因 κ小梯度弱鸡生蛋，CE 无此问题）。
    dropout: float = 0.0

    @property
    def max_dtau(self) -> float:
        return math.radians(self.max_dtau_deg)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# geometry（内坐标：键长 / 键角 / 二面角；τ 空间更新严格不碰坐标）
# --------------------------------------------------------------------------
def _safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x.square().sum(dim).clamp_min(1e-24).sqrt()


def angle_wrap(d: torch.Tensor) -> torch.Tensor:
    """任意弧度角差 wrap 到 (−π, π]。"""
    return torch.atan2(torch.sin(d), torch.cos(d))


def tau_add(cs: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """τ ← τ + delta（cs=(cos,sin) 表示，delta (B,Q) 弧度）。精确角度加法。"""
    c, s = cs[..., 0], cs[..., 1]
    cd, sd = torch.cos(delta), torch.sin(delta)
    return torch.stack([c * cd - s * sd, s * cd + c * sd], dim=-1)


def _th_fourier(cos_th: torch.Tensor, n_k: int) -> torch.Tensor:
    """cos θ ∈ [−1,1] -> [cos kθ, sin kθ]_{k=1..n_k}（θ=arccos 截断防 NaN）。"""
    th = torch.arccos(cos_th.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    ks = torch.arange(1, n_k + 1, device=cos_th.device, dtype=th.dtype)
    ks = ks.view(*([1] * th.dim()), -1)          # 尾维广播到 (..., M, M, K)
    z = ks * th.unsqueeze(-1)
    return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


def build_geom_feats(
    pos: torch.Tensor,            # (B,N,3)
    bond_idx: torch.Tensor,       # (B,M,2) long
    line_shared: torch.Tensor,    # (B,M,M) long, 共享原子或 −1
    bond_mask: torch.Tensor,      # (B,M) bool
) -> dict[str, torch.Tensor]:
    """当前几何的静态内坐标特征：键长 (B,M)、cosθ (B,M,M)。

    θ 的对 (a,b) 由 line_shared 给共享原子 s；键 a 的另一端 = bi_sum[a]−s
    （s 必为 a 的端点，数值恒等式免分支）。非法对（无共享原子 / 自对）置 0。
    闭环 τ 更新不动 r/θ（刚体旋转保内坐标），故每 batch 只算一次。
    """
    b = bond_idx.shape[0]
    ar = torch.arange(b, device=pos.device).unsqueeze(1)
    bi = bond_idx.clamp(min=0)
    p0 = pos[ar, bi[..., 0]]
    p1 = pos[ar, bi[..., 1]]
    bond_len = _safe_norm(p1 - p0)                              # (B,M)
    bond_len = bond_len * bond_mask.float()

    m = bond_idx.shape[1]
    valid = line_shared >= 0
    eye = torch.eye(m, device=pos.device, dtype=torch.bool).unsqueeze(0)
    valid = valid & ~eye
    sh = line_shared.clamp(min=0)                               # (B,M,M)
    bi_sum = bi.sum(-1)                                         # (B,M)
    ar3 = torch.arange(b, device=pos.device).view(b, 1, 1)
    n = pos.shape[1]
    oa = (bi_sum.unsqueeze(2) - sh).clamp(0, n - 1)             # 行键 a 的另一端
    ob = (bi_sum.unsqueeze(1) - sh).clamp(0, n - 1)             # 列键 b 的另一端
    va = pos[ar3, oa] - pos[ar3, sh]
    vb = pos[ar3, ob] - pos[ar3, sh]
    va = F.normalize(va, dim=-1)
    vb = F.normalize(vb, dim=-1)
    cos_th = (va * vb).sum(-1)
    cos_th = torch.where(valid, cos_th, torch.zeros_like(cos_th))
    return {"bond_len": bond_len, "cos_th": cos_th, "pos": pos}


def shuffle_tau(
    tau_cs: torch.Tensor,         # (B,Q,2)
    quad_mask: torch.Tensor,      # (B,Q) bool
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """分子内打乱 τ（D 臂：τ 敏感度探测）。无效位置 2.0 排最后，0/掩码位不动。"""
    if generator is None:
        key = torch.rand(tau_cs.shape[0], tau_cs.shape[1], device=tau_cs.device)
    else:
        key = torch.rand(tau_cs.shape[0], tau_cs.shape[1],
                         generator=generator, device=generator.device)
        key = key.to(tau_cs.device)
    key = key.masked_fill(~quad_mask, 2.0)
    perm = key.argsort(dim=1)
    return tau_cs.gather(1, perm.unsqueeze(-1).expand(-1, -1, 2))


def _shuffle_rows(
    x: torch.Tensor,              # (B,Q)
    mask: torch.Tensor,           # (B,Q) bool
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """分子内打乱 (B,Q) 状态（面臂 D 臂的 θ 打乱；shuffle_tau 的 1 维版）。"""
    if generator is None:
        key = torch.rand(x.shape[0], x.shape[1], device=x.device)
    else:
        key = torch.rand(x.shape[0], x.shape[1],
                         generator=generator, device=generator.device)
        key = key.to(x.device)
    key = key.masked_fill(~mask, 2.0)
    return x.gather(1, key.argsort(dim=1))


def _spd_bfs(n: int, bond_pairs: np.ndarray, cap: int = 8) -> np.ndarray:
    """原子图最短路径（BFS，n<=~60 的小图，collate 期开销可忽略）。

    返回值截断到 [0, cap]（cap 档含所有 >=cap 的对），与线图 SPD bias 同约定。
    """
    adj: list[list[int]] = [[] for _ in range(n)]
    for e in range(bond_pairs.shape[0]):
        i, j = int(bond_pairs[e, 0]), int(bond_pairs[e, 1])
        adj[i].append(j)
        adj[j].append(i)
    spd = np.full((n, n), cap, dtype=np.int64)
    for s in range(n):
        dist = np.full(n, -1, dtype=np.int64)
        dist[s] = 0
        q = [s]
        for u in q:
            du = dist[u] + 1
            if du >= cap:
                continue
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = du
                    q.append(v)
        np.clip(dist, 0, cap, out=dist)
        spd[s] = np.where(dist < 0, cap, dist)
    return spd


# --------------------------------------------------------------------------
# dataset / collate（PCQ pairs132k 原子对齐配对；plan 只取 quads，不取子树掩码）
# --------------------------------------------------------------------------
class TauPairDataset(QM9Dataset):
    """pairs132k cache（RDKit 输入）+ DFT 坐标 sidecar + 手术计划的 quad 部分。

    相对 ``pcqpair.PCQPairDataset`` 的减法：不构建 quad_sub/stretch/angle
    子树掩码（τ 空间更新不需要坐标重建），getitem 只读 quad 原子索引。
    val 按行位次 1/val_mod 切片（cache 无自带 split，与耦合/一体化线同协议）。
    """

    def __init__(
        self,
        cache_dir: str,
        dftpos_path: str,
        plan_dir: str,
        split_ids: tuple[int, ...] = (0,),
        carve: str = "train",
        val_mod: int = 50,
        subset: int = 0,
        plane_plan_dir: str | None = None,
    ):
        super().__init__(cache_dir, split_ids)
        from .corrector import load_plan_arrays

        n_cache = len(self.arrays["index"])
        side = np.load(dftpos_path)
        pos_dft = np.asarray(side["pos_dft"], dtype=np.float32)
        n_atoms = np.asarray(side["n_atoms"], dtype=np.int64)
        if len(n_atoms) != n_cache:
            raise ValueError(
                f"{dftpos_path} 行数（{len(n_atoms)}）与 cache（{n_cache}）不一致")
        self.dft_pos = pos_dft
        self.dft_offsets = np.concatenate(
            [[0], np.cumsum(n_atoms)]).astype(np.int64)

        self.plans = load_plan_arrays(plan_dir)
        if len(self.plans["n_atoms"]) < n_cache:
            raise ValueError(
                f"{plan_dir} 只覆盖 {len(self.plans['n_atoms'])} 行 < cache {n_cache}")
        self.quad_atoms = self.plans["quad_atoms"]
        self.quad_offsets = self.plans["quad_offsets"]

        # 面间角臂（plane_tau）：面计划 = 拓扑片段 + 面间键（build_plane_plans.py）
        self.ppl = None
        if plane_plan_dir:
            self.ppl = {
                k: np.load(os.path.join(plane_plan_dir, f"{k}.npy"),
                           mmap_mode="r")
                for k in ("frag_atoms", "frag_ptr", "frag_mol_offsets",
                          "ipb_atoms", "ipb_frags", "ipb_offsets", "n_atoms",
                          "frag_meta")
            }
            if len(self.ppl["n_atoms"]) < n_cache:
                raise ValueError(
                    f"{plane_plan_dir} 只覆盖 {len(self.ppl['n_atoms'])} 行"
                    f" < cache {n_cache}")

        rows = self.rows
        if carve == "train":
            rows = rows[(np.arange(len(rows)) % val_mod) != 0]
        elif carve == "val":
            rows = rows[(np.arange(len(rows)) % val_mod) == 0]
        elif carve not in (None, "all"):
            raise ValueError(f"未知 carve={carve!r}（train/val/all）")
        self.rows = rows
        if subset and 0 < subset < len(rows):
            self.rows = rows[:subset]

    def close(self) -> None:
        super().close()
        self.plans = {}
        self.dft_pos = np.zeros((0, 3), dtype=np.float32)

    def __getitem__(self, k: int) -> dict:
        item = super().__getitem__(k)
        row = int(self.rows[k])
        a0 = int(self.dft_offsets[row])
        a1 = int(self.dft_offsets[row + 1])
        pos_dft = self.dft_pos[a0:a1]
        if pos_dft.shape[0] != item["n"]:
            raise ValueError(
                f"pairs132k 行 {row}：DFT/cache 原子数不一致，原子对齐假设破裂")
        q0 = int(self.quad_offsets[row])
        q1 = int(self.quad_offsets[row + 1])
        quads = np.asarray(self.quad_atoms[q0:q1], dtype=np.int64).reshape(-1, 4)
        item_out = {
            "n": item["n"],
            "m": item["m"],
            "pos": item["pos"],
            "pos_dft": pos_dft,
            "atom_class": np.asarray(item["atom_class"], dtype=np.int64),
            "bond_pairs": item["bond_pairs"],
            "bond_class": item["bond_class"],
            "line_shared": item["line_shared"],
            "spd_line": item["spd_line"],
            "quads": quads,
            "gap_eV": float(item["targets"][0]),
        }
        if self.ppl is not None:
            f0 = int(self.ppl["frag_mol_offsets"][row])
            f1 = int(self.ppl["frag_mol_offsets"][row + 1])
            p0 = int(self.ppl["frag_ptr"][f0])
            p1 = int(self.ppl["frag_ptr"][f1])
            q0 = int(self.ppl["ipb_offsets"][row])
            q1 = int(self.ppl["ipb_offsets"][row + 1])
            item_out["frag_atoms"] = np.asarray(
                self.ppl["frag_atoms"][p0:p1], dtype=np.int64)
            item_out["frag_ptr"] = np.asarray(
                self.ppl["frag_ptr"][f0:f1 + 1], dtype=np.int64) - p0
            item_out["frag_meta"] = np.asarray(
                self.ppl["frag_meta"][f0:f1], dtype=np.int64)
            ipb = np.concatenate([
                np.asarray(self.ppl["ipb_atoms"][q0:q1], dtype=np.int64),
                np.asarray(self.ppl["ipb_frags"][q0:q1], dtype=np.int64),
            ], axis=1)                       # (P,4) = (u, v, frag_u, frag_v)
            item_out["ipb"] = ipb
        return item_out


def _orient_normal_tri_np(n, pos, atoms):
    """法向定向（plane_audit.orient_normal_tri 同规则，权威定义在审计脚本）：
    片段内序号最低的不共线三元组 (a,b,c)，n 取 cross(b-a,c-a) 正侧。"""
    na_ = len(atoms)
    for i in range(na_ - 2):
        a = atoms[i]
        ra = pos[a]
        for j in range(i + 1, na_ - 1):
            b = atoms[j]
            ab = pos[b] - ra
            for k in range(j + 1, na_):
                c = atoms[k]
                t = np.cross(ab, pos[c] - ra)
                if float(np.linalg.norm(t)) > 1e-3:
                    return n if float(t @ n) > 0 else -n
    return None


def _batch_plane_feats(pos_np, items, p_max):
    """按面计划从当前坐标现场计算面间角特征 [cos2θ, |sin2θ|]。

    与 scripts/eval/plane_audit.py 同口径：LSQ 拟合片段平面 -> 三元组定向
    法向 -> 投影到 ⊥轴(u->v)平面 -> 有号夹角 θ -> 偶不变量。
    返回 (feat (B,P,2) float32, theta (B,P) float32 rad 有向角,
    valid (B,P) bool)；几何退化（片段共线 / 法向 ∥ 轴 / 键长为零）
    的键 valid=False。有向 θ 供修正臂的 τ 空间加法状态（θ 相对
    τ 空间可加，手术已验证 1:1），偶不变量供特征。
    """
    b = len(items)
    feat = np.zeros((b, p_max, 2), dtype=np.float32)
    theta = np.zeros((b, p_max), dtype=np.float32)
    valid = np.zeros((b, p_max), dtype=bool)
    for k, it in enumerate(items):
        ipb = it["ipb"]
        if ipb.shape[0] == 0:
            continue
        pos_k = np.asarray(pos_np[k, :it["n"]], dtype=np.float64)
        ptr, fa = it["frag_ptr"], it["frag_atoms"]
        n_frag = len(ptr) - 1
        normals = np.zeros((n_frag, 3))
        ok_f = np.zeros(n_frag, dtype=bool)
        for f in range(n_frag):
            atoms = fa[ptr[f]:ptr[f + 1]]
            x = pos_k[atoms]
            xc = x - x.mean(axis=0)
            cov = xc.T @ xc / len(atoms)
            nv = np.linalg.eigh(cov)[1][:, 0]
            on = _orient_normal_tri_np(nv, pos_k, atoms)
            if on is not None:
                normals[f] = on
                ok_f[f] = True
        for p in range(ipb.shape[0]):
            u, v, f_a, f_b = (int(x) for x in ipb[p])
            if not (ok_f[f_a] and ok_f[f_b]):
                continue
            e = pos_k[v] - pos_k[u]
            le = float(np.linalg.norm(e))
            if le < 1e-6:
                continue
            e = e / le
            ma = normals[f_a] - (normals[f_a] @ e) * e
            mb = normals[f_b] - (normals[f_b] @ e) * e
            la, lb = float(np.linalg.norm(ma)), float(np.linalg.norm(mb))
            if la < 1e-3 or lb < 1e-3:
                continue
            ma, mb = ma / la, mb / lb
            c = float(np.clip(ma @ mb, -1.0, 1.0))
            s = float(np.cross(ma, mb) @ e)
            th = np.arctan2(s, c)
            feat[k, p, 0] = np.cos(2.0 * th)
            feat[k, p, 1] = abs(np.sin(2.0 * th))
            theta[k, p] = th
            valid[k, p] = True
    return feat, theta, valid


def _wrap_p180_torch(d: torch.Tensor) -> torch.Tensor:
    """无向平面周期 wrap 到 (−π/2, π/2]（plane_audit.wrap_p180 的 torch 版）。"""
    return torch.remainder(d + math.pi / 2, math.pi) - math.pi / 2


def _orbit_alpha(theta: torch.Tensor) -> torch.Tensor:
    """面间角的商空间坐标 α = |wrap_p180(θ)| ∈ [0, π/2]。

    商掉全部对称性（无向面 180° 周期 + 镜像 + 2 重对称翻面）。轨道上
    的距离 = |α1 − α2|，即"修到目标的任一对称像都算对"的轨道 loss
    的闭式形式（§48 口径层级的终点；§51 设计定稿）。
    """
    return _wrap_p180_torch(theta).abs()


def taunet_collate(items: list[dict], hybrid: bool = False) -> dict[str, torch.Tensor]:
    """ragged -> dense：键图 + quads + τ(cos,sin)/真值 Δτ 标签 + gap(meV)。

    面间角臂（items 带 "ipb" 键，plane_tau）：quad 槽位改装面间键，
    τ 通道 = 面间角偶不变量 [cos2θ, |sin2θ|]（镜像盲 + 180° 周期，
    轴手性/2 重对称噪声在特征层消除，§48），从**当前输入坐标**现场算
    （mix50 下随输入几何切换，oracle 态随 pos_dft 同步给出）。
    状态 = 有向 θ（theta_in / theta_tgt，rad，τ 空间可加）；监督 =
    轨道 loss |α(θ_final)−α(θ_tgt)|（dtau_target 占位恒零，不参与）。
    附加输出：same_plane (B,M,M) 同面注意力偏置矩阵、plane_desc (B,P,8)
    面描述符（拓扑量：尺寸/核心长/芳香/羰基）、theta_tgt_mask。
    """
    b = len(items)
    plane_mode = ("ipb" in items[0]) and not hybrid
    m_max = max(1, max(it["m"] for it in items))
    n_max = max(1, max(it["n"] for it in items))
    if plane_mode:
        q_max = max(1, max(it["ipb"].shape[0] for it in items))
    else:
        q_max = max(1, max(it["quads"].shape[0] for it in items))

    bond_idx = np.zeros((b, m_max, 2), dtype=np.int64)
    bond_class = np.zeros((b, m_max), dtype=np.int64)
    bond_z = np.zeros((b, m_max, 2), dtype=np.int64)
    bond_mask = np.zeros((b, m_max), dtype=bool)
    line_shared = np.full((b, m_max, m_max), -1, dtype=np.int64)
    spd_line = np.zeros((b, m_max, m_max), dtype=np.int64)
    pos = np.zeros((b, n_max, 3), dtype=np.float32)
    pos_dft = np.zeros((b, n_max, 3), dtype=np.float32)
    quads = np.zeros((b, q_max, 4), dtype=np.int64)
    quad_mask = np.zeros((b, q_max), dtype=bool)
    is_plane = np.zeros((b, q_max), dtype=bool)
    quad_bond = np.full((b, q_max), -1, dtype=np.int64)
    quad_side = np.full((b, q_max, 2), -1, dtype=np.int64)
    gap = np.zeros(b, dtype=np.float32)
    atom_z = np.zeros((b, n_max), dtype=np.int64)
    atom_mask = np.zeros((b, n_max), dtype=bool)
    spd_atom = np.zeros((b, n_max, n_max), dtype=np.int64)

    for k, it in enumerate(items):
        n, m = it["n"], it["m"]
        pos[k, :n] = it["pos"]
        pos_dft[k, :n] = it["pos_dft"]
        gap[k] = it["gap_eV"] * 1000.0           # eV -> meV（与全实验口径一致）
        atom_z[k, :n] = it["atom_class"]
        atom_mask[k, :n] = True
        spd_atom[k, :n, :n] = _spd_bfs(n, it["bond_pairs"], cap=8)
        bmap = {}
        for t in range(m):
            i = int(it["bond_pairs"][t, 0])
            j = int(it["bond_pairs"][t, 1])
            bond_idx[k, t] = (i, j)
            bond_class[k, t] = int(it["bond_class"][t])
            bond_z[k, t] = (it["atom_class"][i], it["atom_class"][j])
            bmap[(i, j)] = t                     # pairs 已按 (min,max) 排序
        bond_mask[k, :m] = True
        line_shared[k, :m, :m] = it["line_shared"]
        spd_line[k, :m, :m] = it["spd_line"]
        if plane_mode:
            for p in range(it["ipb"].shape[0]):
                u, v = int(it["ipb"][p, 0]), int(it["ipb"][p, 1])
                qb = bmap.get((min(u, v), max(u, v)), -1)
                if qb < 0:
                    continue               # 轴键不在键图里（不应发生）
                quad_mask[k, p] = True
                quad_bond[k, p] = qb
                quad_side[k, p] = (qb, qb)  # 占位：面臂无侧键，Δτ 头不用
        else:
            for q in range(it["quads"].shape[0]):
                a, f_, r, d = (int(x) for x in it["quads"][q])
                quads[k, q] = (a, f_, r, d)
                quad_mask[k, q] = True
                quad_bond[k, q] = bmap.get((min(f_, r), max(f_, r)), -1)
                quad_side[k, q, 0] = bmap.get((min(a, f_), max(a, f_)), -1)
                quad_side[k, q, 1] = bmap.get((min(r, d), max(r, d)), -1)

    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    batch = {
        "bond_idx": to_t(bond_idx),
        "bond_class": to_t(bond_class),
        "bond_z": to_t(bond_z),
        "bond_mask": to_t(bond_mask),
        "atom_z": to_t(atom_z),
        "atom_mask": to_t(atom_mask),
        "spd_atom": to_t(spd_atom),
        "line_shared": to_t(line_shared),
        "spd_line": to_t(spd_line),
        "pos": to_t(pos),
        "pos_dft": to_t(pos_dft),
        "quads": to_t(quads),
        "quad_mask": to_t(quad_mask),
        "quad_bond": to_t(quad_bond),
        "quad_side": to_t(quad_side),
        "gap": to_t(gap),
    }
    if plane_mode:
        # 同面矩阵 + 面描述符（纯拓扑，来自计划；几何量只有 θ 现场算）
        same_plane = np.zeros((b, m_max, m_max), dtype=np.int64)
        plane_desc = np.zeros((b, q_max, 8), dtype=np.float32)
        for k, it in enumerate(items):
            m = it["m"]
            a2b = {}
            for t in range(m):
                i, j = (int(x) for x in it["bond_pairs"][t])
                a2b.setdefault(i, []).append(t)
                a2b.setdefault(j, []).append(t)
            ptr, fa, fm = it["frag_ptr"], it["frag_atoms"], it["frag_meta"]
            for f in range(len(ptr) - 1):
                ts = sorted({t for a in fa[ptr[f]:ptr[f + 1]]
                             for t in a2b.get(int(a), ())})
                if ts:
                    idx = np.asarray(ts, dtype=np.int64)
                    same_plane[k][np.ix_(idx, idx)] = 1
            for p in range(it["ipb"].shape[0]):
                fa_, fb_ = int(it["ipb"][p, 2]), int(it["ipb"][p, 3])
                ma, mb = fm[fa_], fm[fb_]
                plane_desc[k, p] = [ma[0] / 12, ma[1] / 6,
                                    float(ma[2] == 1), float(ma[2] == 2),
                                    mb[0] / 12, mb[1] / 6,
                                    float(mb[2] == 1), float(mb[2] == 2)]
        batch["same_plane"] = to_t(same_plane)
        batch["plane_desc"] = to_t(plane_desc)
        # θ 现场算：输入态（特征源）与 DFT 态（轨道 loss 目标 / oracle 臂）
        _fr, th_r, ok_r = _batch_plane_feats(pos, items, q_max)
        _fd, th_d, ok_d = _batch_plane_feats(pos_dft, items, q_max)
        quad_mask &= ok_r                   # 输入几何退化的面间键摘口罩
        batch["quad_mask"] = to_t(quad_mask)
        mf = batch["quad_mask"].float()
        batch["theta_in"] = to_t(th_r) * mf
        batch["theta_tgt"] = to_t(th_d) * to_t(quad_mask & ok_d).float()
        batch["theta_tgt_mask"] = to_t(quad_mask & ok_d)
        batch["dtau_target"] = torch.zeros(
            b, q_max, dtype=torch.float32)  # 面臂监督走轨道 loss（θ_tgt）
        valid = batch["quad_mask"]
        assert bool((batch["quad_bond"][valid] >= 0).all()), "面间键映射失败"
        return batch
    # τ(cos,sin)：RDKit 输入态与 DFT oracle 态；真值 Δτ = τ_DFT − τ_RDKit（wrap）
    tau_rdkit = torch.stack(batch_torsion_cossin(batch["pos"], batch["quads"]), -1)
    tau_dft = torch.stack(batch_torsion_cossin(batch["pos_dft"], batch["quads"]), -1)
    cosd = tau_dft[..., 0] * tau_rdkit[..., 0] + tau_dft[..., 1] * tau_rdkit[..., 1]
    sind = tau_dft[..., 1] * tau_rdkit[..., 0] - tau_dft[..., 0] * tau_rdkit[..., 1]
    qmf = batch["quad_mask"].unsqueeze(-1).float()
    batch["tau_cs"] = tau_rdkit * qmf
    batch["tau_cs_dft"] = tau_dft * qmf
    batch["dtau_target"] = torch.atan2(sind, cosd) * batch["quad_mask"].float()
    # quad 的键映射必须齐全（否则 Δτ 头读到错键）
    valid = batch["quad_mask"]
    assert bool((batch["quad_bond"][valid] >= 0).all()), "quad 中心键映射失败"
    assert bool((batch["quad_side"][valid] >= 0).all()), "quad 侧键映射失败"
    if hybrid:
        # ③面间掩码：quad 中心键 ∈ ipb（面间键）→ 轨道 loss；其余④⑤→有向 loss
        for i, it in enumerate(items):
            if "ipb" not in it:
                continue
            ipb_set = {tuple(sorted((int(x), int(y))))
                       for x, y in np.asarray(it["ipb"])[:, :2]}
            qd = np.asarray(it["quads"])
            for j in range(qd.shape[0]):
                cb = tuple(sorted((int(qd[j, 1]), int(qd[j, 2]))))
                is_plane[i, j] = cb in ipb_set
        batch["is_plane"] = to_t(is_plane)
    return batch


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class _RBF(nn.Module):
    def __init__(self, n_rbf: int, d_min: float, d_max: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(d_min, d_max, n_rbf))
        self.gamma = (n_rbf / max(d_max - d_min, 1e-6)) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers.view(1, -1)) ** 2)


class _Block(nn.Module):
    """pre-LN biased attention + FFN（Graphormer 式可加偏置 attention）。"""

    def __init__(self, dim: int, heads: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_mult * dim), nn.GELU(),
            nn.Linear(ffn_mult * dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor,
                key_pad: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        mask = bias.masked_fill(key_pad[:, None, :], float("-inf"))
        b, m = mask.shape[:2]
        mask = (mask.to(h.dtype).unsqueeze(1)
                .expand(b, self.attn.num_heads, m, m)
                .reshape(b * self.attn.num_heads, m, m))
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class _Cross(nn.Module):
    """pre-LN cross-attention + FFN（q 读 kv，带可加偏置；双图互灌用）。"""

    def __init__(self, dim: int, heads: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_mult * dim), nn.GELU(),
            nn.Linear(ffn_mult * dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, bias: torch.Tensor,
                kv_pad: torch.Tensor) -> torch.Tensor:
        hq, hkv = self.ln_q(q), self.ln_kv(kv)
        mask = bias.masked_fill(kv_pad[:, None, :], float("-inf"))
        b, nq, nk = mask.shape
        mask = (mask.to(hq.dtype).unsqueeze(1)
                .expand(b, self.attn.num_heads, nq, nk)
                .reshape(b * self.attn.num_heads, nq, nk))
        a, _ = self.attn(hq, hkv, hkv, attn_mask=mask, need_weights=False)
        q = q + self.drop(a)
        q = q + self.drop(self.ffn(self.ln2(q)))
        return q


class TauNet(nn.Module):
    """键图 transformer + 闭环 τ 更新。状态只有 τ，更新只有加法。"""

    def __init__(self, cfg: TauNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or TauNetConfig()
        c = self.cfg
        d = c.dim
        self.bond_emb = nn.Embedding(c.n_bond_types, d, padding_idx=0)
        # 端点原子特征（atom_feat，A1）：两端点共用一个嵌入表（求和天然
        # 对端点顺序不变）；0 是真实类不是 pad（pad 节点被 bond_mask 屏蔽）
        self.atom_emb = (nn.Embedding(c.n_atom_types, d)
                         if c.atom_feat else None)
        self.rbf = _RBF(c.n_rbf, c.rbf_min, c.rbf_max)
        self.r_proj = nn.Linear(c.n_rbf, d)
        # τ 通道：quad 模式 [cosτ, sinτ, is_rot]（3）；
        # plane_tau 模式 [cos2θ, |sin2θ|, 面描述符 x8, is_plane]（11）
        self.tau_proj = nn.Linear(11 if c.plane_tau else 3, d)
        # 同面偏置（plane_tau）：两端点共处一个面片段的键对加可学习 bias，
        # "面"由此成为模型可指认的对象（§51 设计定稿"模型要能看到面"）
        self.same_plane_emb = nn.Embedding(2, 1) if c.plane_tau else None
        self.th_bias = nn.Linear(2 * c.n_th_fourier, 1)
        self.spd_emb = nn.Embedding(c.spd_cap + 1, 1)
        self.self_bias = nn.Parameter(torch.zeros(1))
        self.blocks = nn.ModuleList([
            _Block(d, c.n_heads, c.ffn_mult, c.dropout) for _ in range(c.n_layers)
        ])
        # 双图（atom_graph）：原子通道 + 每键↔原子 cross-attn（DeMol 式拓扑，
        # 但几何仍是内坐标特征，不是坐标距离编码）
        if c.atom_graph:
            self.atom_node_emb = nn.Embedding(c.n_atom_types, d)
            self.atom_blocks = nn.ModuleList([
                _Block(d, c.n_heads, c.ffn_mult, c.dropout)
                for _ in range(c.n_layers)
            ])
            self.spd_atom_emb = nn.Embedding(c.spd_cap + 1, 1)
            self.atom_self_bias = nn.Parameter(torch.zeros(1))
            self.cross_ba = nn.ModuleList([          # bond 读 atom
                _Cross(d, c.n_heads, c.ffn_mult, c.dropout)
                for _ in range(c.n_layers)
            ])
            self.cross_ab = nn.ModuleList([          # atom 读 bond
                _Cross(d, c.n_heads, c.ffn_mult, c.dropout)
                for _ in range(c.n_layers)
            ])
            self.inc_emb = nn.Embedding(2, 1)        # 键-原子关联偏置
            if c.eucl_feat:
                # 欧氏距离 RBF 偏置（穿空间三维上下文）：centers 0..eucl_max，
                # proj zero-init 起步恒等（与 Δτ 头同口径，渐进学习）
                self.register_buffer(
                    "eucl_centers", torch.linspace(0.0, c.eucl_max, c.n_eucl_rbf))
                self.eucl_gamma = (c.n_eucl_rbf / max(c.eucl_max, 1e-6)) ** 2
                self.eucl_proj = nn.Linear(c.n_eucl_rbf, 1)
                nn.init.zeros_(self.eucl_proj.weight)
                nn.init.zeros_(self.eucl_proj.bias)
        self.final_ln = nn.LayerNorm(d)
        # Δτ 头：读中心键 + 两侧键表示与当前 τ；zero-init 起步恒等
        # vm_k>0 时输出 4K（K logit + 2K μ(cos,sin) + K κ），见 dtau_head_vm
        out_dim = c.cls_bins if c.cls_bins > 0 else (4 * c.vm_k if c.vm_k > 0 else 1)
        self.head_dtau = nn.Sequential(
            nn.Linear(3 * d + 2, d), nn.GELU(),
            nn.Linear(d, out_dim),
        )
        nn.init.zeros_(self.head_dtau[-1].weight)
        nn.init.zeros_(self.head_dtau[-1].bias)
        # hurdle 符号头（仅 plane_hurdle_head 创建，避免旧检查点 strict 加载缺键）
        if c.plane_hurdle_head:
            self.head_sign = nn.Sequential(
                nn.Linear(3 * d + 2, d), nn.GELU(),
                nn.Linear(d, 1),
            )
            nn.init.zeros_(self.head_sign[-1].weight)
            nn.init.zeros_(self.head_sign[-1].bias)
        self.head_gap = nn.Linear(d, 1)            # masked 均值池化后单线性
        if c.energy_head or c.gan:
            self.head_energy = nn.Linear(d, 1)     # 能量头（排序监督，分子级池化）
        if c.gan:
            # GAN 判别器键级读 tau（mean_pool(h) 对 tau 不敏感→D 不分离已败）：
            # 每 quad 读中心键+两侧键表示+当前 tau→per-quad logit，tau 直接敏感。
            self.head_disc = nn.Sequential(
                nn.Linear(3 * d + 2, d), nn.GELU(), nn.Linear(d, 1))
        # gap 标准化（数据驱动，训练前由 run_taunet 填入）
        self.register_buffer("gap_mean", torch.zeros(1))
        self.register_buffer("gap_std", torch.ones(1))

    # ---- 特征 ----
    def _bond_tau_feat(self, tau_cs: torch.Tensor, batch: dict) -> torch.Tensor:
        """把 quad/面间键的 τ 特征落到中心键节点：bt[b, quad_bond] = [τ..., 1]。
        通道数随 tau_cs 自适应（quad 3 / plane 11）。"""
        b, m = batch["bond_mask"].shape
        ch = tau_cs.shape[-1] + 1
        bt = torch.zeros(b, m, ch, device=tau_cs.device, dtype=tau_cs.dtype)
        qb = batch["quad_bond"]
        valid = batch["quad_mask"] & (qb >= 0)
        src = torch.cat([tau_cs, valid.unsqueeze(-1).to(tau_cs.dtype)], dim=-1)
        flat_idx = qb.clamp(min=0) + torch.arange(
            b, device=tau_cs.device).view(-1, 1) * m
        bt.view(-1, ch)[flat_idx[valid]] = src[valid]
        return bt

    def _bias(self, feats: dict, batch: dict) -> torch.Tensor:
        cos_th = feats["cos_th"]
        b, m = cos_th.shape[:2]
        bias = self.th_bias(_th_fourier(cos_th, self.cfg.n_th_fourier)).squeeze(-1)
        spd = batch["spd_line"].clamp(min=0, max=self.cfg.spd_cap)
        bias = bias + self.spd_emb(spd).squeeze(-1)
        if self.cfg.plane_tau:
            # 同面偏置：两端点共处一个面片段的键对加可学习 bias，
            # "面"由此成为模型可指认的对象
            bias = bias + self.same_plane_emb(batch["same_plane"]).squeeze(-1)
        eye = torch.eye(m, device=cos_th.device, dtype=torch.bool).unsqueeze(0)
        bias = bias + eye.float() * self.self_bias
        return bias

    def encode(self, feats: dict, tau_cs: torch.Tensor, batch: dict) -> torch.Tensor:
        h = (self.bond_emb(batch["bond_class"].clamp(0, self.cfg.n_bond_types - 1))
             + self.r_proj(self.rbf(feats["bond_len"]))
             + self.tau_proj(self._bond_tau_feat(tau_cs, batch)))
        if self.atom_emb is not None:
            bz = batch["bond_z"].clamp(0, self.cfg.n_atom_types - 1)
            h = h + self.atom_emb(bz[..., 0]) + self.atom_emb(bz[..., 1])
        bias = self._bias(feats, batch)
        key_pad = ~batch["bond_mask"]
        if self.cfg.atom_graph:
            return self._encode_dual(h, bias, key_pad, batch, feats["pos"])
        for blk in self.blocks:
            h = blk(h, bias, key_pad)
        return self.final_ln(h) * batch["bond_mask"].unsqueeze(-1).to(h.dtype)

    def _encode_dual(self, h: torch.Tensor, bias: torch.Tensor,
                     key_pad: torch.Tensor, batch: dict,
                     pos: torch.Tensor | None = None) -> torch.Tensor:
        """双图前向：键图 self-attn（内坐标 bias）+ 原子图 self-attn（SPD
        bias）+ 双向 cross-attn（关联偏置：键是否以该原子为端点）。
        返回键节点表示（gap/Δτ 头仍只读键图，与单图版同口径）。"""
        c = self.cfg
        ha = self.atom_node_emb(
            batch["atom_z"].clamp(0, c.n_atom_types - 1))
        n = ha.shape[1]
        bias_a = self.spd_atom_emb(
            batch["spd_atom"].clamp(0, c.spd_cap)).squeeze(-1)
        eye_a = torch.eye(n, device=ha.device, dtype=torch.bool).unsqueeze(0)
        bias_a = bias_a + eye_a.float() * self.atom_self_bias
        if c.eucl_feat and pos is not None:
            # 欧氏距离 RBF 偏置：活动输入几何（mix50 下随 geom_pos 走，与
            # 键长/键角特征同几何，DFT 输入样本一致）的穿空间原子对距离。
            diff = pos.unsqueeze(2) - pos.unsqueeze(1)        # (B,N,N,3)
            dist = diff.norm(dim=-1).clamp(max=c.eucl_max)    # (B,N,N)
            eb = torch.exp(-self.eucl_gamma * (
                dist.unsqueeze(-1) - self.eucl_centers.view(1, 1, -1)) ** 2)
            eb = self.eucl_proj(eb).squeeze(-1)               # (B,N,N)
            am = batch["atom_mask"]
            eb = eb * (am.unsqueeze(2) & am.unsqueeze(1)).float()
            bias_a = bias_a + eb
        atom_pad = ~batch["atom_mask"]
        # 键-原子关联 (B,M,N)：键 t 以原子 i 为端点
        ar_n = torch.arange(n, device=ha.device)
        inc = ((batch["bond_idx"][..., 0:1] == ar_n)
               | (batch["bond_idx"][..., 1:2] == ar_n)).long()
        cbias = self.inc_emb(inc).squeeze(-1)              # (B,M,N)
        for l in range(c.n_layers):
            h = self.blocks[l](h, bias, key_pad)
            ha = self.atom_blocks[l](ha, bias_a, atom_pad)
            h = self.cross_ba[l](h, ha, cbias, atom_pad)
            ha = self.cross_ab[l](ha, h, cbias.transpose(1, 2), key_pad)
        return self.final_ln(h) * batch["bond_mask"].unsqueeze(-1).to(h.dtype)

    def dtau_head(self, h: torch.Tensor, tau_cs: torch.Tensor, batch: dict) -> torch.Tensor:
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([
            h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tau_cs,
        ], dim=-1)
        if self.cfg.cls_bins > 0:
            k = self.cfg.cls_bins
            raw = self.head_dtau(feat)                     # (B,Q,K) logits
            self._cls_logits = raw
            centers = (torch.arange(k, device=feat.device).float() + 0.5) \
                * (2 * math.pi / k) - math.pi
            dt = centers[raw.argmax(-1)]                   # 硬 mode（预测最可能 basin）
            return dt * batch["quad_mask"].float()
        dt = torch.tanh(self.head_dtau(feat)).squeeze(-1) * self.cfg.max_dtau
        return dt * batch["quad_mask"].float()

    def _dtau_plane_dir(self, h: torch.Tensor, tf: torch.Tensor,
                        theta: torch.Tensor, batch: dict) -> torch.Tensor:
        """DFT 定方向 + 可学步长（学长方案，12-08 用户拍板，仅 plane_tau）。

        方向 = DFT 系统性偏好（§53：全部六类面型 DFT 都更共面，位移
        −4.0~−11.5°）= −sign(wrap_p180 θ)，把商空间坐标 α 往 0 压；
        不学方向（§53 诊断：逐样本方向互抵，学方向是塌零均衡的帮凶）。
        幅度 = sigmoid(head)∈[0,1] × 当前限幅 cfg.max_dtau（训练 loop
        余弦退火 60°→10°，"先大修一下再慢慢变小"）。zero-init 头 →
        sigmoid(0)=0.5，起步 = 限幅一半的大修；轨道 loss（msk 只在
        RDKit 输入样本上算）把幅度拉到逐键条件中位修正量，过冲被罚。
        θ 过 0 后 sign 翻转自动回拉，方向场始终指向共面。
        """
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([
            h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tf[..., :2],
        ], dim=-1)
        mag = torch.sigmoid(self.head_dtau(feat)).squeeze(-1)
        direction = -torch.sign(_wrap_p180_torch(theta))
        dt = direction * mag * self.cfg.max_dtau
        return dt * batch["quad_mask"].float()

    def _dtau_plane_orbit(self, h: torch.Tensor, tf: torch.Tensor,
                          theta: torch.Tensor, batch: dict) -> torch.Tensor:
        """轨道空间修正头（12-08 §57 方向 bug 修复，仅 plane_tau）。

        学**镜像不变**的轨道修正 Δα（tanh×cap∈[−cap,+cap]），换算 θ 空间
        δ = sign(wrap_p180 θ)·Δα：Δα>0 把 |θ| 推大（away 远离共面），<0 压向
        共面（toward）。关键：学的量 Δα 镜像不变，轨道 loss α=|wrap_p180 θ|
        对 Δα 的梯度跨镜像对**同号**（sign(θ) 在 δ 与 dα/dδ 里相消）→ 无互抵
        → 不塌零（plain 有符号 θ 头镜像互抵塌零，§53）；且 toward/away 都能修
        （修 dir_dft 硬编码压向共面把 39.6% DFT 更扭转键修反的 bug）。
        目标 Δα=α_d−α_r 镜像不变，loss 退化为干净回归。zero-init tanh 起步 0。
        """
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([
            h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tf[..., :2],
        ], dim=-1)
        dalpha = torch.tanh(self.head_dtau(feat)).squeeze(-1) * self.cfg.max_dtau
        direction = torch.sign(_wrap_p180_torch(theta))
        dt = direction * dalpha
        return dt * batch["quad_mask"].float()

    def _dtau_plane_hurdle(self, h: torch.Tensor, tf: torch.Tensor,
                           theta: torch.Tensor, batch: dict) -> torch.Tensor:
        """hurdle 两部分头（12-08 §58 用户"二分类回归"，仅 plane_tau）。

        符号头 P(away)=sigmoid(head_sign)∈[0,1]（分类）+ 幅度头
        mag=sigmoid(head_dtau)×cap∈[0,cap]（恒正回归），Δα=(2P−1)·mag，
        δ_θ=sign(wrap_p180 θ)·Δα。**幅度恒正→无正负抵消→治单 tanh 有符号
        回归的 toward 大跳跃收缩**（符号不确定性隔离在分类头，不污染幅度）。
        Δα/|Δα|/sign 均镜像不变→轨道 loss 梯度跨镜像对同号→不塌。
        zero-init：P=0.5、mag=0.5cap → Δα=0 起步恒等。
        """
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([
            h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tf[..., :2],
        ], dim=-1)
        p_away = torch.sigmoid(self.head_sign(feat)).squeeze(-1)
        mag = torch.sigmoid(self.head_dtau(feat)).squeeze(-1) * self.cfg.max_dtau
        dalpha = (2.0 * p_away - 1.0) * mag
        direction = torch.sign(_wrap_p180_torch(theta))
        dt = direction * dalpha
        return dt * batch["quad_mask"].float()

    def dtau_head_vm(self, h: torch.Tensor, tau_cs: torch.Tensor,
                     batch: dict) -> dict[str, torch.Tensor]:
        """Δτ 的 von Mises 混合分布头（K 分量 logit/μ/κ）。

        zero-init → 各分量 μ=0、κ=softplus(0)≈0.69（近均匀）、权重均匀：
        起步 = "零修正 + 诚实的不确定"。施加量 dt = 混合圆均值（限幅
        ±max_dtau）。诊断量 w_max/kappa_dom 一并返回（eval 用）。
        """
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([
            h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tau_cs,
        ], dim=-1)
        k = self.cfg.vm_k
        raw = self.head_dtau(feat).view(*feat.shape[:-1], k, 4)
        logits = raw[..., 0]
        mu_dir = F.normalize(raw[..., 1:3] + h.new_tensor([1.0, 0.0]), dim=-1)
        mu = torch.atan2(mu_dir[..., 1], mu_dir[..., 0])
        kappa = F.softplus(raw[..., 3]) + 1e-3
        w = torch.softmax(logits.float(), dim=-1)                # (B,Q,K)
        csum = (w * mu_dir[..., 0].float()).sum(-1)
        ssum = (w * mu_dir[..., 1].float()).sum(-1)
        dt = torch.atan2(ssum, csum).clamp(-self.cfg.max_dtau, self.cfg.max_dtau)
        dt = dt.to(h.dtype) * batch["quad_mask"].float()
        kappa_dom = kappa.float().gather(
            -1, w.argmax(-1, keepdim=True)).squeeze(-1)
        return {"logits": logits, "mu": mu, "kappa": kappa, "dt": dt,
                "w_max": w.max(-1).values, "kappa_dom": kappa_dom}
    def gap_head(self, h: torch.Tensor, batch: dict) -> torch.Tensor:
        m = batch["bond_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head_gap(pooled).squeeze(-1) * self.gap_std + self.gap_mean

    def energy_head(self, h: torch.Tensor, batch: dict,
                    tau: torch.Tensor | None = None) -> torch.Tensor:
        if self.cfg.gan:
            # 键级判别器：每 quad 读中心键+两侧键+当前 tau（tau 直接敏感）
            ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
            qb = batch["quad_bond"].clamp(min=0)
            qs = batch["quad_side"].clamp(min=0)
            feat = torch.cat([h[ar, qb], h[ar, qs[..., 0]],
                              h[ar, qs[..., 1]], tau], dim=-1)
            logit = self.head_disc(feat).squeeze(-1)        # (B,Q)
            qm = batch["quad_mask"].float()
            return (logit * qm).sum(1) / qm.sum(1).clamp(min=1.0)
        m = batch["bond_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head_energy(pooled).squeeze(-1)   # 相对能量（排序监督，无 std/mean）

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        rounds: int | None = None,
        geom_pos: torch.Tensor | None = None,
        tau0: torch.Tensor | None = None,
        shuffle: bool = False,
        detach_inter: bool = False,
        vm_selective: bool = False,
    ) -> dict[str, torch.Tensor]:
        """闭环前向：R 轮 (encode -> Δτ -> τ 加法)，末轮状态出 gap。

        rounds=0 = T0 臂（不看修正头，直接用输入 τ 出 gap）。
        geom_pos/tau0 供 C 臂（DFT oracle：θ/r/τ 全换 DFT）与外部传入。
        plane_tau 模式：状态 = 有向面间角 θ（tau0 语义随之变为 θ），
        走 _forward_plane。
        vm_selective（仅 vm_k>0 的 eval 臂 E）：只对高置信键施加修正
        （主分量权重>0.8 且 κ>10，≈σ<18°），诊断"只修有把握的"是否有益。
        """
        c = self.cfg
        r = c.rounds if rounds is None else rounds
        pos = batch["pos"] if geom_pos is None else geom_pos
        feats = build_geom_feats(pos, batch["bond_idx"],
                                 batch["line_shared"], batch["bond_mask"])
        if c.plane_tau:
            return self._forward_plane(batch, r, feats, tau0, shuffle,
                                       detach_inter)
        tau = batch["tau_cs"] if tau0 is None else tau0
        if shuffle:
            tau = shuffle_tau(tau, batch["quad_mask"])
        dt_cum = torch.zeros_like(batch["dtau_target"])
        vm_last: dict[str, torch.Tensor] | None = None
        for t in range(r):
            h = self.encode(feats, tau, batch)
            if c.vm_k > 0:
                vm_last = self.dtau_head_vm(h, tau, batch)
                dt = vm_last["dt"]
                if vm_selective:
                    conf = (vm_last["w_max"] > 0.8) & (vm_last["kappa_dom"] > 10.0)
                    dt = dt * conf.to(dt.dtype)
            else:
                dt = self.dtau_head(h, tau, batch)
            dt_cum = dt_cum + dt
            tau = tau_add(tau, dt)
            if detach_inter and t < r - 1:
                tau = tau.detach()
        tau_final = tau.detach() if c.detach_dtau_gap else tau
        h = self.encode(feats, tau_final, batch)   # 修正后几何上的闭环前向
        out = {"gap": self.gap_head(h, batch), "dtau_cum": dt_cum}
        if vm_last is not None:
            out["vm"] = vm_last
        if c.cls_bins > 0 and getattr(self, "_cls_logits", None) is not None:
            out["cls_logits"] = self._cls_logits
        if c.energy_head or c.gan:
            out["energy"] = self.energy_head(h, batch, tau_final)
        return out

    def _forward_plane(
        self,
        batch: dict[str, torch.Tensor],
        rounds: int,
        feats: dict[str, torch.Tensor],
        tau0: torch.Tensor | None,
        shuffle: bool,
        detach_inter: bool,
    ) -> dict[str, torch.Tensor]:
        """面间角闭环：状态 = 有向 θ（τ 空间精确可加，θ_new=θ+δ），
        特征 = [cos2θ, sin2θ（有符号）, 面描述符 x8]（180° 圆周忠实坐标 +
        拓扑描述）。

        商空间对称性（无向面 180° 周期 + 镜像 + 2 重翻面）不在状态层处理，
        由轨道 loss 商掉（taunet_loss 的 _orbit_alpha）。每轮限幅 ±max_dtau
        （dtau_head 的 tanh），链式多轮 = "第三相对第二"的相对修正。

        §52 教训：sin2θ 取 abs（镜像盲）会让镜像对的轨道 loss 之和对 δ
        精确平坦（梯度恒零，修正器收敛到零动作）。输入态符号是可观测
        状态（orient_normal 拓扑定向），必须保留；目标侧对称性由 loss 商。
        """
        theta = batch["theta_in"] if tau0 is None else tau0
        if shuffle:
            theta = _shuffle_rows(theta, batch["quad_mask"])
        desc = batch["plane_desc"]
        dt_cum = torch.zeros_like(theta)
        for t in range(rounds):
            tf = torch.cat([torch.cos(2.0 * theta).unsqueeze(-1),
                            torch.sin(2.0 * theta).unsqueeze(-1),
                            desc], dim=-1)
            h = self.encode(feats, tf, batch)
            if self.cfg.plane_hurdle_head:
                dt = self._dtau_plane_hurdle(h, tf, theta, batch)
            elif self.cfg.plane_orbit_head:
                dt = self._dtau_plane_orbit(h, tf, theta, batch)
            elif self.cfg.plane_dir_dft:
                dt = self._dtau_plane_dir(h, tf, theta, batch)
            else:
                dt = self.dtau_head(h, tf[..., :2], batch)
            dt_cum = dt_cum + dt
            theta = theta + dt                  # dt 已被 quad_mask 屏蔽
            if detach_inter and t < rounds - 1:
                theta = theta.detach()
        theta_f = theta.detach() if self.cfg.detach_dtau_gap else theta
        tf = torch.cat([torch.cos(2.0 * theta_f).unsqueeze(-1),
                        torch.sin(2.0 * theta_f).unsqueeze(-1),
                        desc], dim=-1)
        h = self.encode(feats, tf, batch)       # 修正后几何上的闭环前向
        return {"gap": self.gap_head(h, batch), "dtau_cum": dt_cum,
                "theta_final": theta}


def vm_mixture_nll(
    vm: dict[str, torch.Tensor],
    target: torch.Tensor,          # (B,Q) 弧度真值 Δτ
    mask: torch.Tensor,            # (B,Q) float
) -> tuple[torch.Tensor, torch.Tensor]:
    """von Mises 混合 NLL（fp32）：−log Σ_k w_k·VM(x; μ_k, κ_k)。

    log VM = κ·cos(x−μ) − log(2π·I₀(κ))；log I₀(κ) = log(i0e(κ)) + κ。
    返回 (masked 均值, 逐键 NLL)。均匀分布 floor = log(2π) ≈ 1.838。
    """
    x = target.unsqueeze(-1).float()
    mu = vm["mu"].float()
    kappa = vm["kappa"].float()
    logits = vm["logits"].float()
    log_i0 = torch.log(torch.special.i0e(kappa)) + kappa
    logpdf = kappa * torch.cos(x - mu) - math.log(2.0 * math.pi) - log_i0
    # 混合权重必须归一化（log_softmax）：裸 logits 不扫和，模型会把全部
    # logit 同步推高白赚 logK（冒烟实锤：l_tau 无界下探、EMA 零初始化
    # NLL=−0.08 ≈ 1.838−log6 的精确印证）。
    logw = torch.log_softmax(logits, dim=-1)
    nll = -torch.logsumexp(logw + logpdf, dim=-1)                # (B,Q)
    agg = (nll * mask).sum() / mask.sum().clamp(min=1.0)
    return agg, nll


# --------------------------------------------------------------------------
# loss / 评测四臂
# --------------------------------------------------------------------------
def taunet_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: TauNetConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """两项：|Δgap|(meV) + λ·τ项。τ 项：vm_k>0 = VM 混合 NLL（nats，fp32）；
    plane_tau = 面间角轨道 loss |α(θ_final)−α(θ_tgt)|（α=|wrap_p180|，商空间
    坐标，"修到任一对称像都算对"，fp32）；mask 优先取 batch["tau_sup_mask"]
    （mix50 下只监督 RDKit 输入样本，§53 零和修复）；否则 = |Δτ_cum − 真值|。"""
    l_gap = (out["gap"] - batch["gap"]).abs().mean()
    m = batch["quad_mask"].float()
    extra: dict[str, float] = {}
    if cfg.cls_bins > 0:
        # 离散 bin 分类 CE（预测 mode，§62 轮5）：Δτ 真值落 bin，强梯度搬 logits
        tm = batch.get("tau_sup_mask")
        if tm is None:
            tm = m
        k = cfg.cls_bins
        bw = 2 * math.pi / k
        tgt_bin = ((batch["dtau_target"].float() + math.pi) / bw).floor().clamp(0, k - 1).long()
        ce = F.cross_entropy(out["cls_logits"].float().reshape(-1, k),
                             tgt_bin.reshape(-1), reduction="none").reshape(tgt_bin.shape)
        l_tau = (ce * tm).sum() / tm.sum().clamp(min=1.0)
    elif cfg.hybrid_orbit:
        # 混合监督（12-09）：③面间→轨道 loss（§60 最有效面间监督，镜像盲 α）；
        # ④⑤非面间→有向 L1。有向 cos/sin 特征区分镜像→面间轨道 loss 不互抵塌零。
        tm = batch.get("tau_sup_mask")
        if tm is None:
            tm = m
        isp = batch["is_plane"].float()
        pm = tm * isp
        nm = tm * (1.0 - isp)
        th_r = torch.atan2(batch["tau_cs"][..., 1].float(),
                           batch["tau_cs"][..., 0].float())
        th_fin = th_r + out["dtau_cum"].float()
        th_tgt = th_r + batch["dtau_target"].float()
        a_fin = _orbit_alpha(th_fin)
        a_tgt = _orbit_alpha(th_tgt)
        dp = (a_fin - a_tgt).abs()
        dn = angle_wrap(out["dtau_cum"].float()
                        - batch["dtau_target"].float()).abs()
        if cfg.orbit_asym != 1.0:
            a_in = _orbit_alpha(th_r)
            up = ((a_tgt - a_in).abs() - (a_fin - a_in).abs()).clamp(min=0.0)
            dp = dp + (cfg.orbit_asym - 1.0) * up
            # 用 wrap 后净修正量（防 360°≡0 满圆饱和退化：原始累积可绕满圆
            # 骗过 |dtau_cum| 幅度罚，净量 wrap 后才是真实修正）
            un = (batch["dtau_target"].float().abs()
                  - angle_wrap(out["dtau_cum"].float()).abs()).clamp(min=0.0)
            dn = dn + (cfg.orbit_asym - 1.0) * un
        l_plane = (dp * pm).sum() / pm.sum().clamp(min=1.0)
        l_nonplane = (dn * nm).sum() / nm.sum().clamp(min=1.0)
        l_tau = cfg.plane_loss_w * l_plane + l_nonplane
        extra = {"l_plane": float(l_plane.item()),
                 "l_nonplane": float(l_nonplane.item())}
    elif cfg.plane_tau:
        tm = batch.get("tau_sup_mask")
        if tm is None:
            tm = batch.get("theta_tgt_mask", batch["quad_mask"]).float()
        a_fin = _orbit_alpha(out["theta_final"].float())
        a_tgt = _orbit_alpha(batch["theta_tgt"].float())
        d = (a_fin - a_tgt).abs()
        if cfg.orbit_asym != 1.0:
            # 非对称：幅度欠修（|Δα_pred|<|Δα_true|）额外罚，鼓励大修治 toward 收缩
            a_in = _orbit_alpha(batch["theta_in"].float())
            under = ((a_tgt - a_in).abs() - (a_fin - a_in).abs()).clamp(min=0.0)
            d = d + (cfg.orbit_asym - 1.0) * under
        l_tau = (d * tm).sum() / tm.sum().clamp(min=1.0)
    elif cfg.vm_k > 0 and "vm" in out:
        # §53 零和修复（VM 版，12-09）：mix50 下 VM NLL 也须只监督 RDKit 输入
        # 样本（DFT 输入样本 dtau_target 失配，任何修正都被罚→塌零）。原用 m=
        # quad_mask 全样本是 bug，改 tau_sup_mask（无 mix 时退回 quad_mask）。
        tm = batch.get("tau_sup_mask")
        if tm is None:
            tm = m
        l_tau, _ = vm_mixture_nll(out["vm"], batch["dtau_target"], tm)
    else:
        tm = batch.get("tau_sup_mask")
        if tm is None:
            tm = m
        d = angle_wrap(out["dtau_cum"] - batch["dtau_target"])
        l_tau = (d.abs() * tm).sum() / tm.sum().clamp(min=1.0)
    loss = cfg.lambda_gap * l_gap + cfg.lambda_tau * l_tau
    return loss, {"l_gap": float(l_gap.item()), "l_tau": float(l_tau.item()),
                  **extra}


@torch.no_grad()
def eval_arms(
    model: TauNet,
    loader,
    device,
    rounds: int,
    max_batches: int = 0,
    amp: bool = True,
    shuffle_seed: int = 1234,
) -> dict[str, float]:
    """四臂机制判决矩阵 + Δτ 留出精度，单遍 loader 全算完。"""
    was_training = model.training
    model.eval()
    vm_on = getattr(model, "cfg", None) is not None and model.cfg.vm_k > 0
    plane_on = getattr(model, "cfg", None) is not None and model.cfg.plane_tau
    keys = ["A", "B", "C", "D"]
    if vm_on:
        keys.append("E")          # 高置信选择性修正臂（vm_selective）
    tot = {k: 0.0 for k in keys}
    cnt = {k: 0 for k in keys}
    dt_err, dt_abs, nq = 0.0, 0.0, 0
    orbit_floor = 0.0
    vm_nll, vm_wmax, vm_kdom, vm_conf = 0.0, 0.0, 0.0, 0.0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        g = torch.Generator(device=device).manual_seed(shuffle_seed + bi)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out_a = model(batch, rounds=0)
            out_b = model(batch, rounds=rounds)
            if plane_on:
                out_c = model(batch, rounds=0, geom_pos=batch["pos_dft"],
                              tau0=batch["theta_tgt"])
                th_shuf = _shuffle_rows(batch["theta_in"],
                                        batch["quad_mask"], generator=g)
            else:
                out_c = model(batch, rounds=0, geom_pos=batch["pos_dft"],
                              tau0=batch["tau_cs_dft"])
                th_shuf = shuffle_tau(batch["tau_cs"], batch["quad_mask"],
                                      generator=g)
            out_d = model(batch, rounds=0, tau0=th_shuf)
            outs = [out_a, out_b, out_c, out_d]
            if vm_on:
                outs.append(model(batch, rounds=rounds, vm_selective=True))
        y = batch["gap"].float()
        for k, out in zip(keys, outs):
            tot[k] += (out["gap"].float() - y).abs().sum().item()
            cnt[k] += y.numel()
        if plane_on:
            tm = batch.get("theta_tgt_mask", batch["quad_mask"]).float()
            a_fin = _orbit_alpha(out_b["theta_final"].float())
            a_tgt = _orbit_alpha(batch["theta_tgt"].float())
            a_in = _orbit_alpha(batch["theta_in"].float())
            dt_err += ((a_fin - a_tgt).abs() * tm).sum().item()
            orbit_floor += ((a_in - a_tgt).abs() * tm).sum().item()
            dt_abs += out_b["dtau_cum"].float().abs().mul(
                batch["quad_mask"].float()).sum().item()
            nq += tm.sum().item()
        else:
            d = angle_wrap(out_b["dtau_cum"].float() - batch["dtau_target"])
            m = batch["quad_mask"].float()
            dt_err += (d.abs() * m).sum().item()
            dt_abs += out_b["dtau_cum"].float().abs().mul(m).sum().item()
            nq += m.sum().item()
        if vm_on and "vm" in out_b:
            nll, _ = vm_mixture_nll(out_b["vm"], batch["dtau_target"], m)
            vm_nll += (float(nll.item()) * m.sum().item())
            vm_wmax += (out_b["vm"]["w_max"].float() * m).sum().item()
            vm_kdom += (out_b["vm"]["kappa_dom"].float() * m).sum().item()
            conf = ((out_b["vm"]["w_max"] > 0.8)
                    & (out_b["vm"]["kappa_dom"] > 10.0)).float()
            vm_conf += (conf * m).sum().item()
    if was_training:
        model.train()
    res = {f"arm_{k}_mae": tot[k] / max(cnt[k], 1) for k in keys}
    res["dtau_err_deg"] = np.degrees(dt_err / max(nq, 1))
    res["dtau_abs_deg"] = np.degrees(dt_abs / max(nq, 1))
    if plane_on:
        # 面臂：dtau_err_deg = 修正后轨道残差；orbit_floor_deg = 零动作地板
        # （θ_in 不动时的轨道残差，镜像盲均值 ~14.9° 量级，§48）
        res["orbit_floor_deg"] = np.degrees(orbit_floor / max(nq, 1))
    a, b_, cc = res["arm_A_mae"], res["arm_B_mae"], res["arm_C_mae"]
    res["tax_recovery"] = (b_ - a) / (cc - a) if abs(cc - a) > 1e-6 else 0.0
    if vm_on:
        res["vm_nll"] = vm_nll / max(nq, 1)
        res["vm_nll_floor"] = math.log(2.0 * math.pi)   # 均匀分布 NLL
        res["vm_wmax"] = vm_wmax / max(nq, 1)
        res["vm_kappa_dom"] = vm_kdom / max(nq, 1)
        res["vm_frac_conf"] = vm_conf / max(nq, 1)
    return res
