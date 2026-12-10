"""DeMol: dual-graph (atom + bond / line-graph) transformer.

Faithful reimplementation of Liu et al., ICLR 2026, "Enhancing Molecular
Property Predictions by Learning from Bond Modelling and Interactions"
(Section 3.2, eqs. 5-10, Appendix B Algorithm 1).  No official code exists, so
every place where the paper is ambiguous carries an explicit ``NOTE`` here and
a matching entry in README.md.

Layout of one Double-Helix block (paper Figure 3)::

    h_a --[atom self-attn + FFN, bias Phi^(l)]----> h_a'
    h_b --[bond self-attn + FFN, bias Phi_b^(l)]--> h_b'
    h_a' --[atom<-bond cross-attn + FFN]---------> h_a''   (eq. 9)
    h_b' --[bond<-atom cross-attn + FFN]---------> h_b''   (eq. 10)

Both cross-attentions read the post-self-attention representations, so one
block is a symmetric rung of the helix rather than a sequential chain.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .encoding import (
    AtomStructureEncoding,
    BondStructureEncoding,
    CrossStructureEncoding,
    GaussianBasis,
    gather_atoms,
    masked_pool,
    pairwise_distance,
    shared_atom_index,
    torsion_cosine,
    torsion_cossin_dual,
)
from .features import (
    ATOM_FIELD_SIZES,
    BOND_FIELD_SIZES,
    N_ATOM_CLASSES,
    N_BOND_CLASSES,
)
from .icfeat import BOND_IC_WIDTH, bond_ic_features
from .geomhead import (
    N_PLANE_TYPES,
    BasinRefineHead,
    default_centers,
    valid_class_mask,
)
from .corrector import batch_torsion_cossin

__all__ = [
    "DeMolConfig",
    "DeMol",
    "MaskedMultiHeadAttention",
    "count_parameters",
]


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass
class DeMolConfig:
    """Hyper-parameters; defaults are the paper's atom/bond channel settings.

    The full paper setting (12 layers, d_a = d_b = 768, 128 Gaussian kernels,
    8 heads) is what these defaults describe.  Note that with four attention
    sub-layers per block and ``ffn_mult=4`` this yields ~350M parameters,
    about twice the 186M quoted in Table 1.  The quoted number matches the
    Graphormer-style FFN whose hidden dim equals the model dim -- the paper's
    own Table 1 lists Graphormer at 47.1M, which is exactly L=12, d=768,
    ffn_mult=1; with ``ffn_mult=1`` this implementation measures 180.7M.
    Pass ``--set-model ffn_mult=1`` for the paper-scale model.  See README.md.
    """

    n_layers: int = 12
    d_atom: int = 768
    d_bond: int = 768
    n_heads: int = 8
    n_kernels: int = 128
    kernel_width: float = 10.0        # w in mu_k = w(k-1)/K, sigma_k = w/K
    ffn_mult: int = 4

    dropout_input: float = 0.0
    dropout_attn: float = 0.1
    dropout_hidden: float = 0.0
    pre_ln: bool = True

    spd_buckets: int = 17             # 0..15 reachable + 16 = unreachable
    n_atom_types: int = N_ATOM_CLASSES
    n_bond_types: int = N_BOND_CLASSES
    atom_field_sizes: tuple[int, ...] = ATOM_FIELD_SIZES
    bond_field_sizes: tuple[int, ...] = BOND_FIELD_SIZES
    n_targets: int = 12

    # --- structure-encoding / memory trade-offs ---------------------------
    per_head_bias: bool = True        # False -> one bias shared by all heads
    share_structure_encoding: bool = False   # True -> one Phi for all layers
    share_cross_encoding: bool = True        # atom-bond bias shared by layers
    use_endpoint_bias: bool = True    # add Phi^(l)[i, j] to atom<-bond attn
    gradient_checkpointing: bool = False

    # --- heads ------------------------------------------------------------
    pool_modes: tuple[str, ...] = ("mean", "sum")
    cross_ffn: bool = True
    bond_head_rank: int = 0           # 0 -> d_atom // 4
    coord_target: str = "delta"       # "delta" (recover p) | "noise" (predict eps)
    bond_threshold_alpha: float = 1.15

    # --- Uni-Mol+ 式一体化 Δτ 修正头（UniMol化改造设计.md，12-03）----------
    # 默认全关 = 旧行为（state_dict 不变，旧 ckpt 无损加载）。开启后
    # forward 读取 batch 的可选键："refine_quads"(B,Q,4)/"refine_quad_mask"(B,Q)
    # -> 输出 out["dtau"]；"delta_cond"(B,N,2) -> 拼进 atom 嵌入（Δ 条件化）。
    refine_head: bool = False         # 末层 atom 表示上的 Δτ 头（zero-init）
    refine_hidden: int = 512
    refine_max_dtau_deg: float = 30.0   # 每轮每根可旋转键限幅
    refine_delta_cond: bool = False     # Δ 条件化开关（已施加 Δτ 作下轮特征）
    # --- v4.2 盆地吸引子双头（§6.4，全量几何修正架构.md）-------------------
    # "cont" = 旧连续 tanh 头（旧 ckpt 行为）；"basin" = 方向盆地分类 × 幅度
    # 偏移双头 + ST-Gumbel 硬前向。basin 模式 forward 额外读取
    # "refine_plane_type"(B,Q) long（0=pad，词表见 geomhead）与可选
    # "refine_ring_size"(B,Q) long（④ 褶皱中心查表用）。
    refine_head_type: str = "cont"
    refine_n_classes: int = 3         # C_max（②③ 三分类；①④ 用前 2 槽）
    refine_mag_limit_deg: float = 60.0  # 单轮 Δ 限幅 ±60°（§6.5；δ 回归域 ±30° 不变）
    # --- 防撞防线①（§6.5）：原子对距离进高斯基前 clamp 的下限（Å）。
    # 0 = 关（旧行为）。0.8 = 文档口径：防训练早期多键组合修正产生的
    # 非键重叠把距离特征打进分布外区（高斯基在 r→0 无奇点，防的是
    # 分布外特征与畸形梯度，不是除零）。
    min_pair_dist: float = 0.0
    # --- Φ_tors 双通道（§6.2 门槛项）：非邻居键对升级为沿最短路径的
    # 真正有向二面角 (cos,sin) 双通道（治原版手性盲）。
    tors_dual_channel: bool = False
    # --- 内坐标化（§6.2 改造点 1）：键节点特征追加显式内坐标状态
    # [r-RBF | cosθ̄,sinθ̄,nθ | cosτ̄,sinτ̄,nτ]（icfeat.bond_ic_features），
    # 每轮手术后由 refine_forward 用当前坐标解析重算。默认关 = 旧行为。
    bond_ic_feats: bool = False
    bond_ic_n_rbf: int = 16

    def __post_init__(self) -> None:
        if self.d_atom % self.n_heads or self.d_bond % self.n_heads:
            raise ValueError("d_atom and d_bond must be divisible by n_heads")
        if self.coord_target not in ("delta", "noise"):
            raise ValueError("coord_target must be 'delta' or 'noise'")
        if self.refine_head_type not in ("cont", "basin"):
            raise ValueError("refine_head_type must be 'cont' or 'basin'")
        for mode in self.pool_modes:
            if mode not in ("mean", "sum"):
                raise ValueError("pool_modes entries must be 'mean' or 'sum'")

    @property
    def n_bias_heads(self) -> int:
        return self.n_heads if self.per_head_bias else 1

    @property
    def d_readout(self) -> int:
        return (self.d_atom + self.d_bond) * len(self.pool_modes)

    @property
    def refine_max_dtau(self) -> float:
        return math.radians(self.refine_max_dtau_deg)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["atom_field_sizes"] = list(self.atom_field_sizes)
        out["bond_field_sizes"] = list(self.bond_field_sizes)
        out["pool_modes"] = list(self.pool_modes)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeMolConfig":
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in data.items() if k in known}
        for key in ("atom_field_sizes", "bond_field_sizes", "pool_modes"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------
class MaskedMultiHeadAttention(nn.Module):
    """Dense multi-head attention with an additive bias and a key mask.

    ``bias`` is (B, H_bias, X, Y) where ``H_bias`` is either ``n_heads`` or 1.
    Query rows whose keys are all masked produce zeros instead of NaNs, which
    keeps padded slots from poisoning the masked pooling and the losses.
    """

    def __init__(
        self,
        d_query: int,
        d_key: int,
        n_heads: int,
        d_head: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head if d_head is not None else d_query // n_heads
        inner = n_heads * self.d_head
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.q_proj = nn.Linear(d_query, inner, bias=False)
        self.k_proj = nn.Linear(d_key, inner, bias=False)
        self.v_proj = nn.Linear(d_key, inner, bias=False)
        self.o_proj = nn.Linear(inner, d_query)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        bias: torch.Tensor | None,
        key_mask: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, x, _ = query.shape
        y = key_value.shape[1]
        h, dk = self.n_heads, self.d_head
        qh = self.q_proj(query).view(b, x, h, dk).transpose(1, 2)
        kh = self.k_proj(key_value).view(b, y, h, dk).transpose(1, 2)
        vh = self.v_proj(key_value).view(b, y, h, dk).transpose(1, 2)

        logits = torch.matmul(qh, kh.transpose(-1, -2)) * self.scale
        if bias is not None:
            if bias.shape[1] != h:
                bias = bias.expand(b, h, x, y)
            logits = logits + bias

        km = key_mask[:, None, None, :]                      # (B, 1, 1, Y)
        if pair_mask is not None:
            # 结构感知掩码（论文 3.2 节）：(B, X, Y) 成对稀疏规则与 padding
            # 掩码取交——原子通道 5 Å 截断+成键，键通道邻接+共轭两跳，
            # 交叉通道只保留原子-键关联。
            km = km & pair_mask[:, None, :, :]               # (B, 1, X, Y)
        logits = logits.masked_fill(~km, torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1)
        # a row with no valid key would otherwise become uniform noise
        attn = torch.where(km.any(dim=-1, keepdim=True), attn, torch.zeros_like(attn))
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh).transpose(1, 2).reshape(b, x, h * dk)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * mult)
        self.fc2 = nn.Linear(d_model * mult, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SubLayer(nn.Module):
    """One attention (+ optional FFN) update with residual connections.

    ``ctx is None`` means self-attention.  With ``pre_ln`` the context stream
    of a cross-attention gets its own LayerNorm (``d_ctx``), because ``ln_attn``
    belongs to the query stream.
    """

    def __init__(
        self,
        attn: MaskedMultiHeadAttention,
        d_model: int,
        ffn: FeedForward | None,
        dropout_hidden: float,
        pre_ln: bool,
        d_ctx: int | None = None,
    ):
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.pre_ln = pre_ln
        self.ln_attn = nn.LayerNorm(d_model)
        self.drop_attn = nn.Dropout(dropout_hidden)
        self.ctx_norm = (
            nn.LayerNorm(d_ctx) if (pre_ln and d_ctx is not None) else None
        )
        if ffn is not None:
            self.ln_ffn = nn.LayerNorm(d_model)
            self.drop_ffn = nn.Dropout(dropout_hidden)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor | None,
        bias: torch.Tensor | None,
        key_mask: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.pre_ln:
            hq = self.ln_attn(x)
            hc = hq if ctx is None else (self.ctx_norm(ctx) if self.ctx_norm else ctx)
            x = x + self.drop_attn(self.attn(hq, hc, bias, key_mask, pair_mask))
            if self.ffn is not None:
                x = x + self.drop_ffn(self.ffn(self.ln_ffn(x)))
        else:
            x = self.ln_attn(x + self.drop_attn(
                self.attn(x, x if ctx is None else ctx, bias, key_mask, pair_mask)
            ))
            if self.ffn is not None:
                x = self.ln_ffn(x + self.drop_ffn(self.ffn(x)))
        return x


class DoubleHelixBlock(nn.Module):
    """Atom self-attn, bond self-attn, then both cross-attentions (eqs. 6-10).

    四条注意力路径各自带结构感知掩码（论文 3.2 节的 sparse attention mask）：
    原子自注意力用 ``aa_mask``（5 Å 截断+成键），键自注意力用 ``bb_mask``
    （线图邻接+共轭两跳），两条交叉注意力共用 ``ab_mask``（原子-键关联，
    键->原子方向取转置）。
    """

    def __init__(self, cfg: DeMolConfig):
        super().__init__()
        h = cfg.n_heads
        d_head_a = cfg.d_atom // h
        d_head_b = cfg.d_bond // h
        ffn_a = FeedForward(cfg.d_atom, cfg.ffn_mult, cfg.dropout_hidden)
        ffn_b = FeedForward(cfg.d_bond, cfg.ffn_mult, cfg.dropout_hidden)
        ffn_ax = FeedForward(cfg.d_atom, cfg.ffn_mult, cfg.dropout_hidden) if cfg.cross_ffn else None
        ffn_bx = FeedForward(cfg.d_bond, cfg.ffn_mult, cfg.dropout_hidden) if cfg.cross_ffn else None

        self.atom_self = SubLayer(
            MaskedMultiHeadAttention(cfg.d_atom, cfg.d_atom, h, d_head_a, cfg.dropout_attn),
            cfg.d_atom, ffn_a, cfg.dropout_hidden, cfg.pre_ln,
        )
        self.bond_self = SubLayer(
            MaskedMultiHeadAttention(cfg.d_bond, cfg.d_bond, h, d_head_b, cfg.dropout_attn),
            cfg.d_bond, ffn_b, cfg.dropout_hidden, cfg.pre_ln,
        )
        self.atom_cross = SubLayer(
            MaskedMultiHeadAttention(cfg.d_atom, cfg.d_bond, h, d_head_a, cfg.dropout_attn),
            cfg.d_atom, ffn_ax, cfg.dropout_hidden, cfg.pre_ln, d_ctx=cfg.d_bond,
        )
        self.bond_cross = SubLayer(
            MaskedMultiHeadAttention(cfg.d_bond, cfg.d_atom, h, d_head_b, cfg.dropout_attn),
            cfg.d_bond, ffn_bx, cfg.dropout_hidden, cfg.pre_ln, d_ctx=cfg.d_atom,
        )

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        phi_a: torch.Tensor,
        phi_b: torch.Tensor,
        bias_ab: torch.Tensor,
        bias_ba: torch.Tensor,
        atom_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        aa_mask: torch.Tensor,
        bb_mask: torch.Tensor,
        ab_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 结构感知掩码（论文 3.2 节）：aa = 5 Å 截断+成键+自身；
        # bb = 线图邻接+共轭两跳+自身；ab = 原子-键关联（交叉两个方向共用）
        h_a1 = self.atom_self(h_a, None, phi_a, atom_mask, aa_mask)
        h_b1 = self.bond_self(h_b, None, phi_b, bond_mask, bb_mask)
        h_a2 = self.atom_cross(h_a1, h_b1, bias_ab, bond_mask, ab_mask)
        h_b2 = self.bond_cross(h_b1, h_a1, bias_ba, atom_mask, ab_mask.transpose(1, 2))
        return h_a2, h_b2


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class DeMol(nn.Module):
    """Dual-graph transformer with the four pre-training heads of the paper."""

    def __init__(self, config: DeMolConfig | None = None, **overrides: Any):
        super().__init__()
        cfg = config if config is not None else DeMolConfig()
        if overrides:
            cfg = DeMolConfig.from_dict({**cfg.to_dict(), **overrides})
        self.cfg = cfg
        nb = cfg.n_bias_heads
        k = cfg.n_kernels

        # --- token embeddings (sum over categorical fields) ---------------
        self.atom_emb = nn.ModuleList([nn.Embedding(s, cfg.d_atom) for s in cfg.atom_field_sizes])
        self.bond_emb = nn.ModuleList([nn.Embedding(s, cfg.d_bond) for s in cfg.bond_field_sizes])
        for table in list(self.atom_emb) + list(self.bond_emb):
            nn.init.normal_(table.weight, std=0.02)
        # learnable [MASK] token used by the masked-atom-prediction task
        self.mask_token = nn.Parameter(torch.zeros(cfg.d_atom))
        nn.init.normal_(self.mask_token, std=0.02)
        self.input_drop = nn.Dropout(cfg.dropout_input)

        # --- shared Gaussian bases (eq. 5) --------------------------------
        self.basis_aa = GaussianBasis(k, cfg.kernel_width, cfg.n_atom_types)
        self.basis_bb = GaussianBasis(k, cfg.kernel_width, cfg.n_bond_types)
        # the torsion input is (cos + 1) / 2 in [0, 1], hence width 1.0
        self.basis_tors = GaussianBasis(k, 1.0, cfg.n_bond_types)
        self.basis_ab = GaussianBasis(k, cfg.kernel_width, cfg.n_atom_types, cfg.n_bond_types)

        # --- structure encodings (per layer, as Phi^(l) in eqs. 6-10) -----
        n_enc = 1 if cfg.share_structure_encoding else cfg.n_layers
        self.atom_enc = nn.ModuleList(
            [AtomStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_enc)]
        )
        self.bond_enc = nn.ModuleList(
            [BondStructureEncoding(k, nb, cfg.spd_buckets,
                                   tors_sin=cfg.tors_dual_channel)
             for _ in range(n_enc)]
        )
        n_cross = 1 if cfg.share_cross_encoding else cfg.n_layers
        self.cross_ab_enc = nn.ModuleList(
            [CrossStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_cross)]
        )
        self.cross_ba_enc = nn.ModuleList(
            [CrossStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_cross)]
        )

        self.blocks = nn.ModuleList([DoubleHelixBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm_a = nn.LayerNorm(cfg.d_atom)
        self.final_norm_b = nn.LayerNorm(cfg.d_bond)
        # Φ_tors 双通道的 sin φ 高斯基（width 1.0 同 cos 通道；仅开启时创建）
        if cfg.tors_dual_channel:
            self.basis_tors_sin = GaussianBasis(k, 1.0, cfg.n_bond_types)
        # 内坐标键特征投影（§6.2 改造点 1；仅开启时创建，旧 ckpt 无损加载）
        if cfg.bond_ic_feats:
            self.bond_ic_proj = nn.Linear(
                BOND_IC_WIDTH(cfg.bond_ic_n_rbf), cfg.d_bond)

        # --- heads --------------------------------------------------------
        d_read = cfg.d_readout
        self.prop_head = nn.Sequential(
            nn.Linear(d_read, d_read),
            nn.GELU(),
            nn.Dropout(cfg.dropout_hidden),
            nn.Linear(d_read, cfg.n_targets),
        )
        self.mask_head = nn.Linear(cfg.d_atom, cfg.n_atom_types)
        self.coord_head = nn.Linear(cfg.d_atom, 3)
        self.bond_head_rank = cfg.bond_head_rank or max(1, cfg.d_atom // 4)
        self.bond_left = nn.Linear(cfg.d_atom, self.bond_head_rank)
        self.bond_right = nn.Linear(cfg.d_atom, self.bond_head_rank)
        self.bond_bias = nn.Parameter(torch.zeros(1))

        # --- Uni-Mol+ 式一体化 Δτ 修正头（refine_head=True 才建）------------
        # zero-init 末层：起步 dtau≡0 = 恒等修正，不破坏 warm start 骨干；
        # 参数量 ~4*d_atom*hidden+... ≈ 2.1M（d768/h512），旧 ckpt 经
        # load_pretrained(strict=False) 缺键加载。
        if cfg.refine_head:
            if cfg.refine_head_type == "basin":
                self.refine_basin = BasinRefineHead(
                    cfg.d_atom, cfg.refine_hidden, cfg.refine_n_classes,
                    N_PLANE_TYPES, cfg.refine_mag_limit_deg)
            else:
                self.refine_dtau = nn.Sequential(
                    nn.Linear(4 * cfg.d_atom, cfg.refine_hidden), nn.SiLU(),
                    nn.Linear(cfg.refine_hidden, cfg.refine_hidden), nn.SiLU(),
                    nn.Linear(cfg.refine_hidden, 1),
                )
                nn.init.zeros_(self.refine_dtau[-1].weight)
                nn.init.zeros_(self.refine_dtau[-1].bias)
        if cfg.refine_delta_cond:
            self.delta_cond_proj = nn.Linear(2, cfg.d_atom)
            nn.init.zeros_(self.delta_cond_proj.weight)
            nn.init.zeros_(self.delta_cond_proj.bias)

    # -- helpers ----------------------------------------------------------
    def _embed(self, fields: torch.Tensor, tables: nn.ModuleList) -> torch.Tensor:
        out = tables[0](fields[..., 0])
        for f in range(1, len(tables)):
            out = out + tables[f](fields[..., f])
        return out

    def _atom_bond_graph_distance(self, spd: torch.Tensor, bond_idx: torch.Tensor) -> torch.Tensor:
        """``min(SPD[i, u], SPD[i, v])`` for bond ``(u, v)`` -> (B, N, M)."""
        b, n, _ = spd.shape
        m = bond_idx.shape[1]
        iu = bond_idx[..., 0][:, None, :].expand(b, n, m)
        iv = bond_idx[..., 1][:, None, :].expand(b, n, m)
        return torch.minimum(torch.gather(spd, 2, iu), torch.gather(spd, 2, iv))

    def _other_endpoint(self, bond_idx: torch.Tensor, n_atoms: int) -> torch.Tensor:
        """For atom ``i`` and incident bond ``(u, v)``, the endpoint != ``i``.

        Returns (B, N, M).  Entries where the bond is not incident to ``i`` are
        arbitrary; they never reach the attention because the cross-attention
        pair mask (``ab_mask``，原子-键关联）把这些位置屏蔽掉了。
        """
        b, m, _ = bond_idx.shape
        ar = torch.arange(n_atoms, device=bond_idx.device)[None, :, None].expand(b, n_atoms, m)
        iu = bond_idx[..., 0][:, None, :].expand(b, n_atoms, m)
        iv = bond_idx[..., 1][:, None, :].expand(b, n_atoms, m)
        return torch.where(iu == ar, iv, iu)

    # -- forward ----------------------------------------------------------
    def forward(
        self,
        batch: dict[str, torch.Tensor],
        mask_ratio: float = 0.0,
        coord_noise: float = 0.0,
        detach_backbone: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the dual-graph transformer.

        ``mask_ratio`` enables the masked-atom task (Lmask); ``coord_noise`` is
        the Gaussian std in Angstrom added to the input coordinates for the
        coordinate-recovery task (Lcoord).  Pass 0.0 for both at inference.

        ``detach_backbone``（r=0 校准头用，§6.5）：末层表示在 readout 前
        detach——性质头在"未修正构象"上拿到梯度，骨干不背 r=0 分布的
        锅（声明写进配置，机制门同 ckpt r0-vs-r3 对比才有效）。
        """
        cfg = self.cfg
        atom_fields = batch["atom_fields"].long()
        atom_class = batch["atom_class"].long()
        atom_mask = batch["atom_mask"].bool()
        pos = batch["pos"].float()
        spd = batch["spd"].long()
        aa_mask = batch["aa_mask"].bool()
        bond_fields = batch["bond_fields"].long()
        bond_class = batch["bond_class"].long()
        bond_mask = batch["bond_mask"].bool()
        bond_idx = batch["bond_idx"].long()
        spd_line = batch["spd_line"].long()
        bb_mask = batch["bb_mask"].bool()
        ab_mask = batch["ab_mask"].bool()

        b, n = atom_mask.shape
        m = bond_mask.shape[1]
        if m == 0:
            raise ValueError(
                "DeMol needs at least one bond in the batch (the bond channel "
                "is empty); every QM9 molecule has bonds."
            )
        device = pos.device

        # --- Lcoord: perturb the input geometry, keep the clean target -----
        if coord_noise > 0.0:
            # mask the noise itself so that coord_input == pos + noise holds
            # everywhere and padding atoms stay exactly at their (zero) position;
            # losses.py masks coord_loss anyway, so this is purely for consistency.
            noise = torch.randn_like(pos) * coord_noise * atom_mask.unsqueeze(-1)
            pos_in = pos + noise
        else:
            noise = torch.zeros_like(pos)
            pos_in = pos

        # --- token embeddings ---------------------------------------------
        h_a = self._embed(atom_fields, self.atom_emb)
        h_b = self._embed(bond_fields, self.bond_emb)
        # --- 内坐标键特征注入（§6.2 改造点 1；给了面计划 quads 才启用）---
        # 从当前输入坐标解析重算（闭环中 refine_forward 每轮传新坐标），
        # 不是从坐标让模型自己重建内坐标。
        if cfg.bond_ic_feats and batch.get("refine_quads") is not None:
            icb = bond_ic_features(
                pos_in, bond_idx, bond_mask,
                quads=batch["refine_quads"].long(),
                quad_mask=batch["refine_quad_mask"].bool(),
                n_rbf=cfg.bond_ic_n_rbf,
            )
            h_b = h_b + self.bond_ic_proj(icb.to(h_b.dtype))

        # --- Lmask: hide the atom-type field of a random subset ------------
        masked_atoms = torch.zeros((b, n), dtype=torch.bool, device=device)
        if mask_ratio > 0.0:
            masked_atoms = (torch.rand(b, n, device=device) < mask_ratio) & atom_mask
            m3 = masked_atoms.unsqueeze(-1).to(h_a.dtype)
            type_emb = self.atom_emb[0](atom_fields[..., 0])
            h_a = h_a - type_emb * m3 + self.mask_token * m3

        h_a = self.input_drop(h_a)
        h_b = self.input_drop(h_b)

        # --- Δ 条件化（可选臂）：把已施加 Δτ 的 (sin,cos) 记录拼进 atom 嵌入 --
        # 让模型显式知道"这个构象被修过、修了多少"，消解"天然构象 vs 半修正体
        # 同坐标不同来历"的歧义。zero-init 投影起步不可见；记录已 detach。
        if cfg.refine_delta_cond:
            dc = batch.get("delta_cond")
            if dc is not None:
                h_a = h_a + self.delta_cond_proj(dc.to(h_a.dtype))

        # --- geometry -> Gaussian bases (computed once, shared by layers) --
        # 防撞防线①（§6.5）：min_pair_dist>0 时原子对距离进基前 clamp——
        # 训练早期多键组合修正可能把非键对压到 <0.8 Å（分布外特征）。
        dist_aa = pairwise_distance(pos_in)
        mid = 0.5 * (
            gather_atoms(pos_in, bond_idx[..., 0]) + gather_atoms(pos_in, bond_idx[..., 1])
        )
        dist_bb = pairwise_distance(mid)
        shared = shared_atom_index(bond_idx)
        if cfg.tors_dual_channel:
            tors_cos, tors_sin = torsion_cossin_dual(
                pos_in, bond_idx, shared, spd_line.long())
        else:
            tors_cos, tors_sin = torsion_cosine(pos_in, bond_idx, shared), None
        dist_ab = (mid[:, None, :, :] - pos_in[:, :, None, :]).norm(dim=-1)   # (B, N, M)
        spd_ab = self._atom_bond_graph_distance(spd, bond_idx)
        if cfg.min_pair_dist > 0.0:
            dist_aa = dist_aa.clamp_min(cfg.min_pair_dist)
            dist_bb = dist_bb.clamp_min(cfg.min_pair_dist)
            dist_ab = dist_ab.clamp_min(cfg.min_pair_dist)

        phi_aa = self.basis_aa(dist_aa, atom_class, atom_class)               # (B,N,N,K)
        phi_bb = self.basis_bb(dist_bb, bond_class, bond_class)               # (B,M,M,K)
        phi_tors = self.basis_tors((tors_cos + 1.0) * 0.5, bond_class, bond_class)
        phi_tors_sin = (
            self.basis_tors_sin((tors_sin + 1.0) * 0.5, bond_class, bond_class)
            if cfg.tors_dual_channel else None
        )
        phi_ab = self.basis_ab(dist_ab, atom_class, bond_class)               # (B,N,M,K)

        # --- atom-bond cross bias ----------------------------------------
        bias_ab = self.cross_ab_enc[0](phi_ab, spd_ab.clamp(0, cfg.spd_buckets - 1))
        bias_ba = self.cross_ba_enc[0](
            phi_ab.transpose(1, 2), spd_ab.transpose(1, 2).clamp(0, cfg.spd_buckets - 1)
        )
        other = self._other_endpoint(bond_idx, n) if cfg.use_endpoint_bias else None

        for layer, block in enumerate(self.blocks):
            enc = 0 if cfg.share_structure_encoding else layer
            phi_a = self.atom_enc[enc](phi_aa, spd.clamp(0, cfg.spd_buckets - 1))
            phi_b = self.bond_enc[enc](
                phi_bb, spd_line.clamp(0, cfg.spd_buckets - 1), phi_tors,
                phi_tors_sin,
            )
            b_ab, b_ba = bias_ab, bias_ba
            if not cfg.share_cross_encoding:
                enc_x = layer
                b_ab = self.cross_ab_enc[enc_x](phi_ab, spd_ab.clamp(0, cfg.spd_buckets - 1))
                b_ba = self.cross_ba_enc[enc_x](
                    phi_ab.transpose(1, 2),
                    spd_ab.transpose(1, 2).clamp(0, cfg.spd_buckets - 1),
                )
            if other is not None:
                # NOTE: eq. (9) adds Phi^(l) to an atom x bond attention whose
                # indices are (i, ij); we use Phi^(l)[i, j] with j the bond's
                # other endpoint.
                idx = other[:, None, :, :].expand(b, phi_a.shape[1], n, m)
                b_ab = b_ab + torch.gather(phi_a, 3, idx)

            if cfg.gradient_checkpointing and self.training:
                h_a, h_b = torch_checkpoint(
                    block,
                    h_a, h_b, phi_a, phi_b, b_ab, b_ba, atom_mask, bond_mask,
                    aa_mask, bb_mask, ab_mask,
                    use_reentrant=False,
                )
            else:
                h_a, h_b = block(
                    h_a, h_b, phi_a, phi_b, b_ab, b_ba, atom_mask, bond_mask,
                    aa_mask, bb_mask, ab_mask,
                )

        h_a = self.final_norm_a(h_a)
        h_b = self.final_norm_b(h_b)
        if detach_backbone:
            h_a = h_a.detach()
            h_b = h_b.detach()

        # --- readout ------------------------------------------------------
        graph_repr = torch.cat(
            [
                masked_pool(h_a, atom_mask, cfg.pool_modes),
                masked_pool(h_b, bond_mask, cfg.pool_modes),
            ],
            dim=-1,
        )
        prop = self.prop_head(graph_repr)

        # --- auxiliary heads ----------------------------------------------
        atom_logits = self.mask_head(h_a)                                   # (B,N,C)
        coord_delta = self.coord_head(h_a)                                  # (B,N,3)
        coord_pred = pos_in + coord_delta if cfg.coord_target == "delta" else coord_delta

        left = self.bond_left(h_a)
        right = self.bond_right(h_a)
        bond_logits = torch.einsum("bir,bjr->bij", left, right)
        bond_logits = (bond_logits + bond_logits.transpose(1, 2)) / math.sqrt(self.bond_head_rank)
        bond_logits = bond_logits + self.bond_bias

        # --- Uni-Mol+ 式 Δτ 修正头（refine_head=True 且给了 quads 才启用）----
        # "cont"：连续 tanh 头（旧行为）；读末层 atom 表示：每根可旋转键
        # 四元组 (a,f,r,d) 拼 [h_a,h_f,h_r,h_d]，MLP -> tanh 限幅
        # ±max_dtau/轮。zero-init 起步 = 恒等修正。
        # "basin"（§6.4 盆地吸引子双头）：方向盆地分类 × 幅度偏移 +
        # ST-Gumbel 硬前向；合成 τ_target = μ_{c*} + δ_{c*}，
        # Δ = clip(wrap(τ_target − τ_r), ±mag_limit)。输入追加面类型
        # one-hot 与当前 (cosτ,sinτ)。batch["gumbel_tau"]（float）>0 时
        # 训练态 ST-Gumbel；缺省/0 = 推理协议硬 argmax。
        # 头在模型内部（而非独立模块）——DDP 天然覆盖，无跨模块梯度瓶颈（§39）。
        out_extra: dict[str, torch.Tensor] = {}
        dtau = None
        quads = batch.get("refine_quads")
        if cfg.refine_head and quads is not None:
            quads = quads.long()
            quad_mask = batch["refine_quad_mask"].bool()
            ar = torch.arange(b, device=device).unsqueeze(1)
            hq = torch.cat([h_a[ar, quads[..., i]] for i in range(4)], dim=-1)
            if cfg.refine_head_type == "basin":
                plane_type = batch.get("refine_plane_type")
                if plane_type is None:
                    plane_type = torch.full_like(quad_mask, 0, dtype=torch.long)
                plane_type = plane_type.long()
                ring_size = batch.get("refine_ring_size")
                # 当前面角（特征侧 detach：同 corrector 头口径，防近共线
                # 四元组归一化的反向不稳定；头部梯度经 h_a 回流不受影响）
                with torch.no_grad():
                    cos_t, sin_t = batch_torsion_cossin(pos_in, quads)
                type_oh = F.one_hot(
                    plane_type.clamp(0, N_PLANE_TYPES),
                    N_PLANE_TYPES + 1,
                )[..., 1:].to(hq.dtype)
                centers = default_centers(
                    plane_type, ring_size, cfg.refine_n_classes,
                    device=device, dtype=torch.float32)
                valid = valid_class_mask(plane_type, cfg.refine_n_classes)
                feat = torch.cat([
                    hq, cos_t.unsqueeze(-1).to(hq.dtype),
                    sin_t.unsqueeze(-1).to(hq.dtype), type_oh,
                ], dim=-1)
                gumbel_tau = batch.get("gumbel_tau")
                if gumbel_tau is None:
                    gumbel_tau = 0.0
                dtau, basin_info = self.refine_basin(
                    feat, cos_t, sin_t, centers, valid,
                    gumbel_tau=gumbel_tau, unit_mask=quad_mask,
                )
                for key, val in basin_info.items():
                    out_extra[key] = val
            else:
                dtau = torch.tanh(self.refine_dtau(hq).squeeze(-1)) * cfg.refine_max_dtau
            dtau = dtau * quad_mask.to(dtau.dtype)   # padding 位严格 0

        return {
            "prop": prop,
            "graph_repr": graph_repr,
            "atom_repr": h_a,
            "bond_repr": h_b,
            "dtau": dtau,
            **out_extra,
            "atom_logits": atom_logits,
            "masked_atoms": masked_atoms,
            "coord_pred": coord_pred,
            "coord_target": pos,
            "coord_noise": noise,
            "coord_input": pos_in,
            "bond_logits": bond_logits,
            "atom_mask": atom_mask,
            "bond_mask": bond_mask,
            "aa_mask": aa_mask,
            "ab_mask": ab_mask,
            "bb_mask": bb_mask,
            "bond_idx": bond_idx,
        }

    # -- convenience ------------------------------------------------------
    def load_pretrained(self, path: str, strict: bool = False) -> tuple[Any, Any]:
        """Load encoder weights from a pre-training checkpoint."""
        state = torch.load(path, map_location="cpu")
        weights = state.get("model", state) if isinstance(state, dict) else state
        return self.load_state_dict(weights, strict=strict)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
