# 坐标修理小模型 G：轻量 EGNN，输入 DeMol 的 dense batch，输出坐标增量。
# 只修局部几何（键图消息传递），不动全局构象；输出做 per-molecule 去均值，
# 保证不引入整体平移。梯度可穿过 DeMol 前向回传到 G（模型内部从 pos 现算
# 距离/二面角，spd 是拓扑量与坐标无关）。
from __future__ import annotations

import torch
import torch.nn as nn


class EGNNLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + 1, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, 1),
        )
        # 初始增量近乎 0，让训练从恒等映射出发
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, h, pos_flat, src, dst, inv_deg):
        rel = pos_flat[src] - pos_flat[dst]                    # (E, 3)
        d2 = rel.square().sum(dim=-1, keepdim=True)            # (E, 1)
        m = self.edge_mlp(torch.cat([h[src], h[dst], d2], dim=-1))
        w = self.coord_mlp(m)                                  # (E, 1)
        delta = torch.zeros_like(pos_flat).index_add_(0, dst, rel * w)
        delta = delta * inv_deg
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        agg = agg * inv_deg
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, delta


class RefineGNN(nn.Module):
    """delta = G(pos, atom_class, bond graph)；返回修理后的坐标。"""

    def __init__(self, n_elements: int = 64, dim: int = 64, n_layers: int = 2):
        super().__init__()
        self.z_emb = nn.Embedding(n_elements, dim)
        self.layers = nn.ModuleList([EGNNLayer(dim) for _ in range(n_layers)])

    def forward(self, pos: torch.Tensor, atom_class: torch.Tensor,
                atom_mask: torch.Tensor, bond_idx: torch.Tensor,
                bond_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = pos.shape
        device = pos.device

        off = (torch.arange(b, device=device) * n).view(b, 1, 1)
        edges = (bond_idx.long() + off)[bond_mask]             # (E, 2)
        src = torch.cat([edges[:, 0], edges[:, 1]])
        dst = torch.cat([edges[:, 1], edges[:, 0]])

        pos_flat = pos.reshape(b * n, 3)
        h = self.z_emb(atom_class.reshape(b * n).long().clamp(min=0))

        deg = torch.zeros(b * n, 1, device=device).index_add_(0, dst, torch.ones(dst.shape[0], 1, device=device))
        inv_deg = 1.0 / deg.clamp(min=1.0)

        delta_total = torch.zeros_like(pos_flat)
        for layer in self.layers:
            h, delta = layer(h, pos_flat + delta_total, src, dst, inv_deg)
            delta_total = delta_total + delta

        delta = delta_total.view(b, n, 3) * atom_mask.unsqueeze(-1)
        # 去掉每个分子的净平移，防止整体漂移
        cnt = atom_mask.sum(dim=1, keepdim=True).clamp(min=1)
        delta = delta - delta.sum(dim=1, keepdim=True) / cnt.unsqueeze(-1) * atom_mask.unsqueeze(-1)
        return pos + delta, delta
