"""纯 PyTorch radius_graph 回退（fork 增量）。

torch_cluster 的预编译 wheel 要求较新 glibc（服务器 GLIBC_2.32 不满足
时的降级路径）。仅覆盖 Distance 层用到的子集签名：
``radius_graph(pos, r=..., batch=..., loop=..., max_num_neighbors=...)``。

复杂度 O(N^2)（逐图 cdist）+ O(E log E)（排序截断），小分子（QM9 ≤29
原子 / PCQ 常规几十原子）完全够用；大体系正式训练应装匹配的
torch_cluster 走原路径（try 分支优先）。
"""

from __future__ import annotations

import torch


def radius_graph(
    pos: torch.Tensor,
    r: float,
    batch: torch.Tensor | None = None,
    loop: bool = False,
    max_num_neighbors: int | None = 32,
    **unused,
) -> torch.Tensor:
    """与 torch_cluster.radius_graph 同返回约定：edge_index (2, E)，
    [0]=源（row）、[1]=目标（col），cutoff 内全部无向边（双向成对）。"""
    device = pos.device
    n = pos.shape[0]
    if batch is None:
        batch = torch.zeros(n, dtype=torch.long, device=device)
    src_all, dst_all = [], []
    for g in torch.unique(batch, sorted=True):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        p = pos[idx]
        d = torch.cdist(p, p)
        adj = d <= float(r)
        if not loop:
            adj.fill_diagonal_(False)
        e_i, e_j = adj.nonzero(as_tuple=True)
        if e_i.numel() == 0:
            continue
        if max_num_neighbors is not None and max_num_neighbors > 0:
            dist = d[e_i, e_j]
            # 按 (j, dist) 稳定排序，每目标保留最近 k 个
            o1 = torch.argsort(dist, stable=True)
            e_i, e_j, dist = e_i[o1], e_j[o1], dist[o1]
            o2 = torch.argsort(e_j, stable=True)
            e_i, e_j = e_i[o2], e_j[o2]
            first = torch.ones_like(e_j, dtype=torch.bool)
            first[1:] = e_j[1:] != e_j[:-1]
            pos_idx = torch.arange(e_j.numel(), device=device)
            group = torch.cumsum(first.int(), 0) - 1
            rank = pos_idx - pos_idx[first][group]
            keep = rank < int(max_num_neighbors)
            e_i, e_j = e_i[keep], e_j[keep]
        src_all.append(idx[e_i])
        dst_all.append(idx[e_j])
    if not src_all:
        return torch.zeros(2, 0, dtype=torch.long, device=device)
    return torch.stack([torch.cat(src_all), torch.cat(dst_all)])
