"""阶段 0b pairs 数据集：坐标映射 pairs（cache + plan）直喂轨道 A/B。

数据来源：``scripts/data/pairs_to_cache.py`` 把 build_training_pairs 的
jsonl 产物转成 QM9Dataset 兼容 cache（输入 = best-of-16 MMFF 构象，
§7.3 定稿协议）+ corrector 手术计划目录（V2 五数组齐全：
quad_type/quad_basin(1 起)/quad_delta(弧度)/quad_ring/quad_depth）。

与 CoupledDataset 的差别：**没有 DFT cache**。几何监督全部来自计划里的
预计算盆地/幅度标签（unified.py 的 basin 损失路径），``pos_dft`` 以全零
占位（unified.py 训练步已补丁：零占位 + label_prob=mid_prob=0 时跳过
课程采样与 pos_dft 诊断；eval 路径本来就对全零 pos_dft 容错）。
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .corrector import load_plan_arrays, plan_row
from .coupled import coupled_collate  # noqa: F401  （re-export，调用方统一入口）
from .qm9 import QM9Dataset


class PairsDataset(QM9Dataset):
    """QM9Dataset + 手术计划 + pos_dft 零占位。

    ``split_ids`` 语义同 QM9Dataset（0=train/1=val/2=test，split.npy 由
    转换器按 make_split(42) 写出）；要全量训练传 ``split_ids=(0, 1, 2)``。
    """

    def __init__(self, cache_dir: str, plan_dir: str,
                 split_ids: tuple[int, ...] = (0,)):
        super().__init__(cache_dir, split_ids)
        self.plans = load_plan_arrays(plan_dir)
        n_planned = len(self.plans["n_atoms"])
        n_cache = len(self.arrays["index"])
        if n_planned != n_cache:
            raise ValueError(
                f"计划行数 {n_planned} != cache 行数 {n_cache}："
                f"{plan_dir} 与 {cache_dir} 不是同一次 pairs_to_cache 的产物")
        if not np.array_equal(np.asarray(self.plans["n_atoms"]),
                              np.diff(np.asarray(self.arrays["atom_offsets"]))):
            raise ValueError(
                "plan n_atoms 与 cache atom_offsets 逐行不一致："
                "cache/plans 来自不同转换轮次或被污染")

    def close(self) -> None:
        super().close()
        for arr in self.plans.values():
            mapping = getattr(arr, "_mmap", None)
            if mapping is not None:
                mapping.close()
        self.plans = {}

    def __getitem__(self, k: int) -> dict:
        item = super().__getitem__(k)
        row = int(self.rows[k])
        item["plan"] = plan_row(self.plans, row)
        item["pos_dft"] = np.zeros((item["n"], 3), dtype=np.float32)
        return item


def build_pairs_loaders(
    cache_dir: str,
    plan_dir: str,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    train_split_ids: tuple[int, ...] = (0,),
    val_split_ids: tuple[int, ...] = (1,),
) -> tuple[dict[str, PairsDataset], dict[str, torch.utils.data.DataLoader]]:
    """与 build_coupled_loaders 同分片协议；val 缺失时退回 train 切片。

    pairs cache 只有一份（train 池），PCQ 协议的官方 valid 走独立 cache，
    这里的 "val" 只是训练期模型选择用的留出切片（split.npy 的 1 段）。
    """
    datasets = {
        "train": PairsDataset(cache_dir, plan_dir, split_ids=train_split_ids),
        "val": PairsDataset(cache_dir, plan_dir, split_ids=val_split_ids),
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
            shuffle=(sampler is None), sampler=sampler,
            generator=generator, drop_last=True, **common),
        "val": torch.utils.data.DataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False, **common),
    }
    if len(datasets["val"]) == 0:
        # 小 cache（--limit 调试集）split 全 train -> 空 val 会崩 evaluate：
        # 退回 train 做冒烟级评估（docstring 承诺的兜底，见上）
        datasets["val"] = datasets["train"]
        loaders["val"] = torch.utils.data.DataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False, **common)
    # pairs 无独立 test 分段：test 别名 val（与 pcqpair 的 {val: ds, test: ds}
    # 别名兜底一致；run_unified_pretrain 的终态评估固定遍历 val/test）
    datasets["test"] = datasets["val"]
    loaders["test"] = loaders["val"]
    return datasets, loaders
