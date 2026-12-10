"""DataLoader plumbing on top of :mod:`demol.qm9`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Iterator

import numpy as np
import torch

from .losses import TargetStandardizer
from .qm9 import QM9Dataset, qm9_collate

__all__ = [
    "DataBundle",
    "build_datasets",
    "build_loaders",
    "cycling_loader",
    "fit_standardizer",
]


@dataclass
class DataBundle:
    """Datasets plus their loaders for the three official QM9 splits."""

    train: torch.utils.data.DataLoader
    val: torch.utils.data.DataLoader
    test: torch.utils.data.DataLoader
    datasets: dict[str, QM9Dataset]


class PairedDistributedSampler(torch.utils.data.Sampler):
    """Shuffle over molecule *pairs* and emit both rows of a pair adjacently.

    Expects the cache's train rows to be interleaved [view0_0, view1_0,
    view0_1, view1_1, ...] (see scripts/build_mix55_cache.py).  Shuffling is
    over pair ids, so both views of a molecule always land in the same
    per-rank stream and hence the same batch (batch sizes are even).
    Compatible with ``cycling_loader``'s per-pass ``set_epoch`` call.
    """

    def __init__(self, n_pairs: int, num_replicas: int = 1, rank: int = 0,
                 shuffle: bool = True, seed: int = 42):
        self.n_pairs = n_pairs
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.n_loc = n_pairs // num_replicas  # drop remainder pairs

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_loc * 2

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.shuffle:
            order = torch.randperm(self.n_pairs, generator=g).tolist()
        else:
            order = list(range(self.n_pairs))
        order = order[: self.n_loc * self.num_replicas]
        chunk = order[self.rank * self.n_loc: (self.rank + 1) * self.n_loc]
        out: list[int] = []
        for p in chunk:
            out.append(2 * p)
            out.append(2 * p + 1)
        return iter(out)


def build_datasets(cache_dir: str) -> dict[str, QM9Dataset]:
    """Train / validation / test datasets using the paper's 10k / 10,831 split."""
    return {
        "train": QM9Dataset(cache_dir, split_ids=(0,)),
        "val": QM9Dataset(cache_dir, split_ids=(1,)),
        "test": QM9Dataset(cache_dir, split_ids=(2,)),
    }


def fit_standardizer(dataset: QM9Dataset) -> TargetStandardizer:
    """Label standardisation statistics from the *training* split only."""
    targets = np.asarray(dataset.arrays["targets"])[dataset.rows]
    return TargetStandardizer.fit(targets)


def build_loaders(
    cache_dir: str,
    batch_size: int,
    num_workers: int = 0,
    shuffle_train: bool = True,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
) -> DataBundle:
    datasets = build_datasets(cache_dir)
    common = dict(collate_fn=qm9_collate, num_workers=num_workers)
    if num_workers > 0:
        common.update(persistent_workers=True, pin_memory=True)
    sampler = None
    generator = None
    paired_marker = os.path.join(cache_dir, "paired.json")
    n_pairs = None
    if os.path.exists(paired_marker):
        with open(paired_marker) as fh:
            n_pairs = int(json.load(fh)["n_train_pairs"])
    if n_pairs is not None:
        # 配对缓存（train 行按 [dft_i, rdk_i] 交错）：按"对"洗牌分发，
        # 保证同一分子的两个视图落在同一 batch 内。
        sampler = PairedDistributedSampler(
            n_pairs, num_replicas=world_size, rank=rank,
            shuffle=shuffle_train, seed=seed,
        )
    elif world_size > 1:
        # DDP：每个 rank 一个不相交的分片；DistributedSampler 只做索引运算，
        # 不依赖进程组，单进程下也能用来测试分片是否正确。
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(
            datasets["train"],
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle_train,
            seed=seed,
            drop_last=True,
        )
    elif shuffle_train:
        generator = torch.Generator()
        generator.manual_seed(seed)
    train = torch.utils.data.DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=False if sampler is not None else shuffle_train,
        sampler=sampler,
        drop_last=True,
        generator=generator,
        **common,
    )
    val = torch.utils.data.DataLoader(
        datasets["val"], batch_size=batch_size, shuffle=False, **common
    )
    test = torch.utils.data.DataLoader(
        datasets["test"], batch_size=batch_size, shuffle=False, **common
    )
    return DataBundle(train=train, val=val, test=test, datasets=datasets)


def cycling_loader(loader: torch.utils.data.DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    """Infinite iterator over ``loader`` so training is driven by step count.

    With a ``DistributedSampler`` each pass calls ``set_epoch`` so every rank
    re-shuffles its shard differently on every sweep through the dataset.
    """
    sampler = getattr(loader, "sampler", None)
    epoch = 0
    while True:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1
