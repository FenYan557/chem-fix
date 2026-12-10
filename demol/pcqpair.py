#!/usr/bin/env python
"""PCQ chemberta-132k 配对数据集（Uni-Mol+ 式一体化的 PCQ 数据侧）。

与 ``coupled.CoupledDataset``（QM9 版）同产出接口（item 附 ``pos_dft`` +
``plan``，collate 直接复用 ``coupled_collate``），但数据源不同：

- 基 cache = ``data/pcq_cache_pairs132k``（132,141 行，RDKit 构象）。
  ``build_pair_jsonl.py`` 在 SDF mol 副本上现场嵌入 RDKit 构象，
  与 DFT 构象**严格原子对齐**（同一 mol 对象 -> 同一原子顺序），
  无需图同构映射。
- DFT 坐标 = ``data/pcq/pairs132k_dftpos.npz``（``pos_dft`` 平铺 +
  ``n_atoms``，与 cache 行序一一对应；~47MB 直接进内存）。
- 手术计划 = ``build_surgery_plans.py`` 建在 pairs132k cache 上
  （原子序 = SDF 序 = DFT 序，计划对 pos / pos_dft 同时有效）。
- targets 只有 1 列 gap（eV）-> pad 成 12 列：col ``GAP_INDEX`` = gap
  **x1000 转 meV**（与骨干 standardizer 同单位），其余列 NaN 由
  ``property_loss`` 的逐元素掩码自动忽略。保住 warm start 的 12 宽
  prop 头与 gap 列权重（LoRA 的 n_targets=1 新建头方案不复用）。

val 划分：cache 全部行 split=0（无自带 val），按行位次每 ``val_mod``
行划 1 行做 val（位置确定性，train/val 两个实例互补、不重叠）。
门控终评（PCQ valid 73,257，RDKit 构象）走
``scripts/eval/eval_pcq_zeroshot_unified.py``，口径与 QM9 版一致。
"""

from __future__ import annotations

import numpy as np
import torch

from demol.corrector import load_plan_arrays, plan_row
from demol.coupled import coupled_collate
from demol.pcq import VocabDowngradeDataset
from demol.qm9 import N_TARGETS, QM9Dataset, TARGET_NAMES

GAP_INDEX = TARGET_NAMES.index("gap")  # cache 列序 mu alpha homo lumo gap ... -> 4


class PCQValidDataset(torch.utils.data.Dataset):
    """PCQ valid（RDKit 构象 + vocab 降级，既有评估口径）+ 手术计划，
    targets pad 成 12 列（col4 = gap x1000 转 meV）。

    训练期模型选择专用（12-03 用户拍板）：分布 = 目标评测分布，val 指标
    直接是目标口径（meV），且与 stage2 终判（eval_pcq_zeroshot_unified.py
    全量 73,257）同源。valid 无 DFT 几何 -> ``pos_dft`` 置零占位
    （coupled_collate 形状对齐用；UnifiedTrainer.evaluate 弹出即弃，
    不参与任何计算）。

    默认按位次等距抽 ``subset`` 行（确定性、重启一致），把每轮 eval 压到
    ~1 分钟；subset=0 用全量 73,257。
    """

    def __init__(self, cache_dir: str, plan_dir: str, subset: int = 8000):
        base = QM9Dataset(cache_dir, split_ids=(1,))
        self.inner = VocabDowngradeDataset(base)
        self.rows = base.rows            # 绝对行号（plan_row 用）
        n = len(self.rows)
        if subset and 0 < subset < n:
            stride = n / subset
            self.sel = np.floor(np.arange(subset) * stride).astype(np.int64)
        else:
            self.sel = np.arange(n, dtype=np.int64)
        self.plans = load_plan_arrays(plan_dir)
        if int(self.rows[-1]) >= len(self.plans["n_atoms"]):
            raise ValueError(
                f"{plan_dir} 只覆盖 {len(self.plans['n_atoms'])} 行，"
                f"valid 需要到行 {int(self.rows[-1])}（plans 必须建在整个 "
                f"{cache_dir} 上，含 split=1 行）")

    def __len__(self) -> int:
        return int(self.sel.shape[0])

    def __getitem__(self, k: int) -> dict:
        pos = int(self.sel[k])
        item = self.inner[pos]
        item["plan"] = plan_row(self.plans, int(self.rows[pos]))
        # valid 无 DFT 坐标：零占位（collate 形状对齐用，eval 弹出即弃）
        item["pos_dft"] = np.zeros((item["n"], 3), dtype=np.float32)
        t = np.full((N_TARGETS,), np.nan, dtype=np.float32)
        t[GAP_INDEX] = float(item["targets"][0]) * 1000.0   # eV -> meV
        item["targets"] = t
        return item


class PCQPairDataset(QM9Dataset):
    """pairs132k cache + DFT 坐标 sidecar + 手术计划，targets pad 成 12 列。"""

    def __init__(
        self,
        cache_dir: str,
        dftpos_path: str,
        plan_dir: str,
        split_ids: tuple[int, ...] = (0,),
        carve: str = "train",
        val_mod: int = 50,
    ):
        super().__init__(cache_dir, split_ids)
        n_cache = len(self.arrays["index"])

        side = np.load(dftpos_path)
        pos_dft = np.asarray(side["pos_dft"], dtype=np.float32)
        n_atoms = np.asarray(side["n_atoms"], dtype=np.int64)
        if len(n_atoms) != n_cache:
            raise ValueError(
                f"{dftpos_path} 行数（{len(n_atoms)}）与 cache（{n_cache}）不一致")
        offsets = np.concatenate([[0], np.cumsum(n_atoms)]).astype(np.int64)
        if int(offsets[-1]) != pos_dft.shape[0]:
            raise ValueError(
                f"{dftpos_path} 自洽性失败：sum(n_atoms)={int(offsets[-1])} "
                f"!= pos_dft 行数 {pos_dft.shape[0]}")
        self.dft_pos = pos_dft
        self.dft_offsets = offsets

        self.plans = load_plan_arrays(plan_dir)
        if len(self.plans["n_atoms"]) < n_cache:
            raise ValueError(
                f"{plan_dir} 只覆盖 {len(self.plans['n_atoms'])} 行 < cache "
                f"{n_cache} 行，请先跑全量 build_surgery_plans.py --cache {cache_dir}")

        # split 列全 0（无自带 val）-> 按位次切 val（确定性、互补）
        rows = self.rows
        if carve == "train":
            rows = rows[(np.arange(len(rows)) % val_mod) != 0]
        elif carve == "val":
            rows = rows[(np.arange(len(rows)) % val_mod) == 0]
        elif carve not in (None, "all"):
            raise ValueError(f"未知 carve={carve!r}（train/val/all）")
        self.rows = rows

    def close(self) -> None:
        super().close()
        for arr in self.plans.values():
            mapping = getattr(arr, "_mmap", None)
            if mapping is not None:
                mapping.close()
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
                f"pairs132k 行 {row}：DFT/cache 原子数不一致 "
                f"({pos_dft.shape[0]} vs {item['n']})，原子对齐假设破裂")
        item["pos_dft"] = pos_dft
        item["plan"] = plan_row(self.plans, row)
        # 1 列 gap(eV) -> 12 列（gap 列 x1000 转 meV，其余 NaN 交给损失掩码）
        t = np.full((N_TARGETS,), np.nan, dtype=np.float32)
        t[GAP_INDEX] = float(item["targets"][0]) * 1000.0
        item["targets"] = t
        return item


def build_pcq_pair_loaders(
    cache_dir: str,
    dftpos_path: str,
    plan_dir: str,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    val_mod: int = 50,
    valid_cache: str | None = None,
    valid_plans: str | None = None,
    valid_subset: int = 8000,
) -> tuple[dict[str, PCQPairDataset], dict[str, torch.utils.data.DataLoader]]:
    """与 ``coupled.build_coupled_loaders`` 同分片协议；test 复用 val。

    默认 val = pairs132k 行位次 1/val_mod 切片；传 ``valid_cache`` 则改用
    PCQ valid（目标分布）做模型选择——12-03 用户拍板：模型质量按
    PCQ valid 的 RDKit 构象选。
    """
    if valid_cache:
        val_ds = PCQValidDataset(valid_cache, valid_plans, subset=valid_subset)
        val_entry = {"val": val_ds, "test": val_ds}
    else:
        val_entry = {
            "val": PCQPairDataset(cache_dir, dftpos_path, plan_dir,
                                  split_ids=(0,), carve="val", val_mod=val_mod),
            "test": PCQPairDataset(cache_dir, dftpos_path, plan_dir,
                                   split_ids=(0,), carve="val", val_mod=val_mod),
        }
    datasets = {
        "train": PCQPairDataset(cache_dir, dftpos_path, plan_dir,
                                split_ids=(0,), carve="train", val_mod=val_mod),
        **val_entry,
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
            shuffle=sampler is None, sampler=sampler, drop_last=True,
            generator=generator, **common),
        "val": torch.utils.data.DataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False, **common),
        "test": torch.utils.data.DataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False, **common),
    }
    return datasets, loaders
