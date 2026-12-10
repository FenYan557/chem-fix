#!/usr/bin/env python
"""Uni-Mol+ 式一体化预训练入口（设计见 `UniMol化改造设计.md`，12-03）。

与 ``run_coupled_pretrain.py`` 的唯一变量 = 修正器的拓扑：
耦合版是独立 10.9M GNN 模块串联在骨干前（已证伪，§39）；本版把 Δτ 头
（zero-init，~2.1M）长在骨干末层 atom 表示上，R 轮共享权重迭代，
四损失打在末轮修正后的几何上（闭环）。数据/课程/几何监督/骨干配置
全部与耦合门控逐项一致（数据加载直接复用 coupled.py）。

红线提醒：启动时必须用 ``--set-train`` 把关键训练配置全部显式写出，
禁止依赖默认值——chain 脚本（chains/chain_unified_gate20k.sh）里有范例。

数据模式（12-03 新增，用户拍板"预训练就用 PCQ 子集"）：
``--data-mode pcq`` 把训练数据换成 chemberta-132k 原子对齐配对
（pairs132k：RDKit 输入 + DFT 标签，同分子同原子序），在目标域直接
验证坐标映射+修正机制；QM9 模式保持不变（默认）。

用法（4 卡 DDP，20k 门控跑）::

    torchrun --nproc_per_node=4 --master_port=29573 \
      scripts/run_unified_pretrain.py \
      --data-mode pcq \
      --backbone-run runs/pretrain_rdkit8_gaponly_L8 \
      --out-dir runs/unified_L8_pcq_gate20k \
      --set-train total_steps=20000 --set-train warmup_steps=2000 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# 直跑（scripts/train/ 下）与符号链接（scripts/ 根）两种布局都兼容：
# 把脚本目录及其上两级都加进 path（repo 根 = 含 demol/ 的那一级）。
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        try:
            _reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass

import torch  # noqa: E402

from demol.configs import apply_overrides  # noqa: E402
from demol.coupled import CurriculumConfig, build_coupled_loaders  # noqa: E402
from demol.data import cycling_loader  # noqa: E402
from demol.losses import LossConfig, TargetStandardizer  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.pcqpair import GAP_INDEX, build_pcq_pair_loaders  # noqa: E402
from demol.qm9 import TARGET_NAMES  # noqa: E402
from demol.trainer import TrainConfig, set_seed  # noqa: E402
from demol.unified import UnifiedTrainer  # noqa: E402
from run_common import (  # noqa: E402
    describe_environment,
    ddp_cleanup,
    make_logger,
    parse_kv,
    print_param_summary,
    save_run_config,
    write_json,
)


def _load_backbone_run(run_dir: str) -> tuple[DeMolConfig, TrainConfig, LossConfig]:
    """骨干 run 的 config.json -> 三个配置（唯一权威，红线）。"""
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    model_cfg = DeMolConfig.from_dict(cfg["model"])
    train_cfg = TrainConfig.from_dict(cfg["train"])
    loss_cfg = LossConfig(
        w_prop=cfg["loss"]["w_prop"], w_mask=cfg["loss"]["w_mask"],
        w_coord=cfg["loss"]["w_coord"], w_bond=cfg["loss"]["w_bond"],
        prop_mode=cfg["loss"]["prop_mode"],
        target_indices=tuple(cfg["loss"]["target_indices"]),
        target_weights=tuple(cfg["loss"]["target_weights"]),
        coord_mode=cfg["loss"]["coord_mode"],
    )
    return model_cfg, train_cfg, loss_cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-mode", choices=("qm9", "pcq", "pairs"), default="qm9",
                    help="qm9 = rdkit8 多构象 + DFT cache（原始门控）；"
                         "pcq = chemberta-132k 原子对齐配对（pairs132k，目标域）；"
                         "pairs = 阶段 0b pairs_to_cache 产物（无 DFT，"
                         "强制 label/mid=0 纯 RDKit 课程，§7.3）")
    ap.add_argument("--cache", default=None,
                    help="训练输入 cache（默认按 data-mode："
                         "qm9=data/qm9_m3d_rdkit8_full，pcq=data/pcq_cache_pairs132k）")
    ap.add_argument("--dft-cache", default=None,
                    help="DFT cache（仅 qm9 模式；默认 data/qm9_m3d_cache）")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz",
                    help="DFT 坐标 sidecar（仅 pcq 模式；与 cache 行序对齐）")
    ap.add_argument("--plans", default=None,
                    help="手术计划目录（默认按 data-mode：<cache>_plans；"
                         "pcq 模式建在 pairs132k cache 上）")
    ap.add_argument("--val-cache", default=None,
                    help="训练期模型选择用的 PCQ valid cache（仅 pcq 模式；"
                         "默认 data/pcq_cache_v2；传 'none' 退回 pairs132k 切片）")
    ap.add_argument("--val-plans", default=None,
                    help="PCQ valid 的手术计划（默认 data/pcq_cache_v2_plans）")
    ap.add_argument("--val-subset", type=int, default=8000,
                    help="valid 等距子样本大小（0 = 全量 73,257，仅终判用得起）")
    ap.add_argument("--backbone-run", default="runs/pretrain_rdkit8_gaponly_L8",
                    help="骨干对照 run 目录（config.json + standardizer.json）")
    ap.add_argument("--backbone-ema", default=None,
                    help="warm start 权重（默认 <backbone-run>/ema_best40k.pt）")
    ap.add_argument("--out-dir", default="runs/unified_L8_gate20k")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    # 一体化修正头 / 轮循环 / 课程 / 几何损失
    ap.add_argument("--refine-hidden", type=int, default=512)
    ap.add_argument("--max-dtau-deg", type=float, default=30.0)
    ap.add_argument("--refine-head-type", choices=("cont", "basin"),
                    default="basin",
                    help="basin=§6.4 方向×幅度双头（盆地吸引子，默认）；"
                         "cont=旧连续 Δτ 回归头（对照臂）")
    ap.add_argument("--refine-n-classes", type=int, default=3,
                    help="盆地去数 C（②③ 三分类；槽位 0=保持 + 1..C 盆地）")
    ap.add_argument("--refine-mag-limit-deg", type=float, default=60.0,
                    help="单轮 Δ 限幅 ±60°（§6.5；δ 回归域 ±30° 不变）")
    ap.add_argument("--gumbel-tau0", type=float, default=1.0,
                    help="ST-Gumbel 温度初值（basin 头训练期）")
    ap.add_argument("--gumbel-tau1", type=float, default=0.5,
                    help="ST-Gumbel 温度终值（线性退火）")
    ap.add_argument("--w-clash", type=float, default=0.05,
                    help="防撞铰链权重（§6.5 防线②；0=关闭）")
    ap.add_argument("--clash-dmin", type=float, default=2.0,
                    help="防撞重原子最小间距（Å）")
    ap.add_argument("--r0-calib-w", type=float, default=0.1,
                    help="r=0 校准头辅助性质损失权重（§6.5；0=关闭）")
    ap.add_argument("--r0-detach", action="store_true",
                    help="r=0 校准头骨干侧 detach（默认 False=梯度贯通，"
                         "开启须在配置显式声明）")
    ap.add_argument("--bond-ic-feats", action="store_true",
                    help="键内坐标特征注入（§6.2 改造点 1）")
    ap.add_argument("--bond-ic-n-rbf", type=int, default=16)
    ap.add_argument("--tors-dual-channel", action="store_true",
                    help="Φ_tors sin 双通道（§6.2 门槛项）")
    ap.add_argument("--min-pair-dist", type=float, default=0.0,
                    help="防撞防线①：原子对距离 clamp（Å；0=关闭，建议 0.8）")
    ap.add_argument("--delta-cond", action="store_true",
                    help="Δ 条件化臂：已施加 Δτ 的 (sin,cos) 拼进下轮 atom 特征")
    ap.add_argument("--detach-inter-rounds", action="store_true",
                    help="轮间坐标 detach（省显存；默认全程可微）")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--geom-w0", type=float, default=1.0)
    ap.add_argument("--geom-w1", type=float, default=0.2)
    ap.add_argument("--label-prob", type=float, default=0.8)
    ap.add_argument("--mid-prob", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--set-train", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖 TrainConfig 字段（在骨干 run 配置之上）")
    ap.add_argument("--set-model", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖 DeMolConfig 字段（在骨干 run 配置之上；"
                         "如 gradient_checkpointing=true——R+1 次前向的显存阀门）")
    ap.add_argument("--resume", default=None, help="watchdog 续训（last.pt）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    # 数据模式默认路径解析（显式传入优先）
    if args.data_mode == "pcq":
        args.cache = args.cache or "data/pcq_cache_pairs132k"
        args.plans = args.plans or "data/pcq_cache_pairs132k_plans"
        if args.val_cache is None:
            args.val_cache = "data/pcq_cache_v2"
        args.val_plans = args.val_plans or "data/pcq_cache_v2_plans"
    elif args.data_mode == "pairs":
        args.cache = args.cache or "data/qm9_pairs_cache"
        args.plans = args.plans or "data/qm9_pairs_plans"
    else:
        args.cache = args.cache or "data/qm9_m3d_rdkit8_full"
        args.dft_cache = args.dft_cache or "data/qm9_m3d_cache"
        args.plans = args.plans or "data/qm9_m3d_cache_plans"

    model_cfg, train_cfg, loss_cfg = _load_backbone_run(args.backbone_run)
    train_cfg = apply_overrides(train_cfg, parse_kv(args.set_train))
    model_cfg = apply_overrides(model_cfg, parse_kv(args.set_model))
    train_cfg.out_dir = args.out_dir
    train_cfg.num_workers = args.num_workers
    train_cfg.seed = args.seed
    if train_cfg.pair_distill_w > 0:
        raise SystemExit("[err ] 一体化管线要求 pair_distill_w=0（红线见 UnifiedTrainer）")
    # 唯一变量：Δτ 修正头长到骨干上（骨干结构本身与对照 config.json 逐项一致）
    model_cfg = DeMolConfig.from_dict({
        **model_cfg.to_dict(),
        "refine_head": True,
        "refine_hidden": args.refine_hidden,
        "refine_max_dtau_deg": args.max_dtau_deg,
        "refine_delta_cond": args.delta_cond,
        "refine_head_type": args.refine_head_type,
        "refine_n_classes": args.refine_n_classes,
        "refine_mag_limit_deg": args.refine_mag_limit_deg,
        "bond_ic_feats": args.bond_ic_feats,
        "bond_ic_n_rbf": args.bond_ic_n_rbf,
        "tors_dual_channel": args.tors_dual_channel,
        "min_pair_dist": args.min_pair_dist,
    })
    curriculum = CurriculumConfig(
        label_prob=args.label_prob, mid_prob=args.mid_prob, noise=args.noise)
    if args.data_mode == "pairs" and (
            curriculum.label_prob > 0 or curriculum.mid_prob > 0):
        # §7.3：pairs 数据无 DFT 坐标，课程必须 100% 纯 RDKit 输入
        curriculum.label_prob = 0.0
        curriculum.mid_prob = 0.0
        print("[warn] pairs 模式强制 label_prob=mid_prob=0（无 pos_dft，§7.3）",
              flush=True)

    # ---- DDP 初始化（与 run_common.build_run 同协议）----------------------
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1
    if ddp:
        import torch.distributed as dist
        from datetime import timedelta

        nccl_ok = torch.cuda.is_available() and dist.is_nccl_available()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl" if nccl_ok else "gloo",
                timeout=timedelta(minutes=30))
        if nccl_ok:
            torch.cuda.set_device(local_rank)
    set_seed(train_cfg.seed)
    device = f"cuda:{local_rank}" if (ddp and torch.cuda.is_available()) else (
        "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    is_main = rank == 0

    # out_dir 各 rank 都会写（standardizer.save 在 Trainer 建目录之前），
    # 必须在这里无条件建——否则非主 rank 与 rank0 的 make_logger 建目录
    # 存在竞态（b64nc 冒烟抓获：rank2 FileNotFoundError standardizer.json）
    os.makedirs(args.out_dir, exist_ok=True)
    log, handle = make_logger(args.out_dir, enabled=is_main)
    try:
        env = describe_environment(device)
        log(f"[info] 一体化预训练 out={args.out_dir}")
        log(f"[info] env: {env}")
        log(f"[info] data_mode={args.data_mode} cache={args.cache} "
            f"plans={args.plans}"
            + (f" dftpos={args.dftpos}" if args.data_mode == "pcq"
               else f" dft_cache={args.dft_cache}"))
        log(f"[info] 骨干配置 <- {args.backbone_run}/config.json: "
            f"n_layers={model_cfg.n_layers} d={model_cfg.d_atom} "
            f"ffn_mult={model_cfg.ffn_mult} n_kernels={model_cfg.n_kernels}")
        log(f"[info] loss: prop_mode={loss_cfg.prop_mode} "
            f"target_indices={loss_cfg.target_indices} "
            f"w=({loss_cfg.w_prop},{loss_cfg.w_mask},{loss_cfg.w_coord},{loss_cfg.w_bond})")
        log(f"[info] train: lr={train_cfg.lr:g} batch={train_cfg.batch_size}"
            f"x{train_cfg.accum_steps}x{world_size} "
            f"total={train_cfg.total_steps} warmup={train_cfg.warmup_steps} "
            f"amp={train_cfg.amp} ema={train_cfg.ema_decay} "
            f"mask={train_cfg.mask_ratio} noise={train_cfg.coord_noise} "
            f"patience={train_cfg.early_stop_patience} "
            f"eval={train_cfg.eval_every} save={train_cfg.save_every}")
        log(f"[info] 修正头: type={args.refine_head_type} "
            f"hidden={args.refine_hidden} "
            + (f"n_classes={args.refine_n_classes} "
               f"mag_limit=±{args.refine_mag_limit_deg}° "
               f"gumbel_tau={args.gumbel_tau0}->{args.gumbel_tau1} "
               if args.refine_head_type == "basin"
               else f"max_dtau=±{args.max_dtau_deg}° ")
            + f"rounds={args.rounds} "
            f"delta_cond={args.delta_cond} detach={args.detach_inter_rounds} "
            f"geom_w={args.geom_w0}->{args.geom_w1} "
            f"clash(w={args.w_clash},dmin={args.clash_dmin}) "
            f"r0_calib(w={args.r0_calib_w},detach={args.r0_detach}) "
            f"bond_ic={args.bond_ic_feats}(rbf={args.bond_ic_n_rbf}) "
            f"tors_dual={args.tors_dual_channel} "
            f"min_pair_dist={args.min_pair_dist}")
        log(f"[info] 课程: label={curriculum.label_prob} mid={curriculum.mid_prob} "
            f"noise={curriculum.noise} q~U({curriculum.mid_lower},{curriculum.mid_upper})")

        if args.dry_run:
            model = DeMol(model_cfg)
            print_param_summary(model, "backbone+refine_head")
            save_run_config(args.out_dir, model_cfg, train_cfg, loss_cfg, extra={
                "stage": "unified_pretrain", "dry_run": True,
                "data_mode": args.data_mode,
                "refine_head_type": args.refine_head_type,
                "refine_hidden": args.refine_hidden,
                "refine_n_classes": args.refine_n_classes,
                "refine_mag_limit_deg": args.refine_mag_limit_deg,
                "gumbel_tau0": args.gumbel_tau0,
                "gumbel_tau1": args.gumbel_tau1,
                "w_clash": args.w_clash,
                "clash_dmin": args.clash_dmin,
                "r0_calib_w": args.r0_calib_w,
                "r0_detach": args.r0_detach,
                "bond_ic_feats": args.bond_ic_feats,
                "bond_ic_n_rbf": args.bond_ic_n_rbf,
                "tors_dual_channel": args.tors_dual_channel,
                "min_pair_dist": args.min_pair_dist,
                "max_dtau_deg": args.max_dtau_deg,
                "delta_cond": args.delta_cond,
                "detach_inter_rounds": args.detach_inter_rounds,
                "curriculum": curriculum.__dict__,
                "n_rounds": args.rounds,
                "geom_w0": args.geom_w0, "geom_w1": args.geom_w1,
                "backbone_run": os.path.abspath(args.backbone_run),
            })
            log("[dry ] 未加载数据、未执行任何前向/反向")
            return 0

        if args.data_mode == "pcq":
            use_pcq_valid = (args.val_cache is not None
                             and args.val_cache.lower() != "none")
            datasets, loaders = build_pcq_pair_loaders(
                args.cache, args.dftpos, args.plans,
                batch_size=train_cfg.batch_size,
                num_workers=train_cfg.num_workers,
                seed=train_cfg.seed, rank=rank, world_size=world_size,
                valid_cache=args.val_cache if use_pcq_valid else None,
                valid_plans=args.val_plans,
                valid_subset=args.val_subset,
            )
        elif args.data_mode == "pairs":
            from demol.pairs import build_pairs_loaders
            datasets, loaders = build_pairs_loaders(
                args.cache, args.plans,
                batch_size=train_cfg.batch_size,
                num_workers=train_cfg.num_workers,
                seed=train_cfg.seed, rank=rank, world_size=world_size,
            )
        else:
            datasets, loaders = build_coupled_loaders(
                args.cache, args.dft_cache, args.plans,
                batch_size=train_cfg.batch_size,
                num_workers=train_cfg.num_workers,
                seed=train_cfg.seed, rank=rank, world_size=world_size,
            )
        log(f"[info] split sizes: train={len(datasets['train'])} "
            f"val={len(datasets['val'])} test={len(datasets['test'])}")
        if args.data_mode == "pcq":
            log(f"[info] 模型选择集: "
                + (f"PCQ valid {args.val_cache} subset={args.val_subset} "
                   f"plans={args.val_plans}（目标分布，12-03 用户拍板）"
                   if use_pcq_valid else "pairs132k 行位次切片"))

        # standardizer 复用骨干 run 的（同数据同 targets，保证与对照同口径）；
        # pairs 模式无骨干 run 依赖，直接从 targets.npy 拟合（NaN 安全，
        # 全 NaN 列退化 (0,1) 占位、被 property_loss 掩码）
        std_path = os.path.join(args.backbone_run, "standardizer.json")
        if args.data_mode == "pairs":
            import numpy as _np
            _targets = _np.load(os.path.join(args.cache, "targets.npy"))
            standardizer = TargetStandardizer.fit(_targets)
            del _targets
            log(f"[info] standardizer <- pairs targets.npy 拟合: "
                f"col{GAP_INDEX}(gap) mean={standardizer.mean[GAP_INDEX]:.1f} "
                f"std={standardizer.std[GAP_INDEX]:.1f} meV")
        else:
            standardizer = TargetStandardizer.load(std_path)
        if args.data_mode == "pcq":
            # PCQ gap 分布与 QM9 不同：col GAP_INDEX 换成 PCQ 统计
            # （cache_stats.json 单位 eV -> x1000 转 meV，与骨干同单位）；
            # 其余 11 列标签全 NaN、被损失掩码，统计值无关紧要但保持原样。
            with open(os.path.join(args.cache, "cache_stats.json"),
                      encoding="utf-8") as fh:
                pcq_stats = json.load(fh)["gap_ev"]
            standardizer.mean[GAP_INDEX] = pcq_stats["mean"] * 1000.0
            standardizer.std[GAP_INDEX] = pcq_stats["std"] * 1000.0
            log(f"[info] standardizer col{GAP_INDEX}(gap) <- PCQ 统计: "
                f"mean={standardizer.mean[GAP_INDEX]:.1f} "
                f"std={standardizer.std[GAP_INDEX]:.1f} meV")
        standardizer.save(os.path.join(args.out_dir, "standardizer.json"))

        model = DeMol(model_cfg)
        _cold_start = (args.backbone_ema is not None
                       and args.backbone_ema.lower() == "none")
        ema_path = None  # 冷启动时保持 None；save_run_config 处按条件取 abspath
        if not _cold_start:
            ema_path = args.backbone_ema or os.path.join(
                args.backbone_run, "ema_best40k.pt")
            missing, unexpected = model.load_pretrained(ema_path, strict=False)
            # missing 必须恰好 = 修正头（+ 可选 Δ 条件化投影）的键，多一个都
            # 说明骨干结构和 ckpt 对不上（§36 Frankenstein 事故的防线）
            # 修正头及 §6.2 注入模块的键（basin 臂 refine_basin.*；cont 臂
            # refine_dtau.*；内坐标注入 bond_ic_proj./basis_tors_sin.*；
            # Δ 条件化 delta_cond_proj.*）——多一个都说明骨干和 ckpt 对不上
            allowed = ("refine_dtau.", "refine_basin.", "delta_cond_proj.",
                       "bond_ic_proj.", "basis_tors_sin.")
            bad = [k for k in missing if not k.startswith(allowed)]
            if bad:
                raise SystemExit(
                    f"[err ] warm start 缺键超出修正头范围: {bad[:5]}")
            if unexpected:
                raise SystemExit(
                    f"[err ] warm start 多出未知键: {unexpected[:5]}")
            log(f"[info] 骨干 warm start <- {ema_path} "
                f"(missing={len(missing)} 全是修正头, unexpected=0)")
        else:
            log("[info] warm start 关闭（--backbone-ema none）：冷启动训练")

        target_names = tuple(TARGET_NAMES[i] for i in loss_cfg.target_indices)
        trainer = UnifiedTrainer(
            model, train_cfg, loss_cfg,
            standardizer=standardizer, target_names=target_names,
            curriculum=curriculum, n_rounds=args.rounds,
            geom_w0=args.geom_w0, geom_w1=args.geom_w1,
            delta_cond=args.delta_cond,
            detach_inter_rounds=args.detach_inter_rounds,
            gumbel_tau0=args.gumbel_tau0, gumbel_tau1=args.gumbel_tau1,
            w_clash=args.w_clash, clash_dmin=args.clash_dmin,
            r0_calib_w=args.r0_calib_w, r0_detach=args.r0_detach,
            device=device, ddp=ddp, rank=rank,
            local_rank=local_rank, world_size=world_size,
        )
        if is_main:
            print_param_summary(model, "backbone+refine_head")
            save_run_config(args.out_dir, model_cfg, train_cfg, loss_cfg, extra={
                "stage": "unified_pretrain",
                "environment": env,
                "data_mode": args.data_mode,
                "cache": os.path.abspath(args.cache),
                "val_cache": (os.path.abspath(args.val_cache)
                              if args.data_mode == "pcq" and use_pcq_valid
                              else None),
                "val_subset": (args.val_subset
                               if args.data_mode == "pcq" else None),
                "dft_cache": (os.path.abspath(args.dft_cache)
                              if args.dft_cache else None),
                "dftpos": (os.path.abspath(args.dftpos)
                           if args.data_mode == "pcq" else None),
                "plans": os.path.abspath(args.plans),
                "refine_head_type": args.refine_head_type,
                "refine_hidden": args.refine_hidden,
                "refine_n_classes": args.refine_n_classes,
                "refine_mag_limit_deg": args.refine_mag_limit_deg,
                "gumbel_tau0": args.gumbel_tau0,
                "gumbel_tau1": args.gumbel_tau1,
                "w_clash": args.w_clash,
                "clash_dmin": args.clash_dmin,
                "r0_calib_w": args.r0_calib_w,
                "r0_detach": args.r0_detach,
                "bond_ic_feats": args.bond_ic_feats,
                "bond_ic_n_rbf": args.bond_ic_n_rbf,
                "tors_dual_channel": args.tors_dual_channel,
                "min_pair_dist": args.min_pair_dist,
                "max_dtau_deg": args.max_dtau_deg,
                "delta_cond": args.delta_cond,
                "detach_inter_rounds": args.detach_inter_rounds,
                "curriculum": curriculum.__dict__,
                "n_rounds": args.rounds,
                "geom_w0": args.geom_w0, "geom_w1": args.geom_w1,
                "backbone_run": os.path.abspath(args.backbone_run),
                "backbone_ema": (os.path.abspath(ema_path)
                                 if ema_path else None),
            })

        if args.resume:
            payload = trainer.load_checkpoint(args.resume)
            log(f"[info] 从 {args.resume} 恢复，step={payload.get('step')}")

        result = trainer.fit(
            cycling_loader(loaders["train"]), loaders["val"], log_fn=log)

        # 终态评估（val/test，推理协议 = R 轮修正），ema_model 导出留给 chain
        metrics = {}
        for split in ("val", "test"):
            m = trainer.evaluate(loaders[split])
            metrics[split] = m
            mae_str = "  ".join(f"{k}_mae={v:.4g}" for k, v in m["mae"].items())
            dtau_str = "/".join(f"{d:.2f}" for d in m["dtau_deg_per_round"])
            log(f"[{split}] n={m['n']} loss={m['loss']:.5g} {mae_str} "
                f"|dtau|deg/轮={dtau_str}")
        if is_main:
            write_json(os.path.join(args.out_dir, "final_metrics.json"),
                       {"steps": result["steps"], "splits": metrics,
                        "history": result["history"][-20:]})
    finally:
        ddp_cleanup(world_size)
        handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
