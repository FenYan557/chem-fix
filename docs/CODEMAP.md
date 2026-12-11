# 代码地图（CODEMAP）

chem-fix = 双轨全量几何修正项目。**轨道 A**：DeMol 双通道骨干 + 内嵌盆地
修正头；**轨道 B**：GotenNet 闭环修正栈。两轨共享同一套数据/几何协议。

```
chem-fix/
├── demol/        轨道 A + 共享基建（Python 包）
├── goten/        轨道 B 独立包
├── vendor/gotennet/   上游 GotenNet 本体（MIT，fork 改动点见下）
├── configs/backbone_12L_d768/   生产骨干配置（12L/d768，354M）
├── scripts/      train/ data/ eval/ + 运维工具
├── runs/         复跑 shell 脚本
└── docs/         架构文档 + 本图
```

---

## demol/ —— 按职责看（物理平铺，逻辑分五组）

### 轨道 A（两个文件就是全部）
| 文件 | 职责 |
|---|---|
| `model.py` (654行) | DeMol 双通道骨干（atom/bond 两路注意力+交叉）+ 内嵌 basin 修正头（L452 起，`refine_head=True` 才建）。参数账：354M 中修正头仅 ~2.1M，大头是 ffn_mult=4 的 48 个 FFN（`--set-model ffn_mult=1` → 论文口径 180.7M） |
| `unified.py` (582行) | UnifiedTrainer：R=3 闭环 `refine_forward`（L89）、四损失、basin 标签路径（τ_DFT=μ[basin]+δ 重建）、tau_err 逐成分诊断 |

### 几何修正栈（双轨共享的红线所在）
| 文件 | 职责 |
|---|---|
| `corrector.py` (518行) | 手术计划数组协议（PLAN_ARRAYS+V2 五数组）、`apply_corrections`（Rodrigues 手术）、`batch_torsion_cossin`（**τ 符号权威约定**） |
| `geomhead.py` (260行) | `BasinRefineHead` 方向×幅度双头（L248，zero-init 末层+保持先验）、盆地中心词表 `_BASIN_CENTERS`、环皱中心 |
| `icfeat.py` (160行) | 内坐标特征（键长 RBF/键角/面角 (cos,sin)）；Track A 键级注入与 Track B 原子级注入共用 |
| `refine.py` (60行) | refine 小工具 |

### 基建
| 文件 | 职责 |
|---|---|
| `trainer.py` (446行) | 训练基类：**DDP/AMP/EMA/checkpoint 全在这**（L166-214 装配，rank0 独写日志/ckpt） |
| `losses.py` (195行) | LossConfig + TargetStandardizer（NaN 安全） |
| `configs.py` | 配置 dataclass + `--set-*` 覆盖机制 |
| `data.py` | cycling_loader 等 loader 工具 |
| `encoding.py` (283行) | 位置/图编码（SPD 等） |
| `features.py` (270行) | RDKit 特征化（7 原子字段/5 键字段词表） |
| `chem.py` (266行) | 纯 numpy 图算法（邻接/最短路/共享原子矩阵） |
| `hubio.py` (218行) | 模型/数据 hub IO |

### 数据集（cache 协议 + 加载器）
| 文件 | 职责 |
|---|---|
| `qm9.py` (530行) | QM9Dataset + cache 数组布局（write_cache/CACHE_ARRAYS）+ make_split + coupled_collate 的底层 collate |
| `pairs.py` (88行) | **阶段 0b pairs 入口**（三数据集共用）：PairsDataset = QM9Dataset + plan + pos_dft 零占位；`build_pairs_loaders`（含 DistributedSampler） |
| `coupled.py` (481行) | 耦合版加载器 + coupled_collate + 课程配置 |
| `pcqpair.py` (175行) | PCQ-132k 旧数据模式 |
| `pcq.py` (106行) | PCQ valid cache |

### 旧代码（只看别动）
`taunet.py`(1131行，早期修正网络) / `lora.py` / `benchmarks.py`

### 兼容垫片
`demol/gotenet_track.py` —— 轨道 B 已搬去 `goten/`，此文件仅 re-export，
旧导入路径不炸（`demol.gotenet_track.GotenTrack is goten.track.GotenTrack`）。

---

## goten/ —— 轨道 B（全部就两个文件）

| 文件 | 职责 |
|---|---|
| `goten/track.py` (253行) | `GotenTrack`：紧凑无 padding 图（_flat）→ 半径图+IC 特征 → fork 骨干 → (h,X) → x_inv 压缩 → BasinRefineHead（与 A 轨同头）→ apply_corrections → R 轮循环 → 性质头读出。**今晨四处修复（cutoff_fn/GotenNet-vs-wrapper/零长边 NaN/x_inv 读出）都带注释** |
| `goten/__init__.py` | 包导出 |

`vendor/gotennet/` 本体只看
`gotennet/models/representation/gotennet.py`（fork 增量：`n_ic_feats`/
`ic_proj` 注入，L978 forward 的 `ic_feats` 参数）。

---

## scripts/ —— 按用途

### train/（训练与验证）
- `run_unified_pretrain.py` —— **唯一生产入口**（torchrun DDP 就绪，L221-240 初始化；`--data-mode pairs` 走三数据集 pairs）
- 冒烟：`smoke_pairs.py`（Track A×pairs 16 项）、`smoke_goten_track.py`（Track B 13 项）、`smoke_goten_ddp.py`（Track B DDP+bf16 11 项）
- 探针：`probe_pairs_batch.py`（输入键/标签值域）、`probe_goten_pairs.py`（Track B×真实 pairs batch）、`debug_goten_nan.py`（逐段 NaN 定位）
- `run_common.py`（DDP 公共件）、`ddp_smoke.py`、`run_pretrain.py`/`run_pcq_finetune.py`（旧入口）

### data/（数据流水线）
- `pairs_to_cache.py` —— pairs jsonl → cache+plans 转换器。**头部 42 行 docstring 是全部口径差的红线清单**（τ 取负/basin +1/弧度/meV/执行序重排/侧向翻转/流式读取）
- `check_pairs_cache.py` —— 校验器（`RESULT: OK` 为通过）
- （上游 `build_training_pairs.py` 在数据构建服务器侧运行）

### eval/（15 个评估/审计脚本，不参与训练）
plane_audit / plane_census / conformer_plane_select(2) / torsion_surgery /
verify_corrector / eval_pcq_* / basin_predict / conf_* 等。

### 运维工具（审查可跳过）
`six.py`/`six_put.py`/`six_get.py`（3090 通道）、`ms_upload.py`（ModelScope
上传）、`deploy_qm9_3090.ps1`、`collect_upload.ps1`、`sync_push_z.py`、
`probe_env_six.sh`、`run_m3d_convert_six.sh`

---

## 数据流一图

```
build_training_pairs.py（服务器，16 构象 best-of-16 MMFF）
        │  train.jsonl.gz（坐标映射后记录）
        ▼
scripts/data/pairs_to_cache.py   ← 口径差全在这消除（docstring 清单）
        │  *_cache/（QM9 布局：z/pos/bonds/spd/targets…）+ *_plans/（V2 五数组）
        ▼
demol/pairs.py  PairsDataset ──coupled_collate──▶ batch + plan
        │
        ├──▶ 轨道 A：demol/model.py + demol/unified.py（run_unified_pretrain.py 驱动）
        └──▶ 轨道 B：goten/track.py（训练器待补，冒烟/探针已全绿）
```

## 关键协议锚点（审查时对照）
- **τ 符号**：pairs ≡ −corrector 口径，转换器取负（pairs_to_cache L313-317 自校验 0.05°）
- **basin 1 基**：0 号槽=保持，永不是监督标签（geomhead L252-256）
- **quad_delta 弧度**；**gap 统一 meV**（ha×27211.4 / ev×1000）
- **标签门**：`basin > 0` 才是有效监督位（quad_mask ∧ basin>0）
- **退化轴**：轴端键角 >175° 的平面无扭转自由度，构建期丢弃
