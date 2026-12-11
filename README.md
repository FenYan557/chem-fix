# chem-fix

> 全量一体化几何修正项目的工作区。设计文档：`docs/全量几何修正架构.md`（v4.1）。
> **代码地图：`docs/CODEMAP.md`（找代码先看它）**。
> 代码来源：`Chem-dbscan/demol_qm9` 中**在该架构思路下可复用**的部分；
> 已证伪路线（TorsionGNN v1/v2、耦合修正器、TauNet 本体）与一次性诊断脚本未复制。

---

## 全量训练快速启动（超大服务器）

> 数据在 ModelScope 数据集仓库 `Fenyan557/rdk`，代码在本仓库。

### 1. 环境

    pip install torch --index-url https://download.pytorch.org/whl/cu121   # 按服务器 CUDA 选
    pip install numpy modelscope rdkit

### 2. 拉数据（ModelScope `Fenyan557/rdk`）

    modelscope download --dataset Fenyan557/rdk --include 'qm9_pairs/*' --local_dir data
    modelscope download --dataset Fenyan557/rdk --include 'pcq_pairs/*' --local_dir data
    modelscope download --dataset Fenyan557/rdk --include 'm3d_pairs/*' --local_dir data

每份 pairs = RDKit 16 选 1 全原子输入构象 + 逐面 DFT 几何标签（basin/δ/面类型）+ gap。
（数据集仓库若是私有，先 `modelscope login`。）

### 3. pairs → 训练 cache（每个数据集一次；QM9 123k 分子 8 核约 1 分钟）

    python scripts/data/pairs_to_cache.py --pairs data/qm9_pairs/train.jsonl.gz \
        --cache-out data/qm9_pairs_cache --plans-out data/qm9_pairs_plans \
        --gap-unit ha --workers 16          # PCQ/M3D 用 --gap-unit ev
    python scripts/data/check_pairs_cache.py --cache data/qm9_pairs_cache \
        --plans data/qm9_pairs_plans        # 输出 RESULT: OK 才放行

红线：转换必须在与构建 pairs **相同 RDKit 版本**的环境里跑（④ 环重建依赖 SSSR 遍历确定性）。

### 4. 出厂自检（生产尺寸 12L/d768/354M，约 10 分钟）

    python scripts/train/smoke_pairs.py --full \
        --cache data/qm9_pairs_cache --plans data/qm9_pairs_plans \
        --batch-size 32 --steps 30 --amp bf16 --num-workers 4

16 项全绿 = 数据链 + 闭环训练 + checkpoint 环回全部可用。

### 5. 全量开跑（示例：2 卡 DDP）

    torchrun --nproc_per_node=2 --master_port=29573 scripts/train/run_unified_pretrain.py \
        --data-mode pairs --cache data/pcq_pairs_cache --plans data/pcq_pairs_plans \
        --backbone-run configs/backbone_12L_d768 --backbone-ema none \
        --out-dir runs/full_pcq_pairs \
        --set-train total_steps=100000 --set-train warmup_steps=2000 \
        --set-train amp=bf16 --set-train batch_size=32

DDP 语义：`batch_size` 是**每卡**的，等效全局 batch = batch_size ×
accum_steps × nproc；日志/检查点只由 rank 0 产出；单机直接 torchrun，
多机另配 `--rdzv`。单卡退回 `python scripts/train/run_unified_pretrain.py ...`
（同一入口自动退化成单进程）。DDP+bf16 双轨均实测：轨道 A 2 卡 torchrun
20 步 + 终态评估通过；轨道 B `scripts/train/smoke_goten_ddp.py`（torchrun
2 卡）11 项全绿（梯度同步逐位一致）。

pairs 模式自动生效的协议：纯 RDKit 输入课程（label_prob=mid_prob=0，§7.3）、
standardizer 直接从 `targets.npy` 拟合（gap 已统一 meV）、basin 标签监督 +
tau_err 逐成分诊断。模型/训练/损失配置读自 `--backbone-run`（仓库内置
`configs/backbone_12L_d768` = 生产骨干 12L/d768 配置）；`--backbone-ema none`
为冷启动；要热启动就给骨干 ema 权重路径（缺键校验只允许修正头）。

显存账（实测）：354M 参数 ≈ **7.2GB 恒定**（参数+梯度+Adam+EMA）+ 激活随
batch/分子大小增长。A100-40GB 实测 PCQ pairs 全流水 batch 32 bf16 **峰值
35.5GiB**（吞吐 13 mol/s）——40GB 卡就按 batch 32，不要再大；QM9 小分子可
略宽。24GB 卡建议 batch ≤16 + `--set-model gradient_checkpointing=true`；
`--detach-inter-rounds` 只作显存兜底（砍跨轮梯度，§6.5，生产不建议）。

### 全量实验矩阵（建议顺序）

| 编号 | 实验 | 配置要点 | 判读 |
| --- | --- | --- | --- |
| E0 | T0 基线（无修正臂） | `--rounds 0`，同数据同预算 | gap MAE 基线；无 tau_err |
| E1 | 主实验 Track A | 默认即可：basin 头 R=3、geom 1.0→0.2 退火、Gumbel 1.0→0.5 | tau_err 逐成分显著低于 E0 输入、gap MAE 不劣于 E0 |
| E2a | 头类型消融 | `--refine-head-type cont` | basin 盆地头 vs 连续 Δτ 回归 |
| E2b | 轮数消融 | `--rounds 1` / `--rounds 5` | 轮数-收益曲线（δ 长尾靠多轮吸收） |
| E2c | 防撞消融 | `--w-clash 0` | 防线②必要性（看中间轮 clash 率） |
| E3 | Track B 对照 | `vendor/gotennet` 路线（需 torch_geometric；GotenTrack 训练器待补） | 双轨几何一致性 |
| E4 | 跨数据集迁移 | QM9 cache 训练 → PCQ/M3D cache 评估（同协议 loader） | 几何标签跨域迁移性 |

评估协议（v4.4）：tau_err_deg 按 ①/②③/④ 分成分记账（trainer 内建），
性质报 gap MAE（meV）。

注：QM9+PCQ+M3D 同训混合当前未接线（单 cache/run）；需要时做 ConcatDataset
小改造，或按 PCQ → M3D 顺序课程。

---

## 分类索引

### `demol/` —— 核心包（20 模块）

| 模块 | 架构文档对应 | 用途 |
| --- | --- | --- |
| `model.py` / `encoding.py` / `losses.py` | §6.2 | DeMol 双图骨干、结构编码（Φ）、四损失 |
| `chem.py` / `features.py` / `configs.py` | §6.2 | 共价半径成键（Algorithm 1）、SPD/线图、特征词表、配置 |
| `corrector.py` | §2.2 / §6.4 | 可微手术（apply_corrections / tau_add / zero-init 头） |
| `coupled.py` | §6.5 | 在线特征重算、Kabsch、几何损失、课程组件 |
| `unified.py` / `refine.py` | §6.1 / §6.4 | 一体化闭环轮循环、修正头（方向×幅度头的载体） |
| `taunet.py` | §6.4 | 离散分类头 / 轨道头 / 双图键网零件（TauNet 遗产零件库） |
| `pcq.py` / `qm9.py` / `pcqpair.py` / `data.py` | §七 | 数据集管线（PCQ / QM9 / RDKit↔DFT 配对） |
| `trainer.py` / `lora.py` / `hubio.py` / `benchmarks.py` | §九 / §十 | 训练循环、LoRA 判决、权重上下行、论文参考数字 |

### `scripts/data/` —— 阶段 0 数据构建（15）

手术计划与面计划：`build_surgery_plans.py`、`build_plane_plans.py`；
RDKit↔DFT 配对：`build_pair_jsonl.py`；
三数据集预处理：`preprocess_pcq.py` / `preprocess_qm9.py` / `preprocess_m3d.py`；
格式与抽取：`sdf_to_xyz.py`、`dump_pcq_sdf_smiles.py`、`extract_pcq_subset_sdf.py`；
16 构象生成（16 选 1 输入协议）：`gen_pcq_valid_conformers.py`、`gen_pcq_valid_multiconf.py`；
holdout 清单：`make_holdout_list.py`；
坐标映射（阶段 0b「同构对齐含自同构消歧」，§5.2）：`map_pair_conformers.py`
（SMILES→ETKDG×N+MMFF 选优 ↔ DFT 几何，VF2 全等价映射枚举 + argmin Σwrap180(Δτ)²
消歧，输出映射后的配对坐标与几何差异统计；支持 PCQ jsonl 与 M3D parquet）；
训练样本（阶段 0b 主产物，§五/§7.3/§5.2）：`build_training_pairs.py`——
输入=映射后 RDKit 全原子坐标+键表，标签=逐面角 DFT 的 τ(cos,sin)/Δτ/盆地
类别+δ_true（①②③④ 全成分，geomhead 词表）+gap，附手术子树、§2.2 深度、
拓扑执行序；geomhead 词表经 AST 静态解析获取，数据 worker 不依赖 torch；
PCQ 标签规范化：`canonize_labels.py`（标签 csv -> RDKit canon 键预计算，
全量 join 的前置一次性步骤）。

### `runs/` —— 服务器全量链（tmux）

`run_all_pairs.sh`（PCQ 优先 -> M3D，28 workers）及分段脚本
`run_pcq_pairs.sh` / `run_m3d_pairs.sh`；日志 `runs/all_pairs.log`。

### `scripts/train/` —— 训练入口（7）

主臂：`run_unified_pretrain.py`（一体化闭环预训练）；
对照臂 / 骨干：`run_pretrain.py`；公共件：`run_common.py`；
LoRA 判决：`run_pcq_finetune.py`；
冒烟：`smoke_test.py`（骨干出厂）、`smoke_unified.py`（闭环）、`ddp_smoke.py`（多卡）。

### `scripts/eval/` —— 评测与几何分析（17）

出厂验证：`verify_corrector.py`（5 项）、`torsion_surgery.py`（numpy 参考实现）；
官方口径评测：`eval_pcq_zeroshot.py`（对照臂）、`eval_pcq_zeroshot_unified.py`（主臂）、
`eval_pcq_lora.py`（LoRA 判决）；
几何门逐成分记账（§十）：`conf_decompose.py`、`conf_compare.py`、`analyze_geom_diff.py`；
面枚举与褶皱标签（§五）：`plane_census.py`、`plane_audit.py`、`ring_pucker_pattern.py`、
`virtual_ring_rotate.py`；
先验门（§十）：`basin_predict.py`；
16 选 1 输入协议（§7.3）：`validate_mmff_selection.py`、`probe_bestofk.py`、
`conformer_plane_select.py`、`conformer_plane_select2.py`。

### `docs/` —— 设计文档

`全量几何修正架构.md`（v4.1：几何对象定义 + 双轨大模型 + 方向×幅度修正头 +
数据集利用与纯 RDKit 课程 + 预注册判死条件）。

## 未复制清单（及原因）

- `demol/torsion.py` / `torsion2.py`：TorsionGNN v1/v2（连续 Δτ 回归路线，已证伪）
- `run_coupled_pretrain.py` / `smoke_corrector_coupled.py` / `smoke_coupled_trainer.py` /
  `eval_pcq_zeroshot_coupled.py`：耦合修正器路线（双模块拓扑，已证伪）
- `run_taunet.py` / `smoke_taunet.py` / `eval_taunet_pcq.py`：TauNet 本体训练/评测
  （探针路线已收口；零件经 `demol/taunet.py` 复用）
- `h_orient_stat.py` / `geom_dose_response.py` / `analyze_tax_strat.py`：
  一次性诊断（结论已定稿：H 取向不修 / 剂量-反应 / 税分层）
- 其余 `Chem-dbscan/demol_qm9/scripts/` 下的 mix55/mix82/cache 合并/嵌入抽取等
  旧路线数据脚本：不属于本架构思路
