# chem-fix

> 全量一体化几何修正项目的工作区。设计文档：`docs/全量几何修正架构.md`（v4.1）。
> 代码来源：`Chem-dbscan/demol_qm9` 中**在该架构思路下可复用**的部分；
> 已证伪路线（TorsionGNN v1/v2、耦合修正器、TauNet 本体）与一次性诊断脚本未复制。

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

### `scripts/data/` —— 阶段 0 数据构建（14）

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
拓扑执行序；geomhead 词表经 AST 静态解析获取，数据 worker 不依赖 torch。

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
