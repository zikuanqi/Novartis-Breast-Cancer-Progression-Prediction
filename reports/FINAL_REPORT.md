# Novartis Breast Cancer Progression Prediction — 项目最终报告

日期：2026-12-20（Asia/Shanghai）  
项目目录：`D:\kaggle\novartis-breastcancer`  
竞赛：[novartis-breastcancer](https://www.kaggle.com/competitions/novartis-breastcancer)  
账号：`zikuanqi`（显示 Team：Zikuan Qi）

> **2026-12-21 最新状态（优先于下文早期描述）**：额度重置后又完成 3 次实际提交。完整候选 v4=`60218360`、v6=`60218699` 均为 **0.71**；v5 探针=`60218517` 为 **0.63**，给出 `C_trial(kaliden_wide)≈0.76`（v2 探针给 v1 trial≈0.74）。四个完整候选 v1/v3/v4/v6 公榜全为 0.71；当前 Notebook/权重是 **v6（registry=CV 最优四成员，trial=100% kaliden_wide）**。2026-12-21 的配额已用尽。详细见第 10 节与 `reports/EXPERIMENTS.md` 第 I 节。

---

## 1. 一句话结论

在只有真实世界登记研究（`STUDYTYPE=2`）有标签、临床试验（`STUDYTYPE=1`）完全无标签且占最终成绩一半的约束下，我建立了可复现的特征/验证/调参流程，筛选并验证了一个跨特征空间的生存排序集成。**最终 3×5 折 registry OOF C-index = 0.65869 ± 0.00365**，比最强单模型（公开强基线的 Cao 155 特征 pairwise kernel）提高 **+0.00452**，3 个重复上全部提升。提交 3 次后，**两次完整候选的公开 LB 均为 0.71**；据公开探针推断，登记组约 0.68、试验组约 0.74。当前公开榜最高显示 0.72（仅 2 队），0.71 共 582 队（1,974 队快照）；本账号显示第 141 名（同分时主要由 tie-break 决定）。

> 这是竞赛研究，不是临床预测工具。没有证据声称已经找到数学意义上全局最优；在 daily quota 与无 trial 标签的客观限制下，本报告给出的是可验证、可复现且风险可控的当前最优方案。

---

## 2. 最终提交（已在 Kaggle 实际提交并核对）

| 提交 ref | Notebook 版本 | 内容 | Public LB | 用途 |
|---:|---:|---|---:|---|
| **60149145** | `novartis-breastcancer-final` v1 | 两个研究类型均用 3×5 CV 选出的四成员混合 | **0.71** | 完整候选，最终保留 |
| 60149465 | v2（诊断探针） | 试验组用 v1；登记组全部置常数 0.5 | 0.62 | 只用于拆解两个半区，不应作为最终候选 |
| **60149727** | `novartis-breastcancer-final` v3 | 登记组沿用 v1；试验组改成 Cao probit 风格六家族集成 | **0.71** | 完整候选，最终保留 |

- 当天 3 次提交额度已用完（`Submissions today: 3`，`Lifetime: 3`）。
- `v2` 的探针原理：该组所有患者预测值相同 ⇒ 组内所有可比较对分数相等 ⇒ 该组 C-index 恰为 0.5。故 `LB = 0.5*C_trial + 0.5*0.5 = 0.25 + 0.5*C_trial`。
  - v2 显示 0.62 ⇒ `C_trial ≈ 2*0.62 - 0.5 = 0.74`（考虑两位小数四舍五入，约 0.73–0.75）。
  - v1 显示 0.71 ⇒ 结合上式，v1 的登记组 C 大约 0.68（区间约 0.66–0.70）。这是一个有噪声、按两位小数显示的估计，不等同于精确值。
- 规则允许每队选择至多 2 个 Final Submissions；未手动选择时由 Kaggle 自动选择（官方 rules 原文：*Final Submission is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user*）。当前 Kaggle MCP 查询 `group=Selected` 为空，说明尚未手动选；公开分最高两个完整候选是 v1、v3（探针 0.62 不会进入前二），故它们就是自动候选。**若 Kaggle 前端将来允许手动选，请确认勾选 ref 60149145 和 60149727，而不要选 60149465。**
- 提交记录原文：[kaggle/submissions/submissions_final.json](../kaggle/submissions/submissions_final.json)、[submit_v1.log](../kaggle/submissions/submit_v1.log)、[submit_v2_trial_probe.log](../kaggle/submissions/submit_v2_trial_probe.log)、[submit_v3.log](../kaggle/submissions/submit_v3.log)。
- 公开榜快照（2026-12-20 05:41 UTC）：[reports/public_leaderboard_2026-12-20T0541Z.csv](public_leaderboard_2026-12-20T0541Z.csv)。快照共 1,974 队：0.72 有 2 队，0.71 有 582 队；本项目 `Score=0.71, Rank=141`。

### 为什么 v1 与 v3 都保留

v3 的 registry 部分与 v1 完全一致，只把 trial 配方从“v1 四成员混合”换成了公开竞赛中已有 LB 强证据的 Cao probit 风格集成。v3 的 Public LB 仍为 0.71，这符合两位小数舍入下“有提升但不足 0.01”或“两版实际分差在噪声内”的情况；由于 trial 没有本地标签，无法仅凭同一次公榜四舍五入定论。保留 v1（纯 CV 驱动、两半区一致）与 v3（trial 外部证据更强）两份 0.71，比只保留一份更稳健。它们共享同一 registry 核心，相关性高但并不相同。

---

## 3. 官方规则与数据

官方页面原文保存在 [reports/official_pages/](../reports/official_pages/)；要点：

- **任务**：对 Day-99 landmark 风险集的患者排序，预测值越大代表预期越早进展。
- **指标**：`0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2)`，组内为 Harrell's C-index；与 `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` 等价：
  - 事件较早者应得到更高风险；同一天的 event 与 censored 构成可比较对；同一天的两个事件不比较；同分预测计 0.5。
- **训练**：1,146 名登记研究患者，606 个进展事件，540 个右删失；没有试验标签；`STUDYTYPE` 全为 2。
- **测试**：本地可见文件只有 6 名合成占位患者（3 trial + 3 registry）；正式 rerun 时替换为约 920 名隐藏患者（约 346 trial、574 registry）。所有最终代码都动态读取 `test.csv`/`test/*.csv`，不硬编码行数或患者 ID。
- **Code Competition**：需要通过 Kaggle Notebook 提交；CPU Notebook ≤ 9 小时、离线、允许公开外部数据/预训练模型、输出文件必须为 `submission.csv`。
- **数据表**：主表（292 个特征）+ 8 张表：`VS`（生命体征）、`ECOG`、`ECG`、`QS1`、`QS2`（生活质量）、`PriorMED`、`PriorRAD`、`PriorSUR`。时间字段均 ≤ Day 99。
- **域偏移**：train 中 58 列几乎恒常（56 个 `CMATC_*` + `THERAPY5` + `STUDYTYPE`）；它们只在 trial 中激活。`QRSINTERV` 与 `PRINTERV` 在 trial 中始终缺失。因此显式依赖这些列的模型/缺失指示器在 trial 上可能失真。

本地数据探索结果（详见 [reports/EXPERIMENTS.md](EXPERIMENTS.md) 及 artifacts）：

- `PROGRESS=1` 606 人、平均进展/随访时间 650 天；`PROGRESS=0` 540 人、平均 1227 天；有 306 个相同日的截尾/事件时间，故 tie 处理必须精确。
- 许多列缺失率很高（204 列有缺失、99 列缺失 >50%），且缺失本身可以编码“没有记录该事件”。若 trial 系统性地记录更完整，缺失标志会变成域伪信号；最终模型不使用缺失指示器。
- 原始宽特征直接入模（~0.61–0.62）远弱于认真做临床特征工程的 Cao 155 列（~0.65）。这是本项目最大的信号来源。

---

## 4. 验证方法（为什么信任这个 CV）

1. **独立实现 C-index**：`src/metrics.py` 的 Harrell C 与逐对暴力枚举、`lifelines` 在不规则时间、同分时间、同分预测、event/censored tie 上误差 <1e-12；分层版本按 `STUDYTYPE` 分别算再平均。
2. **重复分层折**：`make_folds(T,E,k=5,repeats=3,seed=2026)` 按 `event × follow-up time quartile` 分层。先做 1×5 折筛选，候选方案用 3×5 折确认；所有被比较的成员共享完全相同的 fold 索引。
3. **无泄漏预处理**：每个 fold 的 median、1–99% clip、rank-Gauss 分位映射、SplineTransformer、缺失填补等都只在训练部分 `fit`，验证部分只 `transform`。
4. **OOF 分数归一**：每个模型在每个验证 fold 内转成 probit-normal rank（在大样本下等价于保序的标准化秩），再拼接回所有患者；这样不会因不同 fold 的模型尺度差异破坏 pooled C。最终 blend 的 CV 也完全按同样方式计算。
5. **避免只展示最好的一次切分**：最终选权重主要看 3 个 repeats 的均值与逐 repeat 提升，且只在小型预设网格/结构上比较；没有对 3 个 repeat 做上千次无约束优化。bootstrap（患者级）给出排序不确定性的量级。

限制：在 1,146 人上做了很多探索，所有调参都“看过”这批标签；CV 数值可能略偏乐观。3 次 repeat 的标准差约 0.0037，因此 <0.004 的差异不应视为稳定差异。trial 半区没有任何本地标签，本地 CV 完全不能验证它。

---

## 5. 特征与模型迭代

### 5.1 特征视图

| 视图 | 列数 | 代表性模型（3 或 1×5 OOF） | 结论 |
|---|---:|---:|---|
| **Cao COMPACT_V3**（领域稳定生物/临床特征） | 155 | PairwiseKernel gap **0.654**（3×5）；Cox ridge 0.651；CatBoost AFT 0.647 | 最终核心；涵盖 prior therapy 时间线、肝/脑/内脏转移交互、年龄/分级/受体、体重与 ECOG/QoL/ECG 轨迹等 |
| Cao 全部工程特征 | 405 | 最好 Cox ridge 约 0.639（1×5） | 弱特征多，线性模型过拟合；未用 |
| Wide CORE（宽临床、去 schedule/sparse） | 210 | Cox ridge 0.620（1×5） | 可用但弱于 Cao 155 |
| Wide NOSCHED / 全宽 | 337 / 348 | 约 0.612–0.617 | 不做 |
| Cao155 + Wide 全部 | 492 | 最好约 0.643（1×5） | 盲目拼两套特征反而变差 |
| Cao155 + 少量额外 prior/纵向特征 | 159–187 | 0.652–0.653 | 无一致提升，不做 |
| **PJW 紧凑临床特征**（K2, 40 列 / +MEAS 54 列） | 40 / 54 | IPCW 多时间点 CatBoost hz_clin **0.650**（3×5） | 与 Cao 特征空间不完全相关（Spearman≈0.83），用于互补 |

额外工程包括：
- `m_*`/`r_*`/`s_*` 的 prior therapy 时效、短期/长期 recency、治疗中断原因、进展/疗效、先前的治疗线数、放疗/手术近因；
- `e_ECOG_*`：基线/最差/末次/变化/是否恶化；
- 纵向生理与 PRO：体重百分比变化、血压、心率、ECG QTcF、EORTC QLQ-C30/BR23 评分（正确方向）；
- 显式交互：肝转移 × 分级/PR/ECOG/近期治疗，肝肾/脑转移计数，并发症/合并用药总数。

### 5.2 模型搜索的主要结论

- **成对核排序器**是本任务最强单一族：相比成对 logistic 的 L2 网格（0.004–0.06），最优在 `l2≈0.012–0.035`、`c_poly≈0.12–0.30`；`c_poly` 增至 1.2 掉到 0.6526。gap weighting（`alpha=0.35`）在 3×5 上略胜普通 poly2（0.65417 vs 0.65375）。
- **Cao155 Cox ridge** 0.651（3×5，l2=1.5）是很稳的线性基线；l2 过小过拟合、过大欠拟合。
- **Cao155 Pairwise squared-loss**（图拉普拉斯式 margin-1，l2=20）0.6536；与 logistic kernel 高度相关，单用不提高 blend。
- **Cao155 CatBoost AFT** 单尺度 0.6463，MultiScale 4 seeds 0.6473；加入最终 registry blend 权重 0.05，提供不同损失族的小幅增益。
- **PJW IPCW 多时间点分类器**：7 个时间点（180–1100 天）CatBoost、3 seeds rank bag，只用 40 个临床特征就到达 0.6502，而且 3 个 repeat 极稳定（SD 0.00043）；加 14 个测量特征（hz_meas）0.6482，进一步增加多样性。
- **Cao all 405、CatBoost Cox、XGBoost Cox、Extreme/ExtraTrees、CureWeibull 等**或较弱，或与现有成员高相关，未进入最终 blend。
- 最终 blend 的重要发现：同空间模型之间 OOF Spearman 相关常 0.98–1.0，互加无益；跨特征空间（Cao 155 ↔ PJW 40）相关仅约 0.83，因此 `Cao kernel + PJW horizon` 的补益最大。

### 5.3 最终 Registry 混合（v1 与 v3 共用）

```
0.50 × cao_kernel_gap     (Cao155, PairwiseKernel poly2+gap, l2=.015, c=.30, alpha=.35)
0.35 × pjw_hz_clin        (PJW40, 7-horizon IPCW CatBoost, seeds 0/1/2)
0.10 × pjw_hz_meas        (PJW54, 同上，加生命体征/ECG/QoL 均值)
0.05 × cao_cataft_ms      (Cao155, 4-seed multi-scale CatBoost AFT)
```

- 3×5 repeat C：**0.659593 → 0.654674 → 0.661816**，均值 **0.658694**，SD 0.003654；平均 OOF 0.659671。
- 相对最强单模型 `cao_kernel_gap` 平均 +0.004525，**3/3 个 repeat 均提升**（+0.00420、+0.00585、+0.00353）。
- 患者级 bootstrap 500 次的平均 OOF C 95% 区间：[0.63685, 0.68297]；这是单次有限样本度量的区间，不是模型间差异的置信区间。
- 同时尝试过把更多模型（coxridge、sqcao、pjw_sq、pjw_cataft、pjw_coxridge）等权加入：3-repeat 均值回落（0.6569–0.6580），说明在有限标签下简单、互补的四成员混合更好。
- 最终全量拟合将重复次数/种子数扩大：`MultiScaleCatAFT` 从 4 seeds 提升到 12 seeds；`MultiHorizonRisk` 从 3 seeds 提升到 5 seeds；确定性的 kernel/Cox 成员不变。全量预测在每个 `STUDYTYPE` 内各成员先转 probit-normal rank，再加权、再在该组内转 `rank01`，因此两个半区互不影响。

### 5.4 v3 的 Trial 半区

v3 不改动 registry 权重，只把 trial 半区改为公开 LB 有证据的 Cao probit 风格六家族集成：

| 成员（全部 Cao155） | 权重 |
|---|---:|
| Pairwise poly2 kernel | 0.26 |
| GapPoly2 kernel | 0.16 |
| Spline pairwise | 0.10 |
| Pairwise ElasticNet | 0.08 |
| Cox ridge | 0.10 |
| MultiScale CatBoost AFT | 0.30 |

v1 的 trial 探针推断 C≈0.74。公开 caoyupeng probit 配方的整体 LB 0.71、且公开讨论显示其 trial 半区约 0.76；因此 v3 希望用已证的 trial 模型托底。但 v3 的公榜仍显示 0.71（可能是提升被两位小数舍入、或 public trial 子集噪声），无法从现有信息断言 v3 的 trial C。最终提交保留 v1 与 v3 两者。

---

## 6. 实际 Kaggle 运行与复现

### 最终 Notebook

- 自包含、离线、CPU-only、无外部数据集/模型/网络依赖。
- 输出：`/kaggle/working/submission.csv`，含 `USUBJID,prediction` 两列；ID 与 `test.csv`/`sample_submission.csv` 严格对齐；预测有限且在 (0,1]。
- 实际运行：
  - v1：Kaggle 完成耗时约 42 秒（CPU）。
  - v3：Kaggle 完成耗时约 65 秒（完整拟合 8 个成员，包括 12-seed CatBoost AFT、5-seed×7-horizon 两个 CatBoost 集成等）。
- 本地完整拟合 v3：139.8 秒（20 逻辑核 CPU），输出 6 行占位测试预测通过格式校验。
- 已在 Kaggle 执行烟雾测试，确认官方环境：Python 3.13.18、numpy 2.1.3、pandas 2.3.3、scipy 1.16.3、scikit-learn 1.6.1、CatBoost 1.2.10、XGBoost 3.4.1；竞赛数据 mount 在 `/kaggle/input/competitions/novartis-breastcancer`；`/kaggle/working` 可写。
- Kaggle 运行日志：[kaggle/submissions/v3_kernel_logs.txt](../kaggle/submissions/v3_kernel_logs.txt)；v1 输出副本与日志：[kaggle/novartis-breastcancer-final/output_v1](../kaggle/novartis-breastcancer-final/output_v1)。

### 关键文件

| 文件 | 说明 |
|---|---|
| [src/cao_probit_v1.py](../src/cao_probit_v1.py) | 归属公开作者 Cao 的 155 特征构建、rank-Gauss、Pairwise/Probit 基线（保留参考实现） |
| [src/pjw_features.py](../src/pjw_features.py), [src/pjw_k1.py](../src/pjw_k1.py) | 40/54 列紧凑临床特征与 IPCW horizon 模型特征（归属 goodpjw2008 等） |
| [src/model_zoo.py](../src/model_zoo.py) | 独立实现的成对核 logistic、成对平方损失、XGB Cox/AFT、CatBoost AFT/Cox、Efron Cox、CureWeibull 等 |
| [src/horizon_models.py](../src/horizon_models.py) | IPCW 多时间点 CatBoost（独立实现/重写） |
| [src/final_ensemble.py](../src/final_ensemble.py) | 按研究类型独立权重的最终集成推理器 |
| [scripts/run_cv3.py](../scripts/run_cv3.py) | 3×5 折确认验证入口 |
| [scripts/build_kaggle_notebook.py](../scripts/build_kaggle_notebook.py) | 生成最终 Kaggle Notebook 与 metadata |
| [scripts/make_probe_notebook.py](../scripts/make_probe_notebook.py) | 生成半区探针 Notebook |
| [scripts/analyze_results.py](../scripts/analyze_results.py) | 汇总 CV、检查最终权重与 bootstrap |
| [artifacts/final_weights.json](../artifacts/final_weights.json) | v3 按研究类型的最终权重 |
| [artifacts/final_weights_v1.json](../artifacts/final_weights_v1.json) | v1 全研究统一权重 |
| [artifacts/final_cv_summary.json](../artifacts/final_cv_summary.json) | registry blend 的 3×5 C 与 bootstrap |
| [artifacts/experiment_results.json](../artifacts/experiment_results.json) | 所有实验的逐折/逐 repeat 分数 |
| [kaggle/novartis-breastcancer-final/submission.ipynb](../kaggle/novartis-breastcancer-final/submission.ipynb) | 最终提交 Notebook（当前内容为 v3；v1 保存在 output 与 v1 权重记录中） |
| [references/ATTRIBUTION.md](../references/ATTRIBUTION.md) | 公开参考与许可归属 |

### 复现步骤

```powershell
$root = 'D:\kaggle\novartis-breastcancer'
$py = "$root\.venv\Scripts\python.exe"
Set-Location $root

# 1) 数据（已有 data/raw；需要重下时）
kaggle competitions download -c novartis-breastcancer -p data\raw
Expand-Archive data\raw\novartis-breastcancer.zip -DestinationPath data\raw -Force

# 2) 复算 C 契约自检
& $py -c "import sys; sys.path.insert(0,'src'); ..."   # 详见 scripts/ 与 metrics.py

# 3) 用 3×5 折产出各成员 OOF 缓存（耗时较长，可分批；已有 artifacts/oof/cv3_*.npz）
& $py scripts\run_cv3.py all

# 4) 汇总并检查最终权重（先确认 artifacts\final_weights.json）
& $py scripts\analyze_results.py
& $py scripts\run_final_local.py
& $py scripts\check_submission.py artifacts\final_submission_local.csv

# 5) 生成并上传最终 Notebook（当前生成 v3 按研究类型权重）
& $py scripts\build_kaggle_notebook.py
kaggle kernels push -p kaggle\novartis-breastcancer-final
kaggle kernels status zikuanqi/novartis-breastcancer-final
# 实际提交（日期变更后 quota 重置；用 -k 与 -v 指定版本）
kaggle competitions submit -c novartis-breastcancer `
  -k zikuanqi/novartis-breastcancer-final -v 3 -f submission.csv `
  -m "v3: study-specific blend" --wait
```

注意：`run_cv3.py` 的 `cv3` 缓存已保存在 `artifacts/oof/`；要重新计算时请先清理同名 `.npz`，或修改名称以保留原始结果。`scripts/evaluate.py` 的缓存与结果文件在 `artifacts/`。

---

## 7. 已验证的事实、无法验证的假设与后续

### 已验证

- C-index 定义、分层平均与官方描述完全一致；本地与 `lifelines` 对齐。
- 3×5 折 registry OOF：最终 registry blend 0.65869±0.00365，优于最强单模型 0.65417，3/3 repeats 提升；特征视图、模型权重、调参结论均有逐折记录。
- 实际 Kaggle Notebook 离线运行成功；v1/v3 public LB 均 0.71；v2 探针 0.62；当天 quota 3/3；官方提交记录存在且状态 COMPLETE。
- 公开榜快照：0.71 档与最高 0.72 只差 0.01；前 2 队 0.72，582 队 0.71（同分严重）。

### 无法验证/应谨慎的

- trial 半区没有标签；v2 探针只有 0.74±0.01 且是 public 35% 子集，不能精确外推 private 65%。
- Public LB 只有 35% 测试、显示两位小数；0.71 与 0.72 之间的差距可能小于抽样噪声，公开排名不等于 private 名次。
- CV 经过多轮特征/模型探索，存在选择偏差；0.659 不能保证在 private 同样复现。
- v3 的公榜分数与 v1 相同，不能断言 trial 改进真实存在；只能说其配方在公开证据上更有依据且没有带来显示分数的下降。
- 我们未手动选择 Final Submissions（Kaggle 内部网页需要浏览器会话；API token 仅供官方 API 使用）。按规则默认自动选择最高 public 的两个完整提交；已在报告中明确建议保留 v1 与 v3、排除探针 v2。

### 如果继续优化的优先顺序

1. 等次日 quota 重置后，仅在有明确假设时新增提交：对 v3 的 trial 半区做纯 trial 探针（registry 常数）测其是否 > v1 的 ~0.74；若确实更高，则可确认 v3 的价值。
2. 把 v3 的 trial 集成替换/混合公开 LB 强的宽临床 V4 或 Kaliden 配方时，务必保持 registry 权重不变、差量只影响一半，避免公榜噪声驱动全局改动。
3. 用新的 fold seeds（如 2029–2031）做完全 held-out 的重复 CV，验证四成员权重是否仍优于单模型；避免再在当前 3 个 repeat 上拟合权重。
4. 继续提高 trial 泛化：半监督/协变量漂移加权、test-within-study quantile normalization 等可作为新假设，但先在小规模公开探针或严格压力测试上验证，不能直接承诺。

---

## 8. 参考与归属

本项目的实现大量基于该竞赛公开分享的知识；归属列表和许可说明见 [references/ATTRIBUTION.md](../references/ATTRIBUTION.md)。最重要来源：

- [caoyupeng — Novartis BC V1 Probit Ensemble](https://www.kaggle.com/code/caoyupeng/novartis-bc-v1-probit-ensemble)（Cao155 特征、rank-Gauss、Pairwise/Probit 思路；本项目复算并保留原实现）
- [prvsiyan — Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)（特征分组、集成、单研究类型探针）
- [kalidenaiarys — Clinical Cox + Domain Ranks](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks)（宽临床特征分组与域稳定建模）
- [goodpjw2008 — Two-Study Survival Blend](https://www.kaggle.com/code/goodpjw2008/novartis-bc-two-study-survival-blend-lb-0-71)（PJW40/54 紧凑临床特征、IPCW horizon 成员、per-study 混合）
- [shinyanagai123 — Half Cox, Half Trees](https://www.kaggle.com/code/shinyanagai123/half-cox-half-trees-a-rank-blended-ensemble)（Efron percentile Cox 与 CureWeibull 思路）
- [dulnithliyanage — Ranking patients with 35 features](https://www.kaggle.com/code/dulnithliyanage/novartis-ranking-patients-with-35-features)（pairwise squared-loss 思路）
- 以及 [reports/EXPERIMENTS.md](EXPERIMENTS.md) 中提及的公开 EDA/讨论。所有模型重新在官方训练集上拟合；未使用任何外部患者标签或泄漏数据。

---

*报告完成时间：2026-12-20 13:40 Asia/Shanghai；由项目自动化脚本与人工审查共同生成。*

---

## 9. 第二轮继续优化（2026-12-20 14:00–14:20 CST）

应“继续优化，不要暂停”，首轮报告之后继续做了以下工作；原有实际提交与 0.71 Public LB 记录不变。

### 9.1 Fresh-seed 验证

- 新预注册 3 个 split seeds（2029–2031），不重新调权重，重跑 registry 四成员混合的 3×5 折：
  - 分数：`0.655415 / 0.654204 / 0.659343`，均值 **0.656321**；
  - 最强单成员 `cao_kernel_gap` 同 seeds 均值 0.651700；逐 repeat 增益 +0.004206 / +0.003393 / +0.006263，3/3 提升；
  - 6 repeats 合计（2026–2031）最终混合均值 **0.657508 ± 0.003150**，单成员 0.652935，提升 **+0.004573，6/6 提升**。
- 这降低了“权重只拟合前三个 repeats”的担忧。详见 `reports/EXPERIMENTS.md` 第 H 节与 `artifacts/fresh_seed_validation.json`。

### 9.2 再次筛查（均未超过现有 registry blend）

- Fold 内单变量 top-K Cox：最好 ~0.646，低于全 155 特征 Cox 0.6534。
- Cao155 + PJW40 合并特征：Cox 0.6536、CatBoost AFT 0.6490，无增益；horizon 0.6431，低于 PJW40 的 0.6502。
- Horizon 多种变体（H5/H9、d2/d3/d5、rsm、XGB/LGBM/ET horizon）：与 hz_clin OOF 相关 0.985–0.992，最高综合增益 <0.001；不增加复杂度。
- Kaliden wide 公开 panel 的 registry CV 仅 0.61989；混入已调好的 registry 混合连 3% 都下降，故仅作 trial 候选。
- scikit-survival RSF 0.6334，其余模型筛选提前停止；不纳入。

### 9.3 新候选 v4（已运行，未提交）

- **Registry**: 仍为 v1 四成员 `0.50/0.35/0.10/0.05`。
- **Trial**: `0.65 × Cao 六家族 (0.26/0.16/0.10/0.08/0.10/0.30) + 0.35 × kaliden_wide`。后者是 goodpjw 的 Kaliden wide clinical panel 移植（`src/wide_public.py`，Apache-2.0 归属见 references）；公开探针显示该 wide panel 的 trial 约 0.76。选择 0.65/0.35 也是公开 mix 中 probit/wide 的相近比例，用来降低纯 CAO 在 trial 上的单点风险。
- 本地全量拟合 v4 用时 192.7 s并通过格式检查（`artifacts/final_local_fit_v4.log`）。
- v4 Notebook 已通过 `kaggle kernels push` 推送为 **version 4** 并完整运行成功（69 s，输出 6 行 `submission.csv`）；日志 `kaggle/submissions/v4_kernel_logs.txt`。它**尚未提交**，因为 2026-12-20 的 3 次额度已用完（剩余 0）。目前实际有效 Final 候选仍是 v1/v3（ref 60149145 / 60149727）。
- 本地 `artifacts/final_weights.json` 与 `kaggle/novartis-breastcancer-final/submission.ipynb` 已更新为 v4 候选；已提交的 v1/v3 权重分别保存在 `final_weights_v1.json` / `final_weights_v3.json`。
- 额度重置后的第一动作：提交 kernel version 4（不要覆盖掉 v1/v3 的高分），比较其公开分；若相同，可做 trial-only 探针判断 `kaliden_wide` hedge 是否提高 trial。无论结果如何，v4 都不应损坏已提交的 0.71 完整候选。

最终公开状态未变：**0.71，3 次提交已用完，v1 与 v3 为两个 0.71 完整候选**。继续提交需要等待 Kaggle 新一天的额度；离线优化与 v4 已准备就绪。

---

## 10. 2026-12-21 额度恢复后的实际提交与结论

### 10.1 实际提交总账（截至 2026-12-21 20:21 CST）

| 提交 ref | kernel ver | 配置 | Public LB |
|---:|---:|---|---:|
| 60149145 | v1 | registry/trial 同用 CV 四成员混合 | **0.71** |
| 60149465 | v2（探针） | trial=v1，registry=0.5 常数 | 0.62 |
| 60149727 | v3 | registry=v1；trial=Cao 六家族 | **0.71** |
| 60218360 | v4 | registry=v1；trial=0.65 Cao 六家族 + 0.35 kaliden_wide | **0.71** |
| 60218517 | v5（探针） | trial=100% kaliden_wide，registry=0.5 常数 | **0.63** |
| 60218699 | v6 | registry=v1；trial=100% kaliden_wide | **0.71** |

- v5：`0.63 = 0.25 + 0.5*C_trial(wide)` ⇒ **C_trial(wide)≈0.76**（两位小数舍入约 0.75–0.77）。
- v2：`0.62` ⇒ **C_trial(v1 混合)≈0.74**（约 0.73–0.75）。
- 由 v1 总公榜 0.71 与 trial≈0.74 给出公开 registry C≈0.68，但这个推断受 v6 约束：若 trial(wide)=0.76 且 v6 总分仍 0.71，则 common registry 的公开 C 必须约 0.66–0.675，说明两位小数舍入下无法精确拆分。更严谨地，两个探针只确定 trial 参数；registry 只能由总分差值粗略估计，区间可能重叠约 0.66–0.68。
- **没有任何 trial 配方把总公榜推过 0.715 的舍入阈值**：Cao 六家族、wide、二者混合以及 v1 混合最终都显示 0.71。公开榜第一名 0.72 的团队数量从 2 增至约 6（1 天变化），符合该指标在公共 35% 子集上的采样噪声规模；不据此断言存在稳定可复现的 0.72 方案。

### 10.2 对 s00u7a “trial≈0.795” 的修正

该笔记用本地 registry CV（0.6247）代替公开 registry 子集 C，从 LB 0.71 解出 trial≈0.795。**这不严谨**：本地 CV 与隐藏公榜 registry 子集的 C 并不相等（我们的 v1/v6 组合方程要求公开 registry C 约 0.66–0.68，而非本地 0.657；不同模型偏差幅度不同）。直接用 v5 trial probe 测得 wide trial≈0.76，低于 0.795。其“按 STUDYTPE 路由、本地排序未必转公榜”的方向与我们的 v4/v6 实验一致，但具体数字不可作为 trial 目标。

### 10.3 继续离线验证与纠错（2026-12-21 晚）

- **MICE 纠错**：单折比较有误（seed2026 fold0 本来就很难，Cox fold0≈0.6049）；完整 1×5 折给出 MICE Cox l2=0.5 的 OOF **0.64502**，低于中位数 Cox 的 0.65339，最终不采用。
- 复算 superduperspacezebra 新笔记的 jackknife pseudo-observation Ridge（Cao155/rankgauss）：mh(a=1000) 0.65150、RMST(a=1000) 0.64918、conditional-KM(a=1000) 0.65308，均不超过 Cao Cox 0.65339；与最终 registry 混合相关高（0.90–0.956），小权重混入也不提升，不采用。
- 仍采用 6 repeats 验证的 registry 四成员混合；trial 侧公认最好实测单配方为 kaliden_wide（0.76）。

### 10.4 当前候选与下一步

- 已提交的完整候选中，**v1**（两半区同用验证集混合）与 **v6**（registry 不变，trial 用实测最强的 wide≈0.76）是最有解释力的两份；v3/v4 提供不同 trial 权衡但在两位小数显示下未能区分。若 Kaggle 自动保留 top-2 同分提交，建议（如可手动）选择 **ref 60149145 与 60218699**。
- 当前 kernel metadata 仍是 `zikuanqi/novartis-breastcancer-final`，本地 `submission.ipynb`/`final_weights.json` 为 v6；v4/v6 日志分别保存在 `kaggle/submissions/v4_kernel_logs.txt` / `v6_kernel_logs.txt`，官方 JSON 对照 `kaggle/submissions/submissions_2026-12-21.json`。
- 当天额度已用尽（3/3）。下个新额度日可尝试的方向：更充分的 trial 多配方主成分（但现有 0.74/0.76 均已被公榜验证）、或针对 registry 真正的新模型类；避免再做纯公榜噪声追逐。

---

## 11. 2026-12-22 额度恢复：v7 registry 简化与 v8 trial 探针

- **v7**（ref **60242482**，kernel version 7）：trial 继续用实测最强的 kaliden_wide；registry 改为 6-repeat OOF 小网格最优的 `0.60 cao_kernel_gap + 0.40 pjw_hz_clin`（OOF 0.65766 vs 四成员 0.65751，差仅 0.00015）。Public LB 仍为 **0.71**。
- **v8**（ref **60243643**，kernel version 8，诊断探针）：trial = `0.70 kaliden_wide + 0.20 pjw_hz_clin + 0.10 pjw_hz_meas`，registry 常数 0.5。Public LB **0.62** ⇒ trial C ≈ **0.74**，**低于** v5 测得的纯 wide 约 **0.76**。结论：PJW horizon 加入 trial 反而降低 trial 排序，不应加入；trial 保持纯 kaliden_wide。
- 今天还剩 1 次额度未用：目前没有比 v6/v7 更有依据的新方案，避免为了消耗额度做公榜噪声追逐。
- 本地最终配置已恢复为推荐的稳定 **v6**（四成员 registry + trial 纯 wide）；同一 Notebook 已再次 push 为 **kernel version 9**（未消耗提交额度、未提交），以保持 kernel 最新版本是完整候选而非探针。`artifacts/final_weights_v7.json` 保留 v7 配置。
- 2026-12-22 官方提交 JSON：[kaggle/submissions/submissions_2026-12-22.json](../kaggle/submissions/submissions_2026-12-22.json)。

**截至 2026-12-22 08:15 CST 的最终公开状态**：8 次实际提交（5 个完整候选 v1/v3/v4/v6/v7 公榜均 0.71；3 个诊断探针 v2=0.62、v5=0.63、v8=0.62）；推荐完整候选 **v1**（ref 60149145）与 **v6**（ref 60218699）。最新排行榜快照见 `reports/public_leaderboard_...` 与 `artifacts/leaderboard3/`；trial 最佳实测仍为 wide≈0.76，registry 六重复 CV 仍为 0.65751±0.00315。

### 11.1 第三笔额度：v10 平衡 trial 集成

- 用最后 1 次额度提交 **v10**（ref **60244490**，kernel version **11**）：registry 保持四成员 CV 混合；trial = 50% kaliden_wide + 50% Cao 六家族（两者单独实测 trial C 均约 0.76；等比缩放 Cao 权重后与 wide 各半）。Public LB 仍为 **0.71**。
- 该等权 trial 集成是此前未测的中间点（v4 是 35/65，v6/v7 是 0/100，v3 是 100/0）；保留其作为最新候选用于降低单模型方差。v6 与 v10 都建议保留，若只能选两份 Final Submissions 则推荐 **v6（60218699）与 v10（60244490）**。
- kernel version 10 是权重字典取错的中间版本（等同 v6，未提交）；正确配置是 version 11（ref 60244490），不要混淆。
- **截至 2026-12-22 08:31 CST 的总账**：9 次实际提交；完整候选 v1/v3/v4/v6/v7/v10 公榜均 **0.71**；探针 v2=0.62、v5=0.63、v8=0.62；registry 6-repeat CV 0.65751±0.00315；trial 实测最佳约 0.76（wide 或 Cao 六家族；horizon 混入降至约 0.74）。当日 3 次额度已全部用完。

---

## 12. 2026-12-23：V13 Peak-072 独立复跑成功，Public LB = 0.72

- 2026-12-22 晚公开 Notebook 首次报告 0.72：`caoyupeng (SpeedSci)/novartis-bc-v13-peak-072`；`areebbb/novartis-what-survives-distribution-shift-0-72` 的 V18 说明其最终预测复现自 V13，并报告 0.72。我们按其 Apache-2.0 源码建立独立 Kaggle 复跑 kernel（附件：竞赛数据 + `leoprovorov/survivalpfn-v01-offline`；GPU/CPU 两版；不改模型/权重/seed）。
- 复跑验证：CPU 版 12.2 分钟、GPU 版 9.6 分钟均 COMPLETE；`KAGGLE=True`、`SurvPFN=True`、无 Traceback。两版 `submission.csv` 逐元素相同，V1 10×5 OOF ensemble 0.65390，离散 hazard 5×5 OOF 0.65233；结果与日志保存在 `artifacts/v13_*`、`kaggle/submissions/v13_*_kernel_logs.txt`。
- **2026-12-23 08:00 UTC 额度恢复后提交 CPU 版 `novartis-peak-072-v13-cpu` version 1；ref = 60299996，Public LB = 0.72（SubmissionStatus.COMPLETE）**。Kaggle 用隐藏测试重新运行了约 20 分钟（08:00:44 创建，08:21 评分完成）；剩余 2 次额度。
- 累计提交 **10 次**；此前 v1/v3/v4/v6/v7/v10 为 0.71，v2/v5/v8 为 0.62/0.63/0.62。**当前最佳候选为 V13（ref 60299996）**；若可手动选择 Final Submissions，请优先选择它，另一份可在 v6（60218699）或 v10（60244490）中选。
- V13 采用了新的 trial/registry 路由模型（Wide Clinical Panel、Cox Trio、Day-100 SurvivalPFN、V1 10×5、离散 hazard、DK 等），其 Public LB 0.72 已在我们账号实证；旧版自有 CV blend（0.65751±0.00315）仍保留为可解释基线。

### 12.1 追加尝试：V13+v10 集成

- 用当日第 2 次额度测试新 kernel `zikuanqi/novartis-v13-plus-v10-ensemble`（先 v10、再原样 V13，最后组内 `0.75*rank(V13)+0.25*rank(v10)`）；ref **60303649**，**Public LB 0.71**，低于纯 V13 的 0.72。结论：旧 v10 与 V13 重叠且会稀释 V13，不采用。
- 截至 2026-12-23 09:02 CST：累计 11 次提交；**最佳仍为 V13 CPU version 1（ref 60299996）Public LB = 0.72**；今日剩 1 次额度；之前 0.71 候选均保留但不再推荐为最终首选。

### 12.2 V13 trial-only 探针与新瓶颈

- 第 3 次额度提交 trial 探针 `novartis-v13-trial-probe` version 2（registry 常数0.5），**ref 60334076，Public LB = 0.63** ⇒ **C_trial(V13)≈0.76**；结合总分 0.72，得 **C_registry(V13)≈0.68**。
- 因此 V13 的 +0.01 总公榜提升来自 registry 半区（0.66→0.68），trial 仍停留在以 wide 为参照的约 0.76；`V13+v10` 集成（0.71）也说明旧 v10 会稀释 V13。下一步应围绕 trial 半区的新信号或比 V13 更强的 registry 模型。
- 公开榜出现 `AgingLab.com` 0.77（17 次提交）；目前没有公开可读 Notebook/讨论说明其方法。其余队伍仍多为 0.72，需谨慎将其视作可能含 public LB 过拟合的结果，不据此宣称 0.77 可复现。
- 2026-12-23 三次额度已用完（Lifetime=12）；下个额度周期需要新的、由试针指导的 trial 模型或 V13 registry 新模型。

### 12.3 2026-12-24：两种 trial 无监督适配探针仍为 0.63

- 08:00 UTC 额度恢复后，先提交 `novartis-v13-trial-knn` v2（ref **60363588**）：V13 trial 排名与无标签 trial 特征的 PCA20 + kNN20 邻居平均按85/15混合；Public LB **0.63**（trial≈0.76），无提升。
- 再提交 `novartis-v13-trial-qnorm` v1（ref **60365343**）：对 hidden trial 把57个连续 wide clinical特征按trial内百分位映射到registry边际分位数分布；Public LB **0.63**，无提升。
- 结论：简单 kNN 平滑和边际分位对齐均不能提升 trial；V13 trial 的 0.76 平台需要更强的方法。累计14次提交（2026-12-24 用2次，剩1次），最佳仍为 V13 ref 60299996 = 0.72。

### 12.4 更强 kNN：0.62，排除该方向

- 用当日第3次额度提交 `novartis-v13-trial-knn-strong` v1（ref **60366887**）：trial 排名改为 0.60*自身 + 0.40*20邻居平均；Public LB **0.62**，trial C≈0.74，低于 baseline 0.76。因此 kNN 平滑从“没有显示提升”变成“明确伤害”，放弃。
- 截至 2026-12-24 10:15 CST 累计15次提交，当日3次已用完；最佳仍为 V13 ref 60299996 = 0.72。公开榜仍为 AgingLab.com 0.79、NTNU_AI_Lab_Yu 0.74，无公开方法。

### 12.5 2026-12-25：公开临床 Cox 后继方案实测 0.71

- 复跑并实际提交 `hanifnoerrofiq/novartis-clinical-cox-comparable-pairs` 的独立版本（kernel `zikuanqi/novartis-clinical-cox-comparable-pairs` v1），**ref 60415412，Public LB 0.71**，低于 V13 的 0.72；弃用，V13 仍为最佳。
- 累计16次提交，2026-12-25 已用1次、剩2次。公开榜出现 ClawSingularity 0.78、NTNU_AI_Lab_Yu 0.76，但均无公开可读实现。

### 12.6 2026-12-26：two-gains stacked 复跑得 0.72

- 复现 `siemmebrahtu/novartis-lb-0-72-13th-two-gains-stacked`：prvsiyan 公开 rank-1 权重（70%）+ AlekseiProvorov PFS time model（30%）。kernel `zikuanqi/novartis-two-gains-stacked` v1 COMPLETE，TabPFN used True，输出有效。
- 提交 ref **60468957**，Public LB **0.72**，与 V13 持平；隐藏重跑约40+分钟后评分完成。当前最佳仍是 V13 ref 60299996（0.72）。累计17次提交、2026-12-26 剩2次额度。公开榜当前 AgingLab 0.82、M_K_ 0.81、NTNU 0.80，均无公开可复现方法。

### 12.7 2026-12-27：公开 0.73 配方复跑，Public LB = 0.73 新最佳

- 复现 `kalidenaiarys/novartis-clinical-cox-7-ranker-0-73-recipe`（Apache-2.0），在 V13 七类模型基础上做 two-stage 排名集成。独立 kernel `zikuanqi/novartis-073-recipe` v1（挂载 SurvivalPFN、TabPFN offline wheels、`prior-labsai/tabpfn-v2-models/Other/default/1`）COMPLETE，输出合法。
- 提交 **ref 60525037，Public LB 0.73**（COMPLETE，2026-12-27 09:21 CST），超过 V13 的 0.72，成为新最佳。累计18次提交；当日用1次、剩2次。第二个 `kozykappa/day-99-a-second-opinion-beyond-0-73` 独立 kernel `novartis-beyond-073` 仍 RUNNING，待验证。


### 12.8 2026-12-28：beyond-073 完成，同样得 0.73

- novartis-beyond-073 v1 最终 COMPLETE，输出通过格式校验；提交 ref 60610586，Public LB 0.73，与最佳 60525037 持平，未超过。累计19次提交，2026-12-28 用1次、剩2次。
- 当前首选仍 60525037（0.73），60610586 为并列备选。公开榜首升至0.83（AgingLab、NTNU_AI_Lab_Yu），无公开可复现方法。
