# Novartis Breast Cancer Progression Prediction / 诺华乳腺癌进展预测

[Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer) · [Final report / 最终报告](reports/FINAL_REPORT.md) · [Experiment log / 实验记录](reports/EXPERIMENTS.md) · [Kaggle submission guide / 提交指南](kaggle/README.md) · [Attribution / 公开参考归属](references/ATTRIBUTION.md)

> **Research use only.** This is a Kaggle competition project, **not** a clinical or medical tool. Predictions must not be used for patient care.
>
> **仅供竞赛研究。** 本项目不是临床或医疗工具，预测结果不得用于患者诊疗。

**Snapshot / 当前快照: 2026-12-24 (Asia/Shanghai).** Fifteen Kaggle submissions. **Best Public LB = 0.72** with an independently reproduced Apache-2.0 **V13 Peak-072** kernel (ref `60299996`, `zikuanqi/novartis-peak-072-v13-cpu` version 1, CPU, SurvivalPFN enabled). Previous complete candidates v1/v3/v4/v6/v7/v10 scored 0.71; diagnostic probes v2/v5/v8 scored 0.62/0.63/0.62. A 75/25 rank ensemble of V13 with our old v10 was also tested (ref `60303649`) and scored **0.71**, so V13 is kept alone. A V13 trial-only probe (registry constant 0.5, ref `60334076`) scored **0.63** ⇒ **C_trial(V13)≈0.76** and implied **C_registry(V13)≈0.68**; the 0.72 gain came from registry, while trial remained at the ~0.76 plateau. Two labeled-safe transductive trial adaptations at 15% weight (kNN smoothing ref `60363588`; trial-feature quantile alignment ref `60365343`) scored **0.63**; stronger 40% kNN smoothing (ref `60366887`) scored **0.62**, so these simple adaptations are rejected. Registry evidence for the earlier CV-selected blend: **6-repeat OOF C-index = 0.65751 ± 0.00315**.

**当前状态（2026-12-24，北京时间）：** 已实际提交 14 次；**当前最佳是 V13 Peak-072 复现（ref 60299996）：Public LB 0.72**。V13 使用按 `STUDYTYPE` 路由的 7 类模型加权混合，包含 Wide Clinical Panel、Clinical Cox Trio、Day-100 SurvivalPFN、V1 10×5 probit ensemble、离散时间 hazard CatBoost、DK 等；源码与归属见 [`kaggle/novartis-peak-072-v13-cpu/`](kaggle/novartis-peak-072-v13-cpu/README.md)。此前的 v1/v3/v4/v6/v7/v10 Public LB 均为 0.71，v2/v5/v8 是诊断探针（0.62/0.63/0.62）；旧版 `final_weights.json` / `submission.ipynb` 仍为 v10（0.71），是新最佳之前的自有 CV 集成基线。V13+v10 的 75/25 集成（ref 60303649）得 0.71，说明旧 blend 无法提升 V13；V13 trial-only 探针（ref 60334076）0.63⇒trial≈0.76、registry≈0.68，trial 是进一步提升的瓶颈。后续的 trial 无监督 kNN 平滑（ref 60363588）与 trial 测试特征分位数对齐（ref 60365343）探针均仍为0.63，说明这两种简化适配无效。若可手动选择 Final Submissions，当前首选 **ref 60299996（V13）**，另一份可在 v6/v10 中选取。

---

> **最新（2026-12-28）：Public LB = 0.73（并列最佳）。** 公开 Apache-2.0 的 Clinical Cox + 7-ranker two-stage recipe（kalidenaiarys/novartis-clinical-cox-7-ranker-0-73-recipe）独立复跑并提交，首选 **ref 60525037**（zikuanqi/novartis-073-recipe v1）Public LB **0.73**；第二个独立公开候选 beyond-073（ref 60610586，zikuanqi/novartis-beyond-073 v1）也实测 0.73，并列备选。累计19次实际提交，2026-12-28 用1次、剩2次额度。公开榜首 AgingLab.com / NTNU_AI_Lab_Yu 为0.83，但无公开可复现方法。以下较早快照保留作历史。

## 1. Task and metric / 任务与指标

**English.** Rank patients with advanced breast cancer by the risk that disease will progress soon, using only history and the first 99 days of treatment (the Day-99 landmark). The official metric is a domain-stratified Harrell C-index:

```text
score = 0.5 * C_index(STUDYTYPE == 1, clinical trial)
      + 0.5 * C_index(STUDYTYPE == 2, observational registry)
```

All 1,146 labelled training patients are from the registry (606 progression events). The hidden test set is mixed (~346 trial and ~574 registry patients), and the visible `test.csv` contains only six synthetic placeholder rows. Local cross-validation can therefore measure **only the registry half**. The trial half must be studied with leaderboard probes and out-of-sample judgement. Entries are Code Competition notebooks: offline rerun, CPU only, ≤9 h, output `/kaggle/working/submission.csv`.

**中文。** 任务是根据患者病史和 Day-99 landmark 前 99 天的治疗信息，对晚期乳腺癌患者的“较早进展风险”排序。官方指标是分研究类型的 Harrell C-index：

```text
score = 0.5 * C_index(STUDYTYPE == 1, 临床试验)
      + 0.5 * C_index(STUDYTYPE == 2, 真实世界登记研究)
```

1,146 名有标签训练患者全部来自登记研究（606 个进展事件）；隐藏测试集约 346 名试验患者 + 574 名登记患者，而本地可见 `test.csv` 只有 6 个合成占位患者。因此本地 CV **只能衡量登记研究半区**，试验半区只能通过 LB 探针和谨慎的外推判断。竞赛要求提交可离线重跑的 Kaggle Notebook（CPU ≤9 小时），输出 `/kaggle/working/submission.csv`。

---

## 2. What is in this repository / 仓库内容

| Path / 路径 | English | 中文 |
|---|---|---|
| [`src/`](src/) | Feature builders, metric, validation, model zoo, final ensemble | 特征构建、指标、验证器、模型库和最终集成 |
| [`scripts/`](scripts/) | Reproducible experiment, feature-prep, evaluation and submission entry points | 可复现实验、特征准备、评估和提交脚本 |
| [`reports/`](reports/) | Final report, experiment log, official page snapshots, leaderboard snapshots | 最终报告、实验记录、官方规则与排行榜快照 |
| [`kaggle/`](kaggle/) | Built offline submission notebook, metadata, submission records and logs | 已生成的离线提交 Notebook、metadata、提交记录和日志 |
| [`artifacts/`](artifacts/) | Lightweight committed results/weights (`final_weights.json`, `experiment_results.json`, etc.). Large caches are git-ignored and rebuildable. | 提交到 Git 的轻量结果/权重；大体积缓存被忽略并可由脚本重建 |
| [`data/README.md`](data/README.md) | How to download official competition data; raw data is not redistributed | 如何下载官方数据；原始数据不随仓库分发 |
| [`references/ATTRIBUTION.md`](references/ATTRIBUTION.md) | Public notebooks/sources used for ideas or adapted code | 公开 Notebook/来源及许可证归属 |
| [`.venv/`](.gitignore) | Local environment, ignored by git | 本地环境，不进入 git |

Important entry points / 关键入口：`src/metrics.py` (metric / 指标), `src/validation.py` (folds / 折), `src/evaluate.py` (OOF cache / 缓存), `src/final_ensemble.py` (final inference / 最终推理), `scripts/prepare_features.py`, `scripts/run_cv3.py`, `scripts/run_final_local.py`, `scripts/build_kaggle_notebook.py`.

---

## 3. Quick start / 如何开始

### 3.1 Prerequisites / 前置条件

**English.** Use Python 3.11 (the local environment is Python 3.11.7; the Kaggle runtime is Python 3.13). No GPU is required. Install the Kaggle CLI, accept the competition rules in your Kaggle account, and configure credentials so `kaggle competitions files -c novartis-breastcancer` works. Do **not** commit `~/.kaggle/access_token` or any credentials. Git clone URL: `git@github.com:zikuanqi/Novartis-Breast-Cancer-Progression-Prediction.git`.

**中文。** 建议使用 Python 3.11（本地环境为 3.11.7；Kaggle 运行环境为 3.13），不需要 GPU。安装 Kaggle CLI，并在账号中接受竞赛规则、配置凭据，使 `kaggle competitions files -c novartis-breastcancer` 能正常使用。**不要**把 `~/.kaggle/access_token` 等凭据提交到仓库。Git 克隆地址：`git@github.com:zikuanqi/Novartis-Breast-Cancer-Progression-Prediction.git`。

### 3.2 Clone and install / 克隆与安装

```bash
git clone git@github.com:zikuanqi/Novartis-Breast-Cancer-Progression-Prediction.git
cd Novartis-Breast-Cancer-Progression-Prediction

# Windows PowerShell (tested)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt

# Linux / macOS equivalent
# python3 -m venv .venv && source .venv/bin/activate
# python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
# python -m pip install -r requirements.lock.txt
```

`requirements.lock.txt` is the full tested local environment. `requirements.txt` lists the core pinned dependencies. `pip install -r requirements.txt` is an alternative if you do not want the full lock; for CPU-only PyTorch, install it first as above. `scikit-survival` is optional and only used by `scripts/screen_sksurv.py`.

### 3.3 Download the data / 下载数据

**English.** Accept the competition rules first. Data is not redistributed here. From the repository root:

```bash
kaggle competitions download -c novartis-breastcancer -p data/raw
python -c "import zipfile; zipfile.ZipFile('data/raw/novartis-breastcancer.zip').extractall('data/raw')"
```

**中文。** 先在 Kaggle 接受竞赛规则；本仓库不分发原始数据。在仓库根目录执行以上命令即可下载并解压到 `data/raw/`（Windows PowerShell 下同样适用）。应得到 `train.csv`、`test.csv`、`sample_submission.csv`、`train/` 与 `test/` 下的 8 张表（VS、ECOG、ECG、QS1、QS2、PriorMED、PriorRAD、PriorSUR）。

### 3.4 Build feature caches / 构建特征缓存

```bash
python scripts/prepare_features.py
```

**English.** This takes a few minutes and recreates the Parquet feature views plus `artifacts/feature_lists.json` from the official CSV files: Cao COMPACT_V3 (155 features), PJW compact clinical (40/54 features), the wide view, and union views. Large caches are git-ignored; they are deterministic and rebuildable.

**中文。** 该脚本几分钟内从官方 CSV 重建全部特征视图和 `artifacts/feature_lists.json`：Cao COMPACT_V3（155 特征）、PJW 紧凑临床（40/54 特征）、宽表视图和合并视图。大体积缓存不进 Git，可完全重建。

### 3.5 Reproduce validation / 复现验证

```bash
# Public probit baseline (1×5 folds, ~3 min locally), writes artifacts/baseline_cao/
python scripts/run_cao_baseline.py

# Confirm the shortlisted models: 3 repeats × 5 folds, seeds 2026–2028
python scripts/run_cv3.py all

# Pre-registered fresh-split confirmation: seeds 2029–2031
python scripts/run_cv3b.py all

# Summarise results and check the committed registry blend
python scripts/analyze_results.py
```

**English.** `run_cv3.py all` and `run_cv3b.py all` write OOF matrices to `artifacts/oof/` and fold/repeat scores to `artifacts/experiment_results.json`. Existing caches are reused by name; delete the relevant `artifacts/oof/<name>.npz` or use a new name after changing a model. The key comparison is the best single model (`cao_kernel_gap`, 0.65417 on seeds 2026–2028) versus the four-member registry blend (0.65869; 0.65632 on fresh seeds 2029–2031; 0.65751 across all six repeats).

**中文。** 两个 `run_*.py all` 会把 OOF 矩阵写入 `artifacts/oof/`，把逐折/逐 repeat 分数写入 `artifacts/experiment_results.json`。同名缓存会被复用；修改模型后请删除对应的 `artifacts/oof/<name>.npz`，或改一个新名字。核心对照：最强单模型 `cao_kernel_gap` 为 0.65417（seeds 2026–2028），四成员 registry blend 为 0.65869；在全新 seeds 2029–2031 上为 0.65632；6 个 repeats 合计为 0.65751。

### 3.6 Fit the final ensemble and validate a submission / 全量拟合与提交文件校验

```bash
python scripts/run_final_local.py
python scripts/check_submission.py artifacts/final_submission_local.csv
```

**English.** This fits every positive-weight member in `artifacts/final_weights.json` on all 1,146 training patients and writes a placeholder submission for the six visible test rows. It validates columns, identifiers, uniqueness, and finite predictions. It takes about 2–3 minutes on CPU. The global ensemble uses per-`STUDYTYPE` probit-normal rank blending; final predictions are average ranks within each study type in (0, 1].

**中文。** 该步骤用 `artifacts/final_weights.json` 中所有正权重成员在全量 1,146 名训练患者上重新拟合，并为 6 行占位测试生成提交文件；同时检查列名、ID 对齐、唯一性与数值有限性。CPU 约 2–3 分钟。最终集成在每个 `STUDYTYPE` 内先对各成员做 probit-normal rank，再加权，最后组内转回 (0,1] 的 rank01 分数。

### 3.7 Build, upload and submit the Kaggle notebook / 生成并提交 Kaggle Notebook

```bash
# Set this to your own Kaggle username before building. Use bash syntax on Linux/macOS:
# KAGGLE_OWNER=<your-kaggle-username> python scripts/build_kaggle_notebook.py
$env:KAGGLE_OWNER = "<your-kaggle-username>"
python scripts/build_kaggle_notebook.py

kaggle kernels push -p kaggle/novartis-breastcancer-final
kaggle kernels status <your-kaggle-username>/novartis-breastcancer-final
kaggle kernels logs <your-kaggle-username>/novartis-breastcancer-final
# After COMPLETE and verifying the log wrote /kaggle/working/submission.csv:
kaggle competitions submit -c novartis-breastcancer \
  -k <your-kaggle-username>/novartis-breastcancer-final -v <version> -f submission.csv \
  -m "your message" --wait
```

**English.** `build_kaggle_notebook.py` creates a self-contained offline notebook by embedding all required modules from `src/` plus the inference code. Its metadata uses `KAGGLE_OWNER` (default `zikuanqi`); you must set it to your own username if you fork the project. The notebook reads the official competition data at `/kaggle/input/competitions/novartis-breastcancer`, runs on CPU without internet, and writes `/kaggle/working/submission.csv`. The repo snapshot's submitted kernel version is **v6**; `kaggle/README.md` records every actual submission. Each new push creates a new version. A Code Competition submission requires both `-k` and `-v` (and `-f submission.csv`).

**中文。** `build_kaggle_notebook.py` 会把 `src/` 的必要模块和推理代码内嵌到一个离线 Notebook；metadata 中的 owner 由 `KAGGLE_OWNER`（默认 `zikuanqi`）决定，fork 后请改成自己的 Kaggle 用户名。Notebook 从 `/kaggle/input/competitions/novartis-breastcancer` 读取竞赛数据，在无网络 CPU 环境运行，写 `/kaggle/working/submission.csv`。当前仓库快照实际提交的是 **v6**；每次 push 都会生成新版本。Code Competition 提交必须同时给 `-k`、`-v`（以及 `-f submission.csv`）。如果修改了 metadata 的 title，请确保其生成的 slug 与 `id` 一致。

---

## 4. How to optimize / 如何继续优化

### 4.1 Think in two independent halves / 把问题拆成两个独立半区

**English.** The score is the average of two within-study C-indices. Rankings are invariant to any monotone transform applied inside a study, so **never rank registry and trial patients on a shared scale before the metric**. Treat this as two problems: (a) registry ranking, measurable with CV; (b) trial ranking, where no labels exist. A change that improves registry CV can lower the average if it hurts trial; a trial-only change must not touch the registry predictions.

**中文。** 总成绩是两个研究类型内部 C-index 的平均，组内任何单调变换都不改变名次；**不要先把两组患者混在一起排名再算指标**。应把它看成两个问题：(a) 登记研究排序，可用本地 CV 直接评估；(b) 试验排序，没有任何标签。提高 registry CV 的改动若伤害 trial 反而可能降低总分；trial-only 的改动不得改动 registry 预测。

### 4.2 Lock down a trustworthy evaluation / 先建立可信的验证

**English.**
- Use the independent Harrell C in `src/metrics.py`; it is unit-checked against brute force and `lifelines`, including tied times and tied predictions.
- Use stratified 5-fold CV on `event × follow-up quartile` (`src/validation.make_folds`). Screen with 1×5, confirm with 3×5 seeds 2026–2028, and validate once on pre-registered fresh seeds 2029–2031 (`run_cv3b.py`). Do not re-tune on the fresh seeds repeatedly.
- Every preprocessing step (imputation, clipping, rank-Gauss/Spline mapping, model fit) must be fit on the training part of the fold only. `evaluate_cached` stores per-repeat OOF probit ranks and fold scores.
- Compare models on **repeat-level pooled OOF C-index** (higher is better), not isolated fold C-values: folds differ a lot (seed2026 fold0 is ~0.60 while fold3 is ~0.69 for the same model).
- Treat differences under about 0.003–0.004 as noise; report paired per-repeat wins. With 1,146 patients the uncertainty is large.

**中文。**
- 使用 `src/metrics.py` 的独立 Harrell C 实现，已用暴力枚举和 `lifelines` 做过同分/截尾/预测并列的单元校验。
- 使用按 `event × follow-up quartile` 分层的 5 折 CV（`src/validation.make_folds`）。1×5 筛选、3×5（seeds 2026–2028）确认、预先注册的新 seeds 2029–2031 做一次 fresh 验证（`run_cv3b.py`）；不要反复在 fresh seeds 上挑模型。
- 每个 fold 的插补、截断、rank-Gauss/Spline、模型拟合都只能用该 fold 的训练部分。`evaluate_cached` 会缓存每个 repeat 的 OOF probit 分数与逐折分数。
- 主要看**每个 repeat 的 pooled OOF C-index 均值**，不要拿单个 fold 的分数与另一个 fold 或整体均值比较：同一模型不同 fold 可差 0.09（例如 seed2026 的 fold0 约 0.60，fold3 约 0.69）。
- 小于约 0.003–0.004 的差异属于噪声范围；报告逐 repeat 配对胜负，1,146 名患者的统计不确定性很大。

### 4.3 Start from the right features / 从正确的特征视图开始

| Feature view / 特征视图 | Size / 列数 | Registry OOF C-index | Takeaway / 结论 |
|---|---:|---:|---|
| **Cao COMPACT_V3** — stable clinical/biological features, no recording counts, no sparse ATC codes | 155 | kernel ~0.654, Cox ~0.653, CatBoost AFT ~0.647 | Best single registry space / registry 单视图最强 |
| **PJW compact clinical** (`K2` / + `MEAS`) | 40 / 54 | IPCW CatBoost horizons 0.650 / 0.648 | Best complementary space, OOF rank correlation ~0.83 with Cao / 最佳互补空间 |
| Wide Kaliden clinical panel | 348 usable | 0.620 locally | Weak on registry, **but trial-only probe C≈0.76** / registry 弱，trial 强 |
| Cao all engineered | 405 | Cox ~0.639 | Too noisy for linear; not selected / 未用 |
| Cao + wide union | 492 | ~0.643 | Combining both without selection hurts / 盲目合并无益 |

**English.** New feature ideas should be judged both on registry CV and on trial-transfer plausibility. Exclude features that encode *how data was recorded* when using them for trial: visit/schedule counts, missingness indicators, `QRSINTERV`/`PRINTERV` (always missing in trial), raw recording counts, and study-specific sparse ATC aliases (`CMATC_*` active only in one study). The Cao feature builder already excludes these and keeps prior-therapy recency, liver/brain/visceral metastasis interactions, ECOG/weight/QoL/ECG trajectories, etc.

**中文。** 新特征要同时看 registry CV 和是否可能在 trial 迁移：不要用“记录方式”伪信号作 trial 特征，包括访问次数/schedule 计数、缺失指示器、`QRSINTERV`/`PRINTERV`（trial 恒缺）、原始记录计数、只在某个研究激活的稀疏 ATC 别名（`CMATC_*` 等）。Cao 特征已剔除这些，保留既往治疗近因、肝/脑/内脏转移交互、ECOG、体重、QoL、ECG 轨迹等。

### 4.4 What worked and what did not / 已被验证的方向

**Worked / 有效：**
- **Pairwise kernel logistic ranking** on Cao155: rank-Gauss preprocess (continuous only), degree-2 polynomial kernel with `c_poly≈0.12–0.30`, L2≈0.02, gap weighting `alpha=0.35`. This is the strongest single member.
- **IPCW multi-horizon CatBoost** on PJW40: seven horizons `(180,250,350,450,600,800,1100)`, 3 seeds, inverse-probability-of-censoring weighted binary outcomes; rank-bag per seed. Its OOF is stable (SD 0.00043 across repeats) and only ~0.83 rank-correlated with Cao kernel, giving the largest blend gain.
- **PJW54 horizon** and **MultiScale CatBoost AFT on Cao155** add small diversity; validate any weight change on multiple repeats.
- **Kaliden wide clinical panel** is weak on registry but the measured trial probe is ~0.76, so use it trial-only.
- Small capped grids for weights, anchored by prior evidence, beat unconstrained weight search and 9–12-member blends (which fell to ~0.656–0.658).

**中文：有效方向：**
- **Cao155 成对核 logistic 排序**：rank-Gauss（只对连续列）、degree-2 多项式核（`c_poly≈0.12–0.30`）、L2≈0.02、gap weighting `alpha=0.35`；是最强单成员。
- **PJW40 IPCW 多时间点 CatBoost**：7 个时间点 `(180,250,350,450,600,800,1100)`、3 seeds、用删失生存的逆概率加权、每个 seed 内各 horizon 概率平均后转 rank 再平均；OOF 很稳（repeat SD 0.00043），与 Cao kernel 只有约 0.83 的 rank 相关，是混合增益最大的来源。
- **PJW54 horizon** 与 **Cao155 多尺度 CatBoost AFT** 提供少量多样性，权重必须用重复 OOF 验证。
- **Kaliden wide clinical panel** 在 registry 偏弱，但 trial 探针约 0.76，应仅用于 trial 半区。
- 先验合理的小网格权重优于无约束权重搜索；把成员数加到 9–12 个通常令 3×5 折均值回落到 ~0.656–0.658。

**Tried and rejected / 尝试过但不采用：**
- Raw wide tables / sparse codes / missingness flags / union tables: lower or no gain; risk domain leakage.
- Univariate top-K feature selection (best ~0.646 with Cox), MICE imputation (Cox 0.645 vs 0.653), extra prior/longitudinal features, bagged random-subspace Cox (0.6537; no blend gain).
- XGBoost/LightGBM/ExtraTrees horizon models, alternative horizon grids/depths, LightGBM pairwise-logistic custom trees, scikit-survival random forests, CureWeibull, plain CatBoost Cox: all ≤ current members, usually by ≥0.005.
- Jackknife pseudo-observation ridge (best ~0.653), pseudo-observation CatBoost MultiRMSE (0.645), higher-order RBF/poly3 kernels: no blend improvement.
- **Careful:** some single-fold numbers look promising but are wrong to compare with the repeat mean. Always re-evaluate on all folds before rejecting or accepting (we caught and corrected this for MICE; see report).

**中文：尝试过但不采用：**
- 原始宽表/稀疏编码/缺失标志/合并宽表：分数低或无增益，且存在域泄漏风险。
- 单变量 top-K 特征筛选（Cox 最高约 0.646）、MICE 插补（Cox 0.645，低于中位数填补 0.653）、额外 prior/纵向特征、随机子空间 bagged Cox（0.6537，无混合收益）。
- XGBoost/LightGBM/ExtraTrees horizon、horizon 网格/depth 变体、LightGBM 自定义 pairwise-logistic 树、scikit-survival RSF、CureWeibull、普通 CatBoost Cox：均不超过现有成员，多数低 ≥0.005。
- Jackknife pseudo-observation ridge（最高约 0.653）、伪观测 CatBoost MultiRMSE（0.645）、RBF/poly3 核：混入无收益。
- **重要教训：** 单折数字不能直接与重复均值比较；必须跑完整 1×5 或 3×5 再判断（MICE 曾被错误比较并纠正，详见报告）。

### 4.5 Blend correctly / 正确做集成

**English.** For each repeat, convert every member’s validation-fold predictions to probit-normal ranks, then average member ranks with nonnegative weights. For the test, convert each member’s predictions to probit-normal ranks **within each `STUDYTYPE`**, weighted-average, and finally convert to average rank percentiles inside each study. Current registry weights in `artifacts/final_weights.json`:

```text
0.50  cao_kernel_gap    (Cao155 PairwiseKernel poly2 + gap)
0.35  pjw_hz_clin       (PJW40 7-horizon IPCW CatBoost bag3)
0.10  pjw_hz_meas       (PJW54 horizon CatBoost)
0.05  cao_cataft_ms     (Cao155 4-scale CatBoost AFT)
```

The current **v6** trial weights are `1.0 × kaliden_wide`; an alternative v1 uses the same four-member blend for both halves. Historical candidate weights are saved as `final_weights_v1.json`, `final_weights_v3.json`, `final_weights_v4.json`, `final_weights_v6.json`; `final_weights.json` points to the current candidate.

**中文。** 每个 repeat 内，各成员在验证折内转成 probit-normal rank 后按非负权重平均。测试时，各成员先**在每个 `STUDYTYPE` 内**转 probit-normal rank，再加权，最后在组内转回 rank 百分位。当前 v6 的 registry 权重见上代码块（0.50/0.35/0.10/0.05）；trial 权重为 `1.0 × kaliden_wide`。替代候选 v1 两半区都用同一四成员混合。历史权重保存在 `final_weights_v1/v3/v4/v6.json`，`final_weights.json` 是当前最新候选。

**Adding a member / 新增模型：**
1. Implement a class with `fit(X, T, E)` and `predict(X)`; **higher output = higher risk of earlier progression**.
2. Use no future information and fit preprocessing inside `fit`.
3. Evaluate with `evaluate_cached(name, factory, X, T, E, folds, XT, study)` in a screen script; do not reuse test labels (there are none).
4. Inspect repeat-level OOF and correlated diversity. Promote only if it improves the **blended** OOF across multiple repeats and does not hurt the fresh seeds. Remember `T` is known for training; avoid using `T` in prediction.
5. For final use, add the member to `src/final_ensemble.py` (`member_factories`, feature space in `ComponentBank`), update `artifacts/final_weights.json`, run `run_final_local.py`, rebuild the notebook and push a new kernel version.

### 4.6 Optimize the trial half with probes / 用探针优化 trial 半区

**English.** There are no trial labels. The only quantitative trial evidence is a leaderboard probe: make one study type’s predictions a constant (e.g. 0.5). That half then has C=0.5 exactly, so:

```text
reported LB ≈ 0.25 + 0.5 * C_other_study
```

Examples from this project: v2 (trial=v1 blend, registry constant) scored 0.62 → `C_trial≈0.74`; v5 (trial=100% kaliden_wide, registry constant) scored 0.63 → `C_trial≈0.76`. A probe consumes one of the 3 daily submissions and itself scores low, so keep full candidates as final submissions. Because LB shows two decimals on only ~35% of hidden test, treat probe C as ±0.01. Full candidates v1/v3/v4/v6 all show 0.71 — a rounded LB cannot separate <0.01 differences. Use `scripts/make_probe_notebook.py` as a starting point: it inserts a constant on `STUDYTYPE=2` (or 1) into a built notebook before pushing. Never treat a probe as a final candidate.

**中文。** 训练集完全没有 trial 标签。唯一量化 trial 的方法是 LB 探针：把某一组（如 registry）的预测全部设为常数 0.5，该组 C 恰为 0.5，于是

```text
LB ≈ 0.25 + 0.5 * C_另一组
```

本项目实例：v2（trial=v1 混合、registry 常数）得 0.62 → `C_trial≈0.74`；v5（trial=kaliden_wide、registry 常数）得 0.63 → `C_trial≈0.76`。探针会消耗每天 3 次额度且自身分数低，不能作为最终提交。Public LB 只覆盖约 35% 测试且只显示两位小数，因此探针推断的 C 要按 ±0.01 看待。完整候选 v1/v3/v4/v6 全部显示 0.71，两位小数无法区分 <0.01 的真实差异。可参考 `scripts/make_probe_notebook.py`（在已生成 Notebook 中对某个 `STUDYTYPE` 置常数）；不要将探针选为 Final Submission。

### 4.7 Suggested workflow for a new idea / 新想法的标准流程

1. **Hypothesis / 假设** — write a concrete hypothesis (e.g. “trial-safe single-cell-like interaction feature improves both repeat OOF and has a plausible trial mechanism”).
2. **Implement in `src/`** — small deterministic class/wrapper, no global data leakage.
3. **Screen 1×5** — new script using `evaluate_cached`; save artifacts. Compare with the best single model and the **current blend**, including paired per-repeat C-index deltas.
4. **Confirm 3×5** — use a separate name or clear OOF cache; validate on fresh seeds 2029–2031 before believing an improvement.
5. **Trial probe (if changing trial/trial-safe features)** — spend one daily slot only when the hypothesis is worth it; log all probes in `kaggle/submissions/`.
6. **Promote** — update weights/config, run `run_final_local.py`, rebuild/push kernel, submit full candidate after quota resets, record ref/LB in report.

**中文。** 新想法按“提出假设 → 在 `src/` 实现 → 1×5 筛选 → 3×5 确认 → fresh seeds 验证 → 需要时做 trial 探针 → 提升为最终候选并提交”的顺序推进。每次实验都保存结果与 OOF，避免只凭单次折分决策。提升候选时更新 `artifacts/final_weights.json`、`src/final_ensemble.py` 的成员注册、运行本地全量拟合并重建 Notebook，最后才在额度允许时提交完整候选。

### 4.8 Pitfalls / 常见陷阱

- **Never use the public LB as an optimization CV.** It is a rounded score on a ~35% subset; local ranking and LB ranking can reverse. Use CV for registry and explicit probes for trial.
- **Do not compare one fold with a different split’s mean.** Same-fold paired differences are required; better, evaluate all repeats.
- **Do not tune weights aggressively on 3 repeats.** Our simple 0.50/0.35/0.10/0.05 survived pre-registered seeds; richer blends regressed.
- **Do not leak the fold or test labels.** No target encoding across folds, no fitting imputer/scaler on validation.
- **Do not add record/schedule/missingness/sparse-alias features to trial-facing models.** Trial records differ systematically; they can look predictive in registry but fail to transfer.
- **Do not commit data, credentials, trained secrets, or downloaded private outputs.** `.gitignore` excludes `data/raw/`, `.venv/`, reference mirrors, and bulky caches.
- **Respect Kaggle limits and rules.** Max 3 submissions/day; Code Competition requires offline rerunnable notebooks. Do not attempt to bypass limits.

### 4.9 Next promising steps / 下一步优先方向

**English.** More micro-tuning of the current registry blend is unlikely to help. Priorities for the next quota cycle: (1) keep the strong registry ensemble but verify on new seeds; (2) search for a trial-safe model with a genuinely different inductive bias—e.g., hierarchical shrinkage for prior-treatment history, time-varying hazard interactions, or a well-regularised survival representation—and probe it trial-only before including it; (3) if you can manually select final submissions, keep an independent pair such as **v1 (ref 60149145)** and **v6 (ref 60218699)** rather than multiple nearly identical variants; (4) always document negative results.

**中文。** 对当前 registry blend 继续微调意义不大。下一额度周期优先：① 保持强 registry 集成并用新 seeds 复核；② 寻找具有不同归纳偏置的 trial-safe 模型（如 prior 治疗的层级收缩、时间变化风险交互、正则化生存表征），先 trial-only 探针再考虑合并；③ 若可手动选 Final Submissions，建议保留互补的一对，例如 **v1（ref 60149145）** 与 **v6（ref 60218699）**，而不是多个几乎相同的变体；④ 无论正负结果都完整记录。

---

## 5. Results and evidence / 结果与证据

### 5.1 Selected model comparison / 主要模型验证（C-index）

| Model / 模型 | Seeds 2026–2028 | Fresh seeds 2029–2031 | All 6 repeats |
|---|---:|---:|---:|
| Cao155 gap kernel (best single member) | 0.65417 | 0.65170 | 0.65293 |
| Cao155 MultiScale CatBoost AFT | 0.64728 | 0.64377 | 0.64553 |
| PJW40 IPCW horizon CatBoost | 0.65024 | 0.64794 | 0.64909 |
| PJW54 IPCW horizon CatBoost | 0.64824 | 0.64668 | 0.64746 |
| **Final registry blend** | **0.65869** | **0.65632** | **0.65751 ± 0.00315** |

The registry blend won all 6 repeats against the best single model (average +0.00457). Full 1×5 tables, ablations and negative results are in [reports/EXPERIMENTS.md](reports/EXPERIMENTS.md).

### 5.2 Actual Kaggle submissions / 实际 Kaggle 提交

| Ref | Kernel version / 版本 | What / 内容 | Public LB |
|---:|---:|---|---:|
| 60149145 | v1 | Registry/trial both use the four-member CV blend | **0.71** |
| 60149465 | v2 probe | trial=v1, registry constant 0.5 | 0.62 |
| 60149727 | v3 | registry=v1; trial=Cao six-family probit ensemble | **0.71** |
| 60218360 | v4 | registry=v1; trial=0.65 Cao six-family + 0.35 kaliden_wide | **0.71** |
| 60218517 | v5 probe | trial=100% kaliden_wide, registry constant 0.5 | **0.63** |
| 60218699 | v6 | registry=v1; trial=100% kaliden_wide | **0.71** |
| 60242482 | v7 | registry=0.60 cao_kernel_gap + 0.40 pjw_hz_clin; trial=100% kaliden_wide | **0.71** |
| 60243643 | v8 probe | trial=70% wide + 20% hz_clin + 10% hz_meas, registry constant 0.5 | **0.62** |
| 60244490 | v10 | registry=v6 four-member blend; trial=50% kaliden_wide + 50% Cao six-family | **0.71** |
| 60299996 | V13 CPU | reproduced public V13 Peak-072 7-family per-study blend (SurvivalPFN enabled) | **0.72** |
| 60303649 | V13+v10 ensemble | 0.75*rank(V13)+0.25*rank(v10) within study | **0.71** |
| 60334076 | V13 trial probe | trial=V13, registry constant 0.5 ⇒ C_trial≈0.76 | **0.63** |
| 60363588 | V13 trial-kNN probe | trial=V13 kNN-smoothed (PCA20, k20, 15%), registry 0.5 | **0.63** |
| 60365343 | V13 trial-qnorm probe | trial=wide-test features quantile-aligned, registry 0.5 | **0.63** |
| 60366887 | V13 trial-kNN probe (α=0.40) | stronger neighbor smoothing, registry 0.5 | **0.62** |

Evidence files: [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md), [reports/EXPERIMENTS.md](reports/EXPERIMENTS.md), [reports/official_pages/](reports/official_pages/), [kaggle/submissions/](kaggle/submissions/), [kaggle/submissions/submissions_2026-12-21.json](kaggle/submissions/submissions_2026-12-21.json), [kaggle/submissions/submissions_2026-12-22.json](kaggle/submissions/submissions_2026-12-22.json).

**English.** The public leaderboard is saturated at 0.71; 0.72 teams exist but are few (6 among 2,495 at the 2026-12-21 snapshot) and the difference is within public-split noise. Our honest conclusion: all four complete candidates are statistically indistinguishable on the displayed LB; the best-evidenced trial single recipe is kaliden_wide (~0.76), while the registry blend is supported by six-repeat CV. This is competitive, but not a guarantee of a specific private rank.

**中文。** 公榜在 0.71 档高度饱和；0.72 团队存在但很少（2026-12-21 快照 2,495 队中 6 队），且差距在 public 子集噪声范围内。诚实的结论是：四个完整候选在显示公榜上统计不可分；目前证据最强的单 trial 配方是 kaliden_wide（约 0.76），registry 混合有六重复 CV 支持。这是一个有竞争力的方案，但不能保证具体的 private 名次。

---

## 6. Licence and attribution / 许可与归属

**English.** Our original code and documentation are released under the MIT License in [LICENSE](LICENSE). Competition data are governed by Kaggle/the competition host's rules and are **not** included in this repository. Public notebook ideas/adapted code are credited in [references/ATTRIBUTION.md](references/ATTRIBUTION.md); the local public-notebook mirrors are excluded from Git. No external labels, leaked test information, or private patient data are used.

**中文。** 本项目原创代码与文档采用 [LICENSE](LICENSE) 中的 MIT 许可证。竞赛数据受 Kaggle/主办方规则约束，**不随本仓库分发**。引用的公开 Notebook 思路/改写代码见 [references/ATTRIBUTION.md](references/ATTRIBUTION.md)，公开 Notebook 本地镜像不随 Git 分发。本项目未使用任何外部标签、泄漏测试信息或私有患者数据。
