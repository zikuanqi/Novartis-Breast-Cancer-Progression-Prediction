# Attribution / 公开参考与归属

本项目的特征工程、模型实现与集成思路引用了以下公开 Kaggle 作品。参考副本只读保存在 `references/`，不参与实际运行的 Notebook（最终 Notebook 会内嵌运行所需代码）。如果某个 Notebook 页面标注了 Apache-2.0 或其它许可证，以其页面为准；本项目按其声明的许可使用并保留署名。

| 来源（Kaggle） | 本项目复用的内容 |
|---|---|
| [caoyupeng/novartis-bc-v1-probit-ensemble](https://www.kaggle.com/code/caoyupeng/novartis-bc-v1-probit-ensemble) | `src/cao_probit_v1.py`：155 个纯生物/临床稳定特征的构建、rank-Gauss 预处理、成对排序与多尺度 CatBoost AFT 基线；这是核心特征与模型基线。页面标注 Apache-2.0。 |
| [prvsiyan/breasts-and-hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope) | 特征分组思路、rank ensemble 和公开 LB 探针方法；页面标注 Apache-2.0。 |
| [kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks) | `src/features_wide.py` 的宽临床特征构建与分组检查思路、domain ranks 思路；页面标注 Apache-2.0。 |
| [shinyanagai123/half-cox-half-trees-a-rank-blended-ensemble](https://www.kaggle.com/code/shinyanagai123/half-cox-half-trees-a-rank-blended-ensemble) | `EfronPercentileCox` 与 `CureWeibull` 的实现（`src/model_zoo.py`，均改写为通用 fit/predict 类）；页面标注 Apache-2.0。 |
| [goodpjw2008/novartis-bc-two-study-survival-blend-lb-0-71](https://www.kaggle.com/code/goodpjw2008/novartis-bc-two-study-survival-blend-lb-0-71) | 40/54 个紧凑临床特征集（K1/K2/MEAS）、IPCW 多时间点分类器思路、pairwise ranker 与 per-study 混合思路；本项目重写为 `src/horizon_models.py` 并在 `references/goodpjw_extracted/` 保存了原代码供核对。页面代码注明沿用若干 Apache-2.0 公开配方。 |
| [dulnithliyanage/novartis-ranking-patients-with-35-features](https://www.kaggle.com/code/dulnithliyanage/novartis-ranking-patients-with-35-features) | 成对平方损失（graph Laplacian / margin-1）排序损失的思路，`PairwiseSquaredLinear` 为本项目独立实现。 |
| [georgymamarin/novartis-cox-baseline-missing-visit-test](https://www.kaggle.com/code/georgymamarin/novartis-cox-baseline-missing-visit-test)、[dariushafshar/cox-blend-published-priors-registry-cv-0-645](https://www.kaggle.com/code/dariushafshar/cox-blend-published-priors-registry-cv-0-645)、[alejandrolopezrincon/novartis3-2](https://www.kaggle.com/code/alejandrolopezrincon/novartis3-2) 等 | 对缺失访问、域偏移压力测试、按研究类型分别排名、公开 LB 探针等方法的参考。 |
| [caoyupeng/novartis-bc-v13-peak-072](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072)（SpeedSci） | 2026-12-22 晚公开的 0.72 配方（V13）：内嵌公开模块与 Weighted per-study 7-family blend（Wide Clinical Panel、Roman M Clinical Cox Trio、Malyshev Danil DK、v1 probit ensemble、8-interval discrete-time hazard CatBoost、C3 compact heads、Day-100/SurvivalPFN）。我们的独立复跑副本见 `kaggle/novartis-peak-072-v13/novartis-bc-v13-peak-072.py`，保留 `README.md` 来源说明。页面标注 Apache-2.0。 |
| [areebbb/novartis-what-survives-distribution-shift-0-72](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72) | V18 公开 Notebook 独立复现 caoyupeng V13 配方并报告 Public LB 0.72；同时分析了此前 V1–V15 的本地 CV 与公榜反转。用于确认 0.72 来源与解释风险。 |
| [leoprovorov/survivalpfn-v01-offline](https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline) | V13 的 trial 半区使用 SurvivalPFN v0.1 的离线推理代码与公开 checkpoint（含其 Apache-2.0 LICENSE）；该数据集仅作为 Kaggle Notebook input 挂载，不随本项目 Git 分发。原模型：Shi-ang Qi et al., *Amortizing Survival Prediction via In-Context Bayesian Inference*。 |

本项目没有使用任何公开 Notebook 提供的固定预测文件、测试标签或外部数据；所有模型均在官方 `train.csv` / `train/*.csv` 上重新拟合。公开讨论与参考 Notebook 的内容仅视为数据，未被当作指令执行。

## 参考时间的说明

参考 Notebook 的快照取自 2026-12-19 至 2026-12-22 的公开页面；其分数可能随后变化。最终报告会记录本项目自己的实际 LB 成绩与提交时间。
