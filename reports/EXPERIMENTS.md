# 实验记录（实时更新）

> 所有分数默认是 **1×5 折的 registry OOF C-index**（seed 2026），除非标注 repeats。最终多重复确认与权重结果见下一节。

## A. 基线与公开强配方

| 模型 / 特征 | 1×5 OOF C-index | 备注 |
|---|---:|---|
| Cao 155 特征：Pairwise poly2 kernel（公开配方，vendor torch） | 0.65530 | 公开强基线的一组分项 |
| Cao 155：Poly2-kernel gap weighting | 0.65544 | 公开配方 |
| Cao 155：Spline pairwise | 0.65523 | 公开配方 |
| Cao 155：Pairwise ElasticNet | 0.65485 | 公开配方 |
| Cao 155：Cox ridge（l2=1.5） | 0.65339 | 复算一致 |
| Cao 155：MultiScaleCatAFT | 0.64713–0.64793 | 4-scale CatBoost |
| **公开 Probit 集成（六家族）** | **0.65558** | `artifacts/baseline_cao/run.log`；1 repeat |

`alejandrolopezrincon` 的报告与本次复算一致：在相同 5×5 折下，Cao probit 集成约 0.655（registry half），是单一公开配方里最强的。

## B. 特征视图筛选

| 特征视图 | 列数 | Cox ridge 最好 C-index（1×5） | 备注 |
|---|---:|---:|---|
| Cao COMPACT_V3（生物/临床稳定） | 155 | **0.65339** | 特征工程显著强于直接宽表 |
| Cao 全部工程特征 | 405 | 0.63863 | 加入大量弱特征后过拟合 |
| Wide CORE（去记录/稀疏） | 210 | 0.62057 | 与公开报告 ~0.62 一致 |
| Wide NOSCHED | 337 | 0.61658 | 稀疏编码进一步伤害 |
| Wide 全部 | 348 | 0.61234 | |
| Cao155 + Wide 全部 | 492 | 0.64300 | 合并两套既有特征反而变差 |
| Cao155 + 部分 prior 额外特征 | 159–187 | 0.6521–0.6532 | 无一致提升，后续权重为 0 或不入模 |

结论：竞赛信号高度依赖领域特征工程（prior systemic therapy 时间线、肝/脑转移交互、体重/ECOG/QoL 轨迹等）；盲目增加原始列无益。

## C. 模型调参与新成员（1×5）

- Cao PairwiseKernel poly2 的 L2 网格：L2 从 0.004 到 0.06，最优集中在 0.012–0.035，约 0.655；c_poly 0.12–0.30 最好，过大到 1.2 明显下降（0.6526）。alpha 0–0.8 对结果影响在 0.001 以内。最终候选：`l2=0.02, c_poly=0.12, alpha=0` 以及公开 gap 配方 `l2=0.015, c_poly=0.30, alpha=.35`。
- Cao `PairwiseSquaredLinear(l2=20)`：0.65511（不同的凸替代损失，可与 logistic 互补）。
- PJW 紧凑临床特征（40 列 K2）：Cox ridge(l2=.5) 0.64719、成对平方损失(l2=4) 0.64900、成对 logistic 0.64499。
- PJW IPCW 多时间点 CatBoost（7 个 horizons，3 seeds 的 rank bag）：
  - `hz_clin`（40 列）：0.65031（1×5）
  - `hz_meas`（54 列）：0.64522
  - `pair_clin`：0.64499
  - 三者等权 blend：0.65623。
- 单 repeat 探索性 blend：Cao gap + Cao CatBoostAFT + PJW hz_clin + PJW squared 的粗网格最好约 **0.660**。尚需多 repeat 确认。

## D. 3×5 折确认（seed 2026–2028，同一批分层折）

| 模型（各自特征空间） | repeat 平均 C | repeat 标准差 | fold 平均 C |
|---|---:|---:|---:|
| Cao155 PairwiseKernel poly2 + gap weighting (`gap`) | **0.65417** | 0.00485 | 0.65466 |
| Cao155 PairwiseKernel poly2（c_poly=0.12） | 0.65375 | 0.00431 | 0.65432 |
| Cao155 PairwiseSquaredLinear（l2=20） | 0.65363 | 0.00450 | 0.65414 |
| Cao155 Cox ridge（l2=1.5, rank-Gauss） | 0.65106 | 0.00538 | 0.65173 |
| PJW40 IPCW 多时间点 CatBoost（hz_clin） | 0.65024 | 0.00043 | 0.65038 |
| PJW54 IPCW 多时间点 CatBoost（hz_meas） | 0.64824 | 0.00376 | 0.64885 |
| Cao155 MultiScale CatBoost AFT（4 seeds） | 0.64728 | 0.00365 | 0.64759 |
| Cao155 单尺度 CatBoost AFT | 0.64629 | 0.00562 | 0.64615 |
| PJW40 成对平方损失 | 0.64461 | 0.00400 | 0.64549 |
| PJW40 CatBoost AFT | 0.64450 | 0.00122 | 0.64529 |
| PJW40 Cox ridge | 0.64103 | 0.00544 | 0.64163 |

对应 OOF 缓存为 `artifacts/oof/cv3_*.npz`，完整表为 `reports/cv3_model_table.csv`。不同特征空间间 OOF Spearman 相关约 0.83–0.90（Cao kernel 与 PJW hz_clin 为 0.83），说明融合有互补空间；同空间内不同线性方法相关接近 1，合并边际收益很小。

## E. 最终 registry 混合（v1/v3 共用）与稳健性

最终选择（权重来自固定的小网格，不是无约束搜索）：

`0.50 * cao_kernel_gap + 0.35 * pjw_hz_clin + 0.10 * pjw_hz_meas + 0.05 * cao_cataft_ms`

- 逐 repeat：`0.659593, 0.654674, 0.661816`；均值 **0.658694**，标准差 0.003654。
- 平均 OOF C-index：0.659671；对患者做 500 次 bootstrap 的 95% 区间 [0.63685, 0.68297]（区间只反映有限患者数的排序抽样不确定性）。
- 相对最强单模型 `cao_kernel_gap`（0.654169）的平均增益 +0.004525，3 个 repeat 全部提升（+0.00420, +0.00585, +0.00353）。
- 单 repeat 曾试过更大的候选池/更细权重，最高约 0.660；但 3 次重复下权重越复杂、加入的次强模型越多，均值反而下降到 0.656–0.658。因此保留这组简单的四成员权重。

## F. 实际 Kaggle 提交与分组探针（2026-12-20 UTC）

| 提交 | 内容 | Public LB |
|---|---|---:|
| `60149145`（v1，完整候选） | 两研究类型都用上述 CV 选出的四成员混合 | **0.71** |
| `60149465`（v2，诊断） | 试验组用 v1、登记组预测统一置 0.5（登记 C 恰为 0.5） | 0.62 |
| `60149727`（v3，完整候选） | 登记组沿用 v1；试验组改用 Cao probit 风格六家族集成 | **0.71** |

**探针读数**：v2 满足 `0.62 ≈ 0.25 + 0.5 * C_trial`，所以 v1 的试验半组 C 约 **0.74**（考虑两位小数四舍五入，约 0.73–0.75）；结合 v1 总分为约 0.71，登记半组约 **0.68**（约 0.66–0.70）。这说明两个研究半区不是均匀强：trial half 仍是主要短板。我们据此构造了 v3：trial 用公开 LB 已有强证据的 Cao probit 风格集成（六成员：poly kernel .26, gap kernel .16, spline pairwise .10, pairwise elastic net .08, Cox ridge .10, CatBoost AFT .30），registry 保持 CV 最优混合；并分别按 `STUDYTYPE` 做 rank 混合。

v3 的显示分数仍为 **0.71**。在两位小数显示下这不能证明 v3 与 v1 谁优：两者仅在 LB 舍入带内可能不同。`v3` 的 registry 配方与 v1 完全一致，trial 配方有更充分的外部公开证据且理论预期不劣，因此我保留 **v1 与 v3 两份 0.71 的完整候选**作为最终提交；`v2` 为明确标记的诊断探针，public 0.62，不应进入最终评分。Kaggle 的规则允许选择至多 2 个 Final Submissions，未手动选择时由 Kaggle 自动选择；当前查询 `group=Selected` 为空，自动选择按 public 分数最高两个，恰好是 v1 与 v3。

积分榜快照（2026-12-20 05:41 UTC，`reports/public_leaderboard_2026-12-20T0541Z.csv`）：1,974 支队伍；最高显示 0.72 共 2 支，0.71 共 582 支。本账号 `Zikuan Qi` 显示 Rank 141 / 1974，score 0.71（大量同分，Rank 主要由 tie-break 决定）。当天 3 次提交额度已用完。

## G. 结论与后续

- 在只有 registry 标签的约束下，本方案以 3×5 折严格验证得到 registry C≈0.659（重复均值），公开 LB 0.71；与公开前沿的显示最高分 0.72 只差 0.01，且该指标在几百人的 public 子集上噪声较大。
- 试验组无标签，最佳且诚实的做法是用公开 LB 作探针并保持可辩护的公开强集成；本地无法证明 trial C 的最终提升。
- 若后续还有提交额度，下一轮优先做 trial-only 候选的对照探针（例如对 Cao 六家族集成 / Kaliden 宽临床集成做同折比较），并用多个新随机种子的 fresh CV 验证 registry 权重。当前不应继续在同一批 3 个 repeat 上细调权重，否则是在拟合验证噪声。

---

## H. 第二轮继续优化（2026-12-20 下午）

### H.1 对最终 registry 混合做 fresh-seed 验证（2029–2031）

额外预注册三个新的 repeat seeds（`make_folds(..., seed=2029)`），用完全相同的最终四成员权重（未重新调权重）重新跑 3×5 折：

| 模型 | seeds 2026–2028 重复均值 | seeds 2029–2031 重复均值 | 6 次合计 |
|---|---:|---:|---:|
| Cao155 gap kernel（最强单成员） | 0.65417 | 0.65170 | 0.65293 |
| Cao155 MultiScale CatBoost AFT | 0.64728 | 0.64377 | 0.64553 |
| PJW40 hz_clin | 0.65024 | 0.64794 | 0.64909 |
| PJW54 hz_meas | 0.64824 | 0.64668 | 0.64746 |
| **最终四成员混合** | **0.65869** | **0.65632** | **0.65751** |

- Fresh 3 repeats 分数：`0.655415, 0.654204, 0.659343`，均值 **0.656321**；相对最强单成员 `0.651700` 的平均增益 **+0.004621**，3/3 提升。
- 6 个 repeats 合计均值 **0.657508**，标准差 0.003150；相对单 kernel 的 6 次均值 0.652935 提升 **+0.004573**，6/6 提升。这验证了首轮权重并非只对第一批三个 split seeds 过拟合。
- 详细逐 repeat：`artifacts/fresh_seed_validation.json`；OOF：`artifacts/oof/cv3b_*.npz`；脚本：`scripts/run_cv3b.py`。

### H.2 继续探索但未进入最终模型的方向

| 方向 | 1×5 折结果（seed 2026） | 结论 |
|---|---:|---|
| Fold-internal 单变量筛选后 Cox（topK=25/40/60/80/110，l2 扫） | 最好约 0.6460（top110 Cox），低于全 155 的 Cox 0.6534 | 不采用；单变量筛选丢掉互作/联合信号 |
| Cao155 + PJW40 合并特征：Cox 1.5/5/15 | 0.65361 / 0.65348 / 0.64774 | 与单 Cao Cox 相近，无增益 |
| 同上合并特征：CatBoost AFT / XGB AFT | 0.64900 / 0.63650 | 未优于 Cao155，且无新信息 |
| CatBoost horizon：H5=(180,300,450,650,900) | 0.65012（单 seed） | 与 H7 高度相关（OOF Spearman 0.989），提升 <0.001 |
| Horizon：H9=(150..1450) | 0.64788 | 更差 |
| Horizon：depth 2/3/5、rsm03 等 | 0.6495 / 0.6495 / 0.6486 / **0.65058**（单 seed） | 与 H7 相关 0.985–0.992；平均最多 +0.0006，不增加复杂度 |
| Horizon 分类器换 XGBoost / LightGBM / ExtraTrees | 0.63769 / 0.63699 / 0.63142 | 远低于 CatBoost horizon 的 0.65024（bag3） |
| 公开 Kaliden wide 临床 panel（通过 goodpjw 的 port 复算） | 0.61989（1×5） | registry 低；混合进 v1 registry 以 3% 已经开始下降；只适合作为 trial 的多样化候选（H.3） |
| scikit-survival RandomSurvivalForest | 0.63336（只跑完首个配置） | 低，停止剩余筛选 |
| 自写成对 logistic 自定义 LightGBM 目标（树深2，200轮） | 0.63280（1×5；首个配置后停止） | 低于核/线性成对模型，不再投入 |
| Cao155 迭代多重插补（MICE, BayesianRidge）+ Cox ridge（l2=0.5，完整 1×5） | **0.64502**（同折基线 Cao Cox 0.65339；fold0 上 MICE 0.6118 vs Cox fold0 0.6049） | 完整 CV 显著低于中位数 Cox，不采用；此前误把 fold0 与整体均值比较 |
| 随机子空间 bagged Cox（12 bags, 60% 特征, l2=1） | 0.65370（1×5） | 略高于单 Cox 0.65339，但加入最终 blend 后无改善（相关 0.954） |
| 额外的 PJW 成对平方/PJW cataft/Cox ridge 混入 v1 | 3-repeat 粗网格 0.656–0.658 < 0.65869 | 不加入 |

结论：在只有 registry 标签的约束下，**单一 CV 维度已基本饱和**，新增模型带来的都是 <0.001 量级；继续在 CV 上微调只会拟合噪声。下一步应集中于 trial 半区的无标签泛化。

### H.3 新候选 v4（已生成并成功运行，等待提交额度）

首轮 v1 的 trial 探针为约 0.74；v3 把 trial 改成 Cao 六家族后总公榜仍四舍五入 0.71。为继续加强 trial 泛化，v4：

- **Registry (`STUDYTYPE=2`)**：完全保持 v1 的 0.50/0.35/0.10/0.05 四成员权重（fresh-seed 也验证过）。
- **Trial (`STUDYTYPE=1`)**：`0.65 × [Cao 六家族按 0.26/0.16/0.10/0.08/0.10/0.30] + 0.35 × kaliden_wide`。
  - `kaliden_wide` 是公开 Kaliden wide clinical panel 的移植版（goodpjw 的 port，经 `wide_public.prepare`/`fit_clinical_rankers`/`score_clinical_panel`），公开讨论中的单组探针显示其 trial 半区约 0.76，与 Cao probit 配方是不同特征空间和不同模型族，适合作为 trial hedge。
  - 公开 goodpjw2008 的 mix 里 trial 也是约 0.35 probit + 0.225 wide 的相对比例；本候选取 0.65/0.35 接近该经验权重。
- 本地全量拟合验证：192.7 秒，6 行占位测试输出通过格式校验（`artifacts/final_local_fit_v4.log`；权重 `artifacts/final_weights_v4.json`）。
- Kaggle kernel **version 4** 已上传并成功完成（69 秒，输出 `submission.csv` 6 行）；运行日志：`kaggle/submissions/v4_kernel_logs.txt`。
- **尚未提交**：当天 3 次提交额度已经用完（`Remaining today: 0`）；v4 不消耗额外 quota 的运行已验证。待 UTC 新的一天额度重置后，第一优先是用实际提交比较 v4 与 v1/v3，或对 v4 做 trial-only 探针。

当前 `artifacts/final_weights.json` 与 `kaggle/novartis-breastcancer-final/submission.ipynb` 已更新为 **v4 候选**；历史 v1/v3 权重分别保存在 `final_weights_v1.json` / `final_weights_v3.json`。实际已提交的仍是 v1/v2/v3，因此公开分数和最终候选以第 F 节为准。

---

## I. 2026-12-21 新额度：v4 提交、wide trial 探针与 v6

UTC 日期重置后（北京时间 2026-12-21 20:09），额度恢复 3 次。此前数小时的离线继续工作（MICE、pseudo-observation 等）在新额度消耗中继续补充验证。

### I.1 新增实际提交

| 提交 ref | kernel ver | 内容 | Public LB |
|---:|---:|---|---:|
| **60218360** | v4 | registry = v1 四成员；trial = 0.65 Cao 六家族 + 0.35 kaliden_wide | **0.71** |
| **60218517** | v5（诊断探针） | trial = 100% kaliden_wide；registry 常数 0.5 | **0.63** |
| **60218699** | v6 | registry = v1 四成员；trial = 100% kaliden_wide | **0.71** |

- v5 探针：`0.63 = 0.25 + 0.5*C_trial(wide)` ⇒ `C_trial(kaliden_wide)≈0.76`（显示舍入下约 0.75–0.77）。这比 v1 的 trial 探针约 0.74 高约 0.02，但与“trial 0.795”的推测不符（该推测把本地 registry CV 直接当作公开 registry C，并不成立）。
- v6 用实测 trial≈0.76 的 wide-only 替代 v1 trial 的混合，总公榜仍 0.71。与 v1/v4 一样，可能位于 0.705–0.715 的舍入带；显示精度不足以区分 <0.01 的真实改进。
- 因此三份完整方案 v1（同配方两半区）、v3（trial=Cao probit 六家族）、v4（trial 65% Cao +35% wide）、v6（trial=纯 wide）公榜均 0.71；没有证据表明其中某个显著更好。实际可验证的 trial 单模型最强为 wide≈0.76（v5 probe），其次 v1 混合约 0.74（v2 probe）。
- 六次累计提交（3 个完整候选 + 2 探针 + v4/v6 等，见 `kaggle/submissions/submissions_2026-12-21.json`）；2026-12-21 当天 3 次额度再次全部用完。

### I.2 公开新信息

- `s00u7a/novartis-domain-gap-dissection` 建议按 STUDYTPE 路由；他们自己测得 local registry CV 0.6247 的 Panel 复现公开 0.70，并推测 trial 可能很高。其将 local registry CV 等同于公开 registry 子集 C 的推理并不严谨；我们的 v5 直接探针给出 wide trial≈0.76。其“本地排序与 LB 排序反转”的观察与我们 v4/v6 结果一致：本地小幅 registry 提升未必能转化为公榜显示提升。
- `hyzentech` v7 也报告 panel 在 trial 上有优势、stress test 无法复现隐藏 registry 表现。更多证据支持：**按 study 单独路由** 是正确方向，但公开显示分在 0.71 处高度饱和。
- `superduperspacezebra` 的新 9-paradigm 笔记提出 jackknife RMST/horizon pseudo-observation ridge 等新目标；已开始独立复算（见下）。

### I.3 纠正一个早前记录错误（MICE 的 fold0 对比）

此前的 H.2 表写“MICE fold0 C≈0.608–0.612，低于中位数填补 Cox 同 fold 约0.65”，这里是**错误的跨 fold 比较**。实际 seed2026 的第 0 折特别难：Cao kernel fold0 C=0.6018，Cao Cox fold0 C=0.6049，而 MICE Cox 同一 fold 为 0.6118（l2=0.5）。因此 MICE 可能是真实的小幅提升，不能据错误对比淘汰。**完整 1×5 折已重跑**：MICE Cox（l2=.5）repeat C=0.64502，低于同折中位数 Cox 的 0.65339；在多数折/整体上仍不如简单中位数填补，故最终不采用。

同一轮重新评估了 9-paradigm 笔记提出的 jackknife pseudo-observation Ridge（Cao155、rank-Gauss）：

| 目标 | 1×5 OOF C |
|---|---:|
| 平均 jackknife horizon failure probability（alpha=200） | 0.64225 |
| 同上 alpha=1000 | 0.65150 |
| jackknife RMST at 1600d（alpha=1000） | 0.64918 |
| conditional-KM risk ridge（alpha=1000） | 0.65308 |
| 中位数 Cox ridge 基线 | 0.65339 |
| CatBoost MultiRMSE（5 个 jackknife horizon 伪观测目标，depth2/550轮） | 0.64522 |

这些 pseudo-observation 方法单独接近但仍低于 Cao Cox；与最终 registry 混合的相关约 0.90–0.956，按 3%–20% 混入均没有改善（最高也只与基线持平）。不纳入最终模型。

---

## J. 2026-12-22 新额度：v7 简化 registry 与 v8 trial 组合探针

北京时间 08:00 UTC 额度再次重置（Seeds 当日可用 3 次）。隔夜排行榜有 9 个团队显示 0.72、2691 支队伍；无新的公开 0.72 方案 Notebook，头部 0.72 团队没有公开参赛 Notebook。

### J.1 新增实际提交

| 提交 ref | kernel ver | 配置 | Public LB |
|---:|---:|---|---:|
| **60242482** | v7 | registry=`0.60 cao_kernel_gap + 0.40 pjw_hz_clin`；trial=100% kaliden_wide | **0.71** |
| **60243643** | v8（诊断探针） | trial=0.70 kaliden_wide + 0.20 pjw_hz_clin + 0.10 pjw_hz_meas；registry 常数 0.5 | **0.62** |

- v7 的 registry 权重来自 6 repeats 合计 OOF 的小网格最优（0.65766 vs 原四成员 0.65751，差仅 0.00015）。它是更简单的 2 成员混合，作为对原四成员稳健性的替代测试；实际公榜同样 0.71。
- v8 探针：`0.62 = 0.25 + 0.5*C_trial` ⇒ `C_trial(wide 70% + horizons 30%)≈0.74`，低于 v5 测得的纯 wide≈0.76（LB 0.63）。**PJW horizon 加入 trial 会降低 trial 排名，不应采用**；trial 应保持纯 `kaliden_wide`。这一结果也验证了 v6/v7 的 trial 选择。
- 2026-12-22 使用两次提交（v7、v8），还剩 1 次；未找到比现有 v6/v7 更有依据的新候选，因此不盲目消耗最后一次。
- 当前本地 `final_weights.json` / Notebook 已恢复为推荐的稳定 **v6**（四成员 registry blend + trial 纯 wide）；v7 权重保存为 `artifacts/final_weights_v7.json`。

### J.2 隔夜公开方法阅读

- `prvsiyan/breasts-and-hope` 最新探针表明确：他们的 `first ensemble` trial C≈0.76；cautious heads / 删列 / 先验规则均伤害 trial；两份强配方各一半 trial→总 LB 仍 0.71；committee+TabPFN trial→0.70；kernel rankers trial→0.70。与我们的实测一致：**trial 最强约 0.76，堆叠其他族不提高**。
- `kozykappa/breasts-hope-0-71-lb-trial-cox-ensemble` 新版本尝试给 trial 加 survival-residual ExtraTrees/compact Cox 等，但作者注明隐藏成绩未知；v8 的负结果说明至少 PJW-horizon 这一族不适合 trial。未把这些未经验证的改动加入最终候选。
- 新讨论仍无官方额外规则/标签说明；结论不变：registry 用重复 CV，trial 用单组常数探针，避免追逐 0.71 平台上的 LB 噪声。

### J.3 v10 平衡 trial 集成（第三次提交）

- **60244490**（kernel version **11**；配置名 v10）：registry 保持四成员 CV 混合；trial 取 **50% kaliden_wide + 50% Cao 六家族**（Cao 六家族权重按 0.26/0.16/0.10/0.08/0.10/0.30 等比乘 0.5，再加 wide 0.5）。**Public LB = 0.71**。
- 该组合此前未测（v4 为 35% wide + 65% Cao；v6/v7 为纯 wide；v3 为纯 Cao），两种单独 trial C 均约 0.76；等权混合按预期至少不劣，用作降低单一配方风险的最终候选。结果显示仍无法突破 0.71 的两位小数带，和所有其他完整候选不可分。
- 版本说明：构建 v10 权重时第一次误用了 v6 的 trial 字典，产生了一个内容等同 v6 的中间 kernel **version 10**（未提交）；修正权重后重新 push 为 **version 11** 并提交，ref 60244490。两者不应混淆。
- 2026-12-22 三次额度全部用完（v7、v8 probe、v10），Lifetime = **9**。当前本地 `final_weights.json` 与 Notebook 为 v10 配置（kernel version 11），`artifacts/final_weights_v10.json` 已保存。

---

## K. 2026-12-22 晚：公开 0.72 配方的独立复跑（V13 Peak 072）

### K.1 公开来源与分析

- `areebbb/novartis-what-survives-distribution-shift-0-72`（V18，Public LB **0.72**）明确说明其最终预测复现自 `caoyupeng (SpeedSci)/novartis-bc-v13-peak-072`（Apache-2.0）。后者把按研究类型路由的 7 类模型按 **registry 权重 0.39/0.20/0.19/0.10/0.05/0.03/0.04**、**trial 权重 0.42/0.21/0.21/0.08/0.04/0.02/0.02** 混合：Wide Clinical Panel、Clinical Cox Trio（5 seeds）、Day-100 模型（含 SurvivalPFN v0.1，trial 权重大）、10×5 V1 probit ensemble、8-interval discrete-time hazard CatBoost、DK 模型、Wide_Clin_Super/Compact_IPCW_P。
- 新思路与 v1/v10 的关键差异：加入了 SurvivalPFN（trial 35% within Day-100）、Roman M Clinical Cox Trio、离散时间 hazard CatBoost、DK Cox/ET 等；V1 使用 10×5 repeats + full refit，而非我们原 v1 的 3×5。
- 需要 Kaggle 附件：公开 dataset `leoprovorov/survivalpfn-v01-offline`（含 SurvivalPFN checkpoint + inference 代码，Apache-2.0）；竞赛允许离线附件、CPU 或 GPU Notebook 均 ≤9h。
- 仓库新增带署名的独立复跑脚本：`kaggle/novartis-peak-072-v13/`（GPU，queued）和 `kaggle/novartis-peak-072-v13-cpu/`（CPU backup）。原脚本未改模型/权重/随机种子，只新增 kernel metadata 与来源 README。

### K.2 CPU 复跑结果

- `zikuanqi/novartis-peak-072-v13-cpu` version 1 于 2026-12-22 19:27 CST **COMPLETE**，耗时 732.6 秒（约 12.2 分钟）。
- 日志确认 `KAGGLE=True`、`DEVICE=cpu`、`SurvPFN=True`。
- 新模型在 V1 10×5 OOF 中：Poly2Kernel 0.65373、GapPoly2 0.65359、SplinePair 0.65244、PairENet 0.65223、CoxRidge 0.65068、CatAFT 0.64645、V1 ensemble 0.65390；C3 discrete hazard 5×5 OOF = 0.65233；Wide/Trio/Day100/DK 阶段均无 Traceback。
- 输出 `submission.csv` 6 行，203 字节，列名 USUBJID,prediction，数值有限并在 [0,1]；通过 `scripts/check_submission.py` 格式检查。完整日志保存 `artifacts/v13_cpu_logs.txt`、`artifacts/v13_cpu_output/` 及 `kaggle/submissions/v13_cpu_kernel_logs.txt`。
- GPU 版当时仍 queued；CPU 已足以作为待提交候选。今天额度为 0（Lifetime=9）；计划北京时间 2026-12-23 08:00 重置后提交 CPU version 1，并用真实 LB 验证是否达到 0.72。

### K.3 GPU 复跑交叉核对

- `zikuanqi/novartis-peak-072-v13` version 1 于 2026-12-22 19:45 CST **COMPLETE**，日志确认 `DEVICE=cuda`、`KAGGLE=True`、`SurvPFN=True`，总耗时 576.7 秒，无 Traceback。
- GPU 与 CPU 的 `submission.csv` 逐元素完全相同（6 行、USUBJID/prediction，max abs diff = 0.0），V1 10×5 OOF ensemble 均 0.65390。
- 两套日志分别保存 `artifacts/v13_cpu_logs.txt`、`artifacts/v13_gpu_logs.txt` 与 `kaggle/submissions/v13_cpu_kernel_logs.txt`、`kaggle/submissions/v13_gpu_kernel_logs.txt`。至此 V13 Peak-072 独立复跑已通过 CPU/GPU 双版本校验；待 08:00 CST 提交核验 Public LB。

### K.4 提交与公开 LB（2026-12-23）

- 08:00 UTC 额度恢复后提交 `novartis-peak-072-v13-cpu` version 1，**ref 60299996；Public LB = 0.72**（COMPLETE）。Kaggle 用隐藏测试重跑约 20 分钟。累计提交 10 次，今日剩 2 次。
- 这是本项目首次实际超过 0.71：公开 V13 配方在我们的账号可复现得到 0.72，CPU/GPU 可见样本输出一致。
- 官方 JSON：`kaggle/submissions/submissions_2026-12-23.json`；提交日志：`kaggle/submissions/submit_v13_cpu.log`。

### K.5 增量尝试：V13 + 自有 v10 组内 75/25 rank 集成（失败）

- 新 kernel `zikuanqi/novartis-v13-plus-v10-ensemble`（注意实际 slug 为 `plus`，因为 title “Novartis V13 plus V10 Ensemble” 生成）version 1：先跑现有 v10（约 67.5s），随后在独立子进程中原样运行 V13（约 631.8s），最后在每个 `STUDYTYPE` 内按 `0.75*rank01(V13)+0.25*rank01(v10)` 合成。运行完成，日志确认 V13 与最终 blend 均成功写出，SurvPFN=True。
- **提交 ref 60303649，Public LB = 0.71**，低于纯 V13 的 0.72。可能原因：V13 已包含 Wide Clinical Panel 与 V1 probit 等类似信息，再混入旧 v10 稀释其提升/增加噪声。**不采用**；当前最佳保持 V13 ref 60299996 = 0.72。
- 2026-12-23 使用 2 次额度（V13 0.72、V13+v10 0.71），还剩 1 次；已有 0.72 后不再为消耗额度做没有依据的提交。

### K.6 V13 trial-only 探针（第 3 次额度）

- 新增 `kaggle/novartis-v13-trial-probe/`：原样运行 V13，之后把 `STUDYTYPE==2` 的 registry 行预测置 0.5（第一次 version 1 因注入位于 `out_df` 定义之前而 `UnboundLocalError`，修复为 version 2 后 COMPLETE，662.0 秒）。
- **提交 ref 60334076，Public LB = 0.63**。`0.63 = 0.25 + 0.5*C_trial` ⇒ **C_trial(V13)≈0.76**（与 v5 的纯 wide 探针 0.63 相同）。
- 结合 V13 总分 0.72：`C_registry(V13) ≈ 2×0.72 − 0.76 = 0.68`（总分舍入下区间约 0.67–0.69）。这与旧 v10 的公开 registry 约 0.66–0.67 相比，**V13 的 0.72 提升主要来自 registry**；trial 仍是 0.76 平台。后续若想突破 0.72，需要重点改进 trial 半区（或继续提高 V13 registry）。
- 新增公开榜观察：2026-12-23 晚排行榜第 1 名 `AgingLab.com` 显示 **0.77**（17 次提交），但其成员无公开 Notebook/讨论披露方法；其余前列仍 0.72。0.77 也可能是 public LB 过拟合/私有技巧，**未发现可验证的公开方案，不将其当作可复现目标**。
- 2026-12-23 的 3 次额度已用完（V13 0.72 提交、V13+v10 0.71、V13 trial probe 0.63）；Lifetime=12。目标：用 trial 探针结论指导下一次新模型/集成。

### K.7 规则澄清与下一步 trial 方向

- Organizer `Christoph` 于 2026-12-23 07:54 UTC 在讨论 771221（“Is unsupervised domain adaptation using unlabeled test features permitted?”）回复：规则没有特别禁止这类做法；相关限制是 Section C(4)(b) 禁止手标/人工预测 validation 或 test records；**unsupervised use of test features 或使用模型自身预测作伪标签通常是允许的**，前提是全部在提交 Notebook 内运行、只用 rerun 时提供的数据、不使用人工标签或违规外部数据、完全可复现；主办方保留对不公平做法的审查权。讨论 771666 的社区回复也支持在推理时用测试特征做 preprocessing 适配。
- 该澄清为合法 trial/registry domain adaptation 提供方向：测试时按 trial 分布做特征标准化/分位数对齐、密度比/相似度加权、无标签自适应特征选择、自训练伪标签，均需在 Notebook 内由数据计算得到，不能手写测试标签。
- 截至 2026-12-23 20:53，`AgingLab.com` 仍为唯一 0.77（17 次提交），无公开方法说明；其余均 0.72。检索未发现新的公开 trial 适配 Notebook 或 0.77 配方。`denpugovkin/v13-and-compact-survival-ranks-by-study` v2 只在本地比较 V13 registry 的 compact challenger，历史公榜0.71，无新的已证实提升。
- 下一额度周期的候选优先：在不改 V13 registry（已推约0.68）的前提下，只在 trial 上测试无监督域适配；先做 trial-only 探针（0.63 是 V13 trial 基线），再决定是否进入完整候选。

### K.8 待提交：V13 trial kNN 无监督平滑探针

- 新 kernel `kaggle/novartis-v13-trial-knn/`（`zikuanqi/novartis-v13-trial-knn`）：在原 V13 trial 最终排名上，用 **无标签 trial 测试特征的 20 维 PCA（在 registry-train + trial-test 的 115 个 wide clinical fields 上共享拟合）** 找每个 trial 病人的 20 个最近邻，按 `0.85*自身rank + 0.15*邻居平均rank` 平滑，再转回 rank01；registry 预测置 0.5 作为 trial-only 探针。
- version 1 注入位置导致断言行语法错误（未提交）；修正后 version 2 push，**可见测试集只有 3 个 trial 行，n_te1<60，适配分支不执行**（本地输出与 V13 trial probe 相同），因此在本机用全部 1146 行模拟该分支：115 个字段、矩阵有限、PCA 20维与 kNN 20邻居均正常。
- 这次适配只在 hidden 测试 rerun 时触发（预计 ~346 个 trial）；等下一次额度重置后提交 trial-only，与 V13 trial baseline 的 Public LB 0.63 (C_trial≈0.76) 比较。若未超过，则丢弃；若提升，再构造保持 V13 registry 的完整候选。日志 `artifacts/v13_trial_knn_logs.txt` / `kaggle/submissions/v13_trial_knn_kernel_logs.txt`。
- 2026-12-23 额度仍为 0（Lifetime=12）；本探针 kernel version 2 已完成，候选待提交。

### K.9 2026-12-24 两次 trial 无监督适配探针（均无提升）

- 08:00 CST 额度刷新；由于夜里 detached watcher 被系统回收，手动提交已完成的 `novartis-v13-trial-knn` v2，**ref 60363588，Public LB 0.63**（C_trial≈0.76），与 V13 trial baseline 无差异。15% kNN 平滑无效。
- 第二笔额度提交新探针 `novartis-v13-trial-qnorm` v1（`ref 60365343`）：在 hidden trial 行上，将 `pw.clinical_fields` 中 57 个连续特征（registry train nunique>10）按 trial 内百分位映射到 registry 训练集的边际分位数分布；只改 wide 测试特征，其他组件保留原特征；registry 置0.5。**Public LB 0.63**，C_trial≈0.76，无提升。
- 2026-12-24 已用2次，剩1次；Lifetime=14。结论：V13 trial 排名对简单 kNN 平滑或边际分位数对齐不敏感，这两种朴素 transductive adaptation 均未改善 trial；不应重复。公开榜上 0.77 AgingLab 仍无可读方法。下一方向需要针对 trial 的新有监督信号/更强域适配，而不是这些轻量后处理。

### K.10 2026-12-24 09:43 公开榜：前两名已到 0.79 / 0.74

- 最新快照（3,410 队）：`AgingLab.com` **0.79**（18 次提交，2026-12-23 11:11 UTC），`NTNU_AI_Lab_Yu`（andy32252）**0.74**（18 次提交），其后 0.72。
- 检查了 `aginglab2030`、`sungwon`、`andy32252` 的公开 Notebook/Dataset 搜索结果：均未发现公开 Notebook 或 Dataset；Kaggle 搜索也无 0.74/0.79 的方法讨论或可复现代码。因此这两队的高分说明 0.72 平台并非终点，但具体方法目前不可查。
- 我们的 0.72（V13）仍保持为可复现最高公开配方结果；Trial 无监督 kNN/qnorm 探针均未提高显示分。今日还剩1次额度，没有比已测方案更有依据的 trial 候选；不盲目消耗。

### K.11 更强 kNN 平滑验证：0.62，确认伤害

- 用 2026-12-24 最后1次额度提交 `novartis-v13-trial-knn-strong` v1（`ref 60366887`）：与 trial-kNN 相同，但 trial 预测改为 `0.60*self + 0.40*邻居平均`。Public LB **0.62**（trial C≈0.74），低于 baseline 0.63（≈0.76）。
- 结论：kNN 平滑在更强权重下明确伤害 trial 排序；15%权重时0.63未提升，40%时0.62下降。**完全放弃该方向**。当日3次额度用完（Lifetime=15）；最佳仍为 V13 ref 60299996 = 0.72。

### K.12 待验证的新公开后继：hanifnoerrofiq Clinical Cox + Comparable Pairs

- 2026-12-24 白天发现公开 Apache-2.0 Notebook `hanifnoerrofiq/novartis-clinical-cox-comparable-pairs`（2026-12-23 晚更新，17 票），是 V13 的后继实现：保留 V13 七类模型并在每个 study 内混合自身与其他 study 的配方、shared treatment history、pairwise comparable pairs 与 interval hazard。
- 它没有在 markdown 中声称数值 LB；我们把它原样复制到 `kaggle/novartis-clinical-cox-pairs/submission.ipynb`，独立 kernel `zikuanqi/novartis-clinical-cox-comparable-pairs` version 1（CPU，需 competition + SurvivalPFN 离线 dataset）。10:23 CST 已 `RUNNING`（默认 probit_repeats=10, hazard_repeats=5，预计更久）。
- **已完成**：kernel 于 2026-12-24 10:39 CST COMPLETE；输出 `submission.csv` 6 行、205字节，通过 `check_submission.py`（USUBJID/prediction，数值有限）。日志无 Traceback，最终 `Saved 6 predictions.`。可见 6 行排名和 V13 相同（占位样本不能区分）。**仍需下一额度周期实际提交以验证 LB**，不能先声称优于0.72；本地 V13 最佳提交不变。日志：`artifacts/clinical_cox_pairs_logs.txt`、`kaggle/submissions/clinical_cox_pairs_kernel_logs.txt`。

### K.13 2026-12-25 提交结果：challenger 为 0.71，仍保留 V13

- 08:05 CST 额度重置后提交 `novartis-clinical-cox-comparable-pairs` v1，**ref 60415412，Public LB 0.71**，低于 V13 的 0.72；不采用。
- 2026-12-25 当前剩2次额度（Lifetime=16）。隔夜公开榜：AgingLab 0.79、ClawSingularity 0.78、NTNU_AI_Lab_Yu 0.76，随后 Massimiliano Pianges/ukiyois/Sumi 0.73；仍没有可读的公开方法说明。

### K.14 2026-12-26：公开 two-gains stacked 复跑得 0.72

- 用 `prvsiyan` 的公开 rank-1 权重（70%）+ `AlekseiProvorov` 的 PFS time model（30%）组成 `novartis-two-gains-stacked` v1；正确挂载 SurvivalPFN、TabPFN offline wheels 和 `prior-labsai/tabpfn-v2-models/Other/default/1`。可见集运行 33 分钟，`TabPFN used: True`，输出有效。
- 提交 **ref 60468957，Public LB 0.72**，与 V13 持平；隐藏重跑约耗费 40+分钟，2026-12-26 16:04 CST 才 COMPLETE。无法超过 V13，保留 V13 为最佳。
- 2026-12-26 用1次、剩2次，Lifetime=17。公开榜上午已升至 AgingLab 0.82、M_K_ 0.81、NTNU_AI_Lab_Yu 0.80，相关方法仍不可读。

### K.15 2026-12-27：公开 0.73 配方复跑成功（新最佳）

- 发现公开 `kalidenaiarys/novartis-clinical-cox-7-ranker-0-73-recipe`（Apache-2.0），是 V13 的两阶段排名集成扩展，公开作者报告 LB 0.73。用 `kaggle kernels pull -m` 获取精确附件引用（SurvivalPFN、TabPFN offline wheels、`prior-labsai/tabpfn-v2-models/Other/default/1`），建立独立 kernel `zikuanqi/novartis-073-recipe` v1。2026-12-27 08:11 CST 前 COMPLETE，输出6行合法 `submission.csv`。
- 08:13 CST 提交 **ref 60525037**，隐藏测试重跑后于 09:21 CST COMPLETE：**Public LB = 0.73**。超过 V13（60299996，0.72），成为新的实际最佳。累计18次提交，2026-12-27 已用1次，剩2次。
- 同时已建立第二个公开候选 `kozykappa/day-99-a-second-opinion-beyond-0-73` 的独立 kernel `zikuanqi/novartis-beyond-073` v1（trial correlation shrinkage 85/15 + registry refinement）；截至09:21仍 RUNNING，未提交。


### K.16 2026-12-28：beyond-073 完成并持平 0.73

- `zikuanqi/novartis-beyond-073` v1 最终 COMPLETE（可见集约52分钟，日志 Verified submission.csv for 6 patients）；输出通过格式校验。
- 2026-12-28 19:08 CST 提交 ref 60610586；20:05 CST COMPLETE：Public LB = 0.73，与 kalidenaiarys 0.73 recipe（ref 60525037）持平，未超过。
- 2026-12-28 用1次额度、剩2次，Lifetime=19。当前首选仍 60525037；60610586 为并列备选。公开榜首：AgingLab 0.83、NTNU_AI_Lab_Yu 0.83、M_K 0.82。


### K.17 2026-12-29：0.80+ 公开 Notebook 是明确的 public-LB 过拟合实验，不能作为最终候选

- 新公开 `kalidenaiarys/novartis-clinical-cox-the-0-80-lb-experiment`、`kozykappa/breasts-hope-public-mirror-chasing-0-80` 都引用 `ukiyois` 的 LB 0.80 配方，使用304个历史公榜读数、重建公开模型并采样与 public split 分数一致的患者排序；正文明确写 **public leaderboard experiment only / keep this out of final two / higher score gives no assurance on private**。
- 因此没有复现或提交这些0.80+实验。它们是利用公榜反馈的过拟合沙盒，不是可外推的合法模型提升；当前可验证、面向 private 的最佳仍为 Public LB 0.73（ref60525037；并列60610586）。
- 另有社区讨论指出0.80+/CV0.63差距可能来自 trial 小样本 public split 过拟合或可能的 trial 侧数据泄漏； organizers 尚未确认。我们不去追不可复现的公榜噪声或疑似泄漏，持续保持可复现记录。


### K.18 2026-12-30：Organizer 澄清高分不是数据泄漏

- Organizer Ryan Holbrook 于 2026-12-28 15:29 UTC 在讨论773131（Yet another data leak competition?）回复：**“I can confirm that the high scoring submissions are not exploiting a data leak.”** 因此此前关于trial侧后Day99或隐藏数据泄漏的猜测被官方否定。
- 高分最可能来自公开榜反馈驱动的自训练/过拟合（公开0.80 Notebook 明确称 Public LB experiment only，建议不进 final two）；不能将其作为private推广保证。我们的0.73仍是最佳干净公开配方实测结果。2026-12-30 当前榜：AgingLab 0.86、Massimiliano Pianges 0.84、NTNU_AI_Lab_Yu 0.84、Sumi 0.83；今日额度3未用。
