# Kaggle Notebook 提交

竞赛要求通过 Kaggle Notebook 提交。最终 Notebook 由脚本生成：

```powershell
D:\kaggle\novartis-breastcancer\.venv\Scripts\python.exe scripts\build_kaggle_notebook.py
```

生成目录 `kaggle/novartis-breastcancer-final/` 包含：

- `submission.ipynb`：自包含、离线、CPU-only 的最终推理 Notebook；读取官方 competition input，训练后在 `/kaggle/working/submission.csv` 写文件。
- `kernel-metadata.json`：`id = zikuanqi/novartis-breastcancer-final`；`title = Novartis Breastcancer Final`（Kaggle 用 title 生成 URL slug，所以两者必须对齐，否则 CLI 会警告并改用 title 的 slug）。
- `run_submission.py`：Notebook 最后一个 code cell 的本地可读版本。

## 上传与运行

```powershell
kaggle kernels push -p kaggle\novartis-breastcancer-final
kaggle kernels status zikuanqi/novartis-breastcancer-final
kaggle kernels logs zikuanqi/novartis-breastcancer-final
```

首次 push 会新建 kernel 并运行版本 1。等状态 `COMPLETE` 后，用 `kaggle kernels output ...` 或 logs 检查输出文件与耗时。

## 提交

```powershell
kaggle competitions submit -c novartis-breastcancer `
  -k zikuanqi/novartis-breastcancer-final -f submission.csv `
  -m "Final offline rank ensemble: Cao domain features + compact horizon models" --wait
kaggle competitions submissions -c novartis-breastcancer --format json
```

说明：

- 本地下载的 `test.csv` 只有 6 个占位患者；上传的 Notebook 在 rerun 时会读取真实隐藏测试数据。
- 每天限 3 次提交（截至 2026-12-20 本项目开始前，该账号历史提交数为 0）。
- 若做单研究类型探针：把另一组的预测全部设为同一个常数（例如 0.5），则该组 C-index 恰为 0.5，总体 LB = 0.25 + C_other/2。该探针本身只用于诊断，不作为最终候选。探针会消耗提交次数，因此只在信息价值足够且最后一次仍保留给完整候选时使用。
- `kaggle/submissions/` 保存提交返回的 JSON、LB 截图/文本与最终选择的 submission 文件。

## 实际提交记录（已完成）

| 提交 ref | kernel 版本 | Public LB | 说明 |
|---:|---:|---:|---|
| 60149145 | v1 | 0.71 | 完整候选（同一四成员混合用于两个研究半区） |
| 60149465 | v2 | 0.62 | 诊断探针：登记组常数 0.5，不能作为最终候选 |
| 60149727 | v3 | 0.71 | 完整候选；登记组同 v1，试验组用 Cao probit 风格集成 |

**尚未提交（quota 用尽）**：kernel **version 4** 已推送并成功运行（69 秒，输出 6 行 `submission.csv`）。v4 的 registry 与 v1 相同，trial 改为 `0.65 × Cao 六家族 + 0.35 × kaliden_wide`。日志：`submissions/v4_kernel_logs.txt`。等额度重置后优先提交 `-v 4`；v1/v3 已提交的 0.71 候选仍保留。

## 2026-12-21 实际提交更新（以上“尚未提交”段落已过时）

| 提交 ref | kernel 版本 | Public LB | 说明 |
|---:|---:|---:|---|
| 60218360 | v4 | 0.71 | registry=v1；trial=65% Cao 六家族 + 35% kaliden_wide |
| 60218517 | v5 | 0.63 | 诊断探针：trial=100% kaliden_wide，registry=0.5 常数 ⇒ C_trial(wide)≈0.76 |
| 60218699 | v6 | 0.71 | registry=v1；trial=100% kaliden_wide（当前 `final_weights.json` 与 submission.ipynb） |

2026-12-21 的 3 次额度已用完。官方 JSON：`submissions/submissions_2026-12-21.json`；logs：`v4_kernel_logs.txt`、`v5_probe_wide_kernel_logs.txt`、`v6_kernel_logs.txt`。四个完整候选（v1/v3/v4/v6）Public LB 都是 0.71；若可手动选 Final Submissions，建议 refs `60149145`（v1）与 `60218699`（v6）。

## 2026-12-22 提交与版本

| 提交 ref | kernel 版本 | Public LB | 说明 |
|---:|---:|---:|---|
| 60242482 | v7 | 0.71 | registry=`0.60 cao_kernel_gap + 0.40 pjw_hz_clin`；trial=100% kaliden_wide |
| 60243643 | v8 | 0.62 | 诊断探针 trial=70% wide+20% hz_clin+10% hz_meas；registry 常数 ⇒ trial≈0.74 |

随后把本地 `final_weights.json`/Notebook 恢复为推荐的 **v6** 并 push 为 **kernel version 9**（成功运行，不消耗提交额度；不再提交因为 v6 之前已提交 ref 60218699）。今天还剩 1 次额度未用。最新官方 JSON：`submissions/submissions_2026-12-22.json`；logs：`v7_kernel_logs.txt`、`v8_probe_wide_hz_kernel_logs.txt`、`v9_kernel_logs.txt`。

**2026-12-22 最后一笔额度**：**v10**（ref **60244490**，kernel **version 11**）使用 registry=v6 四成员混合，trial=50% kaliden_wide + 50% Cao 六家族；Public LB **0.71**。日志 `v11_kernel_logs.txt`。version 10 是权重组装错误的中间版本（等同 v6，未提交）；version 11 才是正确 v10 配置。当日 3 次额度用完（Lifetime=9）。本地 `final_weights.json` 与 Notebook 现为 v10 配置；若手动选择 Final Submissions，推荐 **v6（60218699）与 v10（60244490）**。

## 2026-12-23 新最佳：V13 Peak-072 复现（Public LB 0.72）

- 新 kernel：`zikuanqi/novartis-peak-072-v13-cpu` version 1（脚本 kernel，CPU，挂载 `leoprovorov/survivalpfn-v01-offline`，`SurvPFN=True`），已完成。
- 实际提交 ref **60299996**，Public LB **0.72**，08:00:44 UTC 创建，约 20 分钟后评分完成；日志 `submit_v13_cpu.log`。
- 对应 GPU kernel：`zikuanqi/novartis-peak-072-v13` version 1，COMPLETE，输出与 CPU 逐元素相同；无需再提交。
- **当前首选 Final Submission：60299996（V13）**；另一份可在 60218699（v6）与 60244490（v10）中选。今天剩 2 次额度。

**追加结果（2026-12-23 09:02 CST）**：新 kernel `zikuanqi/novartis-v13-plus-v10-ensemble`（注意实际 slug 为 `plus`）version 1 将 v10 与 V13 按组内 `0.75*rank(V13)+0.25*rank(v10)` 合成，提交 ref **60303649**，**Public LB 0.71**，低于纯 V13 的 0.72，不采用。今天已用 2 次额度（Lifetime=11），剩 1 次；最佳仍为 **60299996（V13，0.72）**。

**2026-12-23 晚（第 3 次额度）**：trial-only 诊断 `novartis-v13-trial-probe` version 2（registry 置常数 0.5）提交 ref **60334076**，Public LB **0.63** ⇒ trial C≈0.76、registry C≈0.68。today 3/3 used，Lifetime=12。最佳仍为 60299996（V13，0.72）。新探针来自 `kaggle/novartis-v13-trial-probe/`（原 V13 + 置常数后处理）；log `submissions/v13_trial_probe_kernel_logs.txt`。

## 2026-12-24 两次 trial 适配探针（均无提升）

- `novartis-v13-trial-knn` v2：提交 ref **60363588**，Public LB **0.63**。
- `novartis-v13-trial-qnorm` v1：提交 ref **60365343**，Public LB **0.63**。
- 均为 trial-only 探针（registry=0.5），与 V13 trial baseline 0.63 相同。Lifetime=14，2026-12-24 用2次、剩1次；最佳仍为 V13 ref **60299996**、0.72。

**第3次额度**：`novartis-v13-trial-knn-strong` v1（trial 40% kNN 平滑）提交 ref **60366887**，Public LB **0.62**，低于 baseline，确认 kNN 平滑伤害 trial。Lifetime=15，当日3次用完；最佳不变 **60299996 = 0.72**。

## 2026-12-25：公开临床 Cox 后继方案实测 0.71

- kernel `novartis-clinical-cox-comparable-pairs` v1（重新推送后的实际 slug 见 kaggle 页面）提交 **ref 60415412，Public LB 0.71**，低于 V13（60299996，0.72），不采用。
- 2026-12-25 用1次额度（Lifetime=16），剩2次；当前最佳仍为 V13 ref **60299996**。

## 2026-12-26：two-gains stacked 复跑 0.72

- `novartis-two-gains-stacked` v1 完成（`TabPFN used: True`），提交 ref **60468957**，Public LB **0.72**，与 V13 持平。隐藏重跑约40+分钟。
- 2026-12-26 用1次、剩2次，Lifetime=17；最佳仍为 V13 ref **60299996**。

## 2026-12-27：新最佳 Public LB 0.73

- `novartis-073-recipe` v1（公开 `kalidenaiarys/novartis-clinical-cox-7-ranker-0-73-recipe` 的独立复跑；two-stage 7-ranker 集成，附 SurvivalPFN + TabPFN 附件）提交 **ref 60525037**，Public LB **0.73**。10:13 UTC 创建，隐藏重跑后 09:21 CST 评分完成。
- 累计18次提交；2026-12-27 用1次、剩2次。当前首选 **60299996（0.72）为旧最佳，优先保留 60525037（0.73）**。`novartis-beyond-073` 正在运行，待验证。

`v3_kernel_logs.txt` 保存了 v3 的完整 Kaggle 运行日志；`submissions_final.json` 是官方
`kaggle competitions submissions --format json` 输出。Kaggle 规则自动保留 public 分数最高的
两个提交作为 Final Submissions；这里应为 v1 和 v3。请勿把 v2 探针选为最终候选。

## 已完成的烟雾测试

`kaggle/smoke-test/` 是只读取数据、不提交的测试 kernel（`zikuanqi/novartis-breast-cancer-environment-smoke-test`），已验证：

- Kaggle 运行环境为 Python 3.13.18；numpy 2.1.3、pandas 2.3.3、scipy 1.16.3、scikit-learn 1.6.1、CatBoost 1.2.10、XGBoost 3.4.1。
- 官方数据挂载在 `/kaggle/input/competitions/novartis-breastcancer`（注意本项目最终的 `find_data_root()` 同时检查该路径、旧路径以及 `/kaggle/input` 下的递归搜索结果）。
- `/kaggle/working` 可写；CPU 无网任务可正常运行。


## 2026-12-28：beyond-073 得 0.73，与最佳持平

- novartis-beyond-073 v1 COMPLETE、输出合法，提交 ref 60610586，Public LB 0.73，与 60525037 持平；首选仍 60525037，60610586 为并列备选。2026-12-28 用1次、剩2次，Lifetime=19。日志 novartis_beyond_073_kernel_logs.txt、submit_novartis_beyond_073.log。
