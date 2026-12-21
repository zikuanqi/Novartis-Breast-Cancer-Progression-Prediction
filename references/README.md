# References / 参考资料

**English.** [ATTRIBUTION.md](ATTRIBUTION.md) lists the public Kaggle notebooks, ideas and licence notes reused or independently reimplemented in this project. Public-notebook mirrors (`references/public_notebooks/` and `references/goodpjw_extracted/`) are kept locally for audit only and are excluded by `.gitignore`; the original URLs are in ATTRIBUTION.md. Most project code is in `src/` and runs without those mirrors. The exploratory replay script `scripts/eval_pjw_compact.py` is the exception: it can load the original extracted public modules when they are restored locally.

**中文。** [ATTRIBUTION.md](ATTRIBUTION.md) 列出了本项目复用或独立重写的公开 Kaggle Notebook、思路及许可证说明。`references/public_notebooks/` 和 `references/goodpjw_extracted/` 是仅供本地核对的公开 Notebook 镜像，已被 `.gitignore` 排除，不随仓库分发；原始链接见 ATTRIBUTION.md。主要代码位于 `src/`，不依赖这些镜像即可运行。少数复现公开原 Notebook 的探索脚本（如 `scripts/eval_pjw_compact.py`）需要把原公开模块下载/解压回本地 references 目录。
