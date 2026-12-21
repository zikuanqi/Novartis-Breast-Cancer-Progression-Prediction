# Data / 数据

**English.** The official Kaggle competition files are **not redistributed in this repository**. Download them from the competition Data page after accepting its rules:

```bash
kaggle competitions download -c novartis-breastcancer -p data/raw
python -c "import zipfile; zipfile.ZipFile('data/raw/novartis-breastcancer.zip').extractall('data/raw')"
```

Expected files: `train.csv`, `test.csv`, `sample_submission.csv`, `train/{VS,ECOG,ECG,QS1,QS2,PriorMED,PriorRAD,PriorSUR}.csv`, and the matching `test/` tables. The local `test.csv` contains six synthetic placeholder rows for code debugging; the hidden evaluation cohort replaces them during rerun.

**中文。** 官方 Kaggle 竞赛数据**不随本仓库分发**。接受竞赛规则后，请使用上面的命令从竞赛 Data 页面下载并解压到 `data/raw/`。本地 `test.csv` 只有 6 行合成占位患者用于调试；正式评分时 Kaggle 会替换为隐藏测试队列。

See also: [reports/official_pages/data-description.txt](../reports/official_pages/data-description.txt) and [README](../README.md).
