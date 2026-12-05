# B 部分运行与产物

B 的流水线负责数据索引、SIFT 特征、词表训练、词袋编码和基线评估。实验设置、结果及六张插图见 [B 部分设计与实验](B部分_设计与实验.md)。

## 运行词袋基线

从项目根目录安装依赖并运行：

```powershell
python -m pip install -r requirements.txt
python -m scripts.baseline.run
```

基线使用 `data/oxford5k/images/` 和 `data/oxford5k/gt/`。`scripts/baseline/run.py` 顶部的 `TASKS`、`WORKERS`、`OVERWRITE` 和 `EXPERIMENTS` 控制执行步骤、并行进程、重算和消融。完整实验历史耗时约 30 分钟，特征、词表和编码产物可以续用。

| 步骤 | 说明 | 路径（相对 `data/baseline/`） |
|---|---|---|
| `index` | 解析标注、校验 ROI | `index/` |
| `extract` | 提取每张图片的 SIFT 特征 | `features/sift/` |
| `vocab` | 训练主实验和消融所用的词表 | `vocab/` |
| `encode` | 生成词袋矩阵 | `bow/` |
| `eval` / `experiments` | 基线与消融的查询级及汇总指标 | `results/` |

如果只需要给 A 生成 K=4096 的词表和 SIFT 特征，使用 [运行指南中的重建命令](C操作指南.md#生成特征和重建索引)。可选的 `plots.py` 在存在且安装 Matplotlib 时生成图表。报告引用的静态插图保存在 `docs/img/`。

## 产物格式

- `index/images.csv` 保存 `image_id`、`path`、`building` 和 `is_query_image`。图片路径可以是绝对路径或相对项目根目录的路径。
- `index/queries.csv` 保存官方查询 ID、图片 ID、原图像素 ROI 和标注数量。 `gt.json` 以查询 ID 为键，保存 `image_id`、`roi`、`building`、`good`、`ok`、`junk`、`positives`。 `dataset_stats.json` 保存数据统计与校验结果。
- `features/sift/<image_id>.npz` 保存 float32 的整图关键点 `kp[N,5]`、原始 `desc[N,128]` 和 JSON 元数据 `meta`。
- `vocab/sift_k<K>.npz` 保存 `centroids[K,128]` 和训练元数据 `meta`。
- `bow/sift_k<K>_p<power>.npz` 保存 L2 归一化的 TF-IDF 矩阵 `matrix`，以及 `idf`、`image_ids`、`counts`、`meta`。
- `results/` 中的 `*_per_query.csv` 和 `*_summary.json` 保存查询级与汇总指标，`experiments.csv`、`experiments.md` 和 `experiments_full.json` 保存消融结果。

直接调用 B 的词袋索引：

```python
from scripts.baseline.bow import BowIndex

index = BowIndex(k=1024, power=0.5).load()
hits = index.search_image("query.jpg", topk=20, roi=(136.5, 34.1, 648.5, 955.7))
```

重排链路的特征适配和桌面应用使用的检索接口见 [接口与数据格式](INTERFACE.md)。
