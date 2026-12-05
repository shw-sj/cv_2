# 接口与数据格式

## 检索入口

```python
from core.pipeline import Retriever

retriever = Retriever.from_dir(auto_mock=False)
result = retriever.retrieve("data/oxford5k/images/all_souls_000013.jpg",
                            topk=20, roi=(136.5, 34.1, 648.5, 955.7))
```

运行期间复用同一个 `Retriever`。 `roi` 是可选的原图左上原点坐标 `(x1, y1, x2, y2)`。传入 ROI 后，查询特征在裁剪图上提取，并将关键点平移回原图坐标系。已有描述子可用 `retrieve_desc(desc, kp, topk)`。模块级 `retrieve(image_path, topk=20, roi=None)` 每次都会重新加载索引。

```json
{
  "query_id": "20261205-122001",
  "time_ms": 818,
  "data_source": "real",
  "results": [
    {
      "img_id": "all_souls_000002",
      "url": "/static/images/all_souls_000002.jpg",
      "score": 0.96,
      "bow": 0.88,
      "inliers": 1200
    }
  ]
}
```

| 字段 | 含义 |
|---|---|
| `query_id` | 本次调用的时间戳。官方标注另有查询 ID，如 `all_souls_1` |
| `time_ms` | 特征提取、召回与重排耗时，单位毫秒 |
| `data_source` | `real` 或 `mock` |
| `img_id` / `url` | 不含扩展名的图片 ID，以及供调用方使用的相对 Web 路径 |
| `score` / `bow` | 结果分和词袋相似度 |
| `inliers` | 通过提权阈值的候选的几何内点数，其余候选返回 0 |

以 `results` 的数组顺序为准。达到内点阈值的候选按照内点数提前，剩余候选保持词袋顺序。调用方评测时按查询标注排除自身和 `junk`。Tkinter 界面通过本地路径打开查询图片。

| 异常 | 常见原因 |
|---|---|
| `MissingArtifactError` | 词表、索引或特征文件缺失 |
| `DataMismatchError` | 词表哈希或索引版本不匹配，或索引中有图缺少特征 |
| `BadImageError` | 输入文件不存在、无法解码或超过大小限制 |
| `EmptyIndexError` | 索引没有有效条目 |

`Retriever.from_dir()` 默认允许在词表或索引缺失时回退到模拟数据。桌面界面传入 `auto_mock=False`，显式设置 `USE_MOCK=1` 时使用模拟检索。

## 离线产物

- B 的 `data/baseline/features/sift/<img_id>.npz` 包含 `kp[N,5]`（`x, y, size, angle, response`）、原始 SIFT `desc[N,128]` 和 `meta`。
- `scripts.adapt_b` 将 B 的关键点保留前四列，对描述子应用 rootSIFT，输出 A 使用的 float32 数组 `kp[N,4]` 和 `desc[N,128]`。
- B 的词表包含 `centroids[K,128]` 和 `meta`。`scripts.adapt_b` 转换为 `VocabTree` 原生格式，支持用 `VocabTree.load()` 加载，再用 `assign(desc)` 取得视觉词 ID。
- 倒排索引用 `InvertedIndex.load()` 读取，加载时检查格式版本和词表哈希。特征文件名以索引中的图片 ID 为准。

## 标注

`core.oxford.load_queries()` 从 `<query_id>_query.txt` 读取图片 ID 和 ROI，同组 `_good.txt`、`_ok.txt`、`_junk.txt` 提供该次查询的相关性标注。图像 ID 统一去掉 `oxc1_` 前缀和图片扩展名。

历史评估可读取 `scripts.make_oxford_split` 生成的 `data/relevance.json`。其中 `queries` 以查询图片 ID 为键，记录 `img`、`roi`、`relevant`、`junk`。 `classes` 保存库图分类。

[返回项目文档索引](../README.md)
