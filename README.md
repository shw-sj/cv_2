# 图像检索系统（Oxford5k）

SIFT + 词袋 + 倒排索引 + RANSAC 空间重排的实例检索系统。给一张图，返回库中
包含同一目标的其他图片。

- 不使用深度学习与预训练模型（课程要求）
- 可解释：每条结果都能追溯到具体的视觉词与几何内点
- 单机 CPU，无 GPU 依赖

---

## 1. 目录结构

```
图像检索/
├─ README.md                 本文档
├─ config.py                 全部超参（路径、SIFT、词表、检索、验证）
├─ INTERFACE.md              接口契约（部分内容已被实现取代，以代码为准）
│
├─ core/                     A：检索核心（库，不含命令行）
│  ├─ features.py            SIFT 提取（cv2 优先，无 OpenCV 时用内置兜底）
│  ├─ vocab_tree.py          层次 / 平铺 k-means 词表
│  ├─ index.py               倒排索引：构建、校验、存取
│  ├─ search.py              tf-idf 打分、top-k
│  ├─ verify.py              同词匹配 + ratio + WGC + RANSAC
│  ├─ pipeline.py            retrieve() 总入口（C 只调这个）
│  └─ utils.py               读图（中文路径安全）、哈希、日志、异常
│
├─ scripts/                  A：命令行入口
│  ├─ build_index.py         特征 + 词表 → artifacts/index/
│  ├─ evaluate.py            mAP / P@10 / R@10 / 延迟
│  └─ make_oxford_split.py   原图 + GT → data/db、data/query、relevance.json
│
├─ tools/                    一次性工具（不属于交付链路）
│  ├─ run_b_extract.py       用 B 的函数单进程提特征 + 训词表
│  ├─ adapt_b.py             B 的产物 → 本项目的特征/词表格式
│  └─ check_build.py         建库自检（13 项）
│
├─ b_code/                   B 的仓库（原样克隆，不改源码）
│  ├─ bow.py / dataset.py / evaluate.py / run.py / config.py
│  ├─ docs/                  B 的设计文档与插图
│  ├─ oxbuild_images         → data/oxford5k/images（junction）
│  ├─ gt_files_170407        → data/oxford5k/gt（junction）
│  └─ data/                  B 生成的词表（特征可删，见第 5 节）
│
├─ data/
│  ├─ oxford5k/images/       5063 张原图（唯一副本）
│  ├─ oxford5k/gt/           220 个官方标注 txt
│  ├─ db/                    5008 张库图（指向原图的硬链接）
│  ├─ query/                 55 张查询图（硬链接）
│  ├─ features/              5063 个适配后特征（rootSIFT，1.8 GB）
│  └─ relevance.json         55 查询 / 2785 相关对（good∪ok）
│
└─ artifacts/
   ├─ vocab.npz              K=4096 平铺词表
   ├─ index/                 倒排索引（37 MB，7 个文件）
   └─ eval/                  评测输出（预留）
```

## 2. 数据流

```
图片 ──B: SIFT──> features/*.npz ──B: k-means──> vocab.npz
                                      │
                     A: 量化 + 建倒排  ▼
                              artifacts/index/
                                      │
查询图 ──ROI 裁剪──> SIFT ──> 召回 top-N ──> RANSAC 重排 ──> JSON ──> C 的界面
```

索引不跨人传递：B 给“特征 + 词表”，索引由 A 构建，C 只调 `retrieve()`。

## 3. 常用命令

解释器统一用装了 OpenCV 的 **Python 3.13**：

```powershell
$py = "C:\Users\20472\AppData\Local\Programs\Python\Python313\python.exe"
cd G:\图像检索
```

| 目的 | 命令 | 耗时 |
|---|---|---|
| 自检 | `& $py -m tools.check_build` | 5 秒 |
| 建索引 | `& $py -m scripts.build_index` | 4 分钟 |
| 评测（基线） | `& $py -m scripts.evaluate --no-rerank --recall 6000 --topk 6000` | 1 分钟 |
| 评测（重排） | `& $py -m scripts.evaluate --recall 6000 --topk 6000` | 6 分钟 |
| 单张查询 | 见下 | 1 秒 |

```python
from core.pipeline import Retriever
r = Retriever.from_dir()              # 启动时一次
out = r.retrieve("query.jpg", topk=20)
```

## 4. 指标（Oxford5k，55 查询）

| 配置 | mAP | P@10 | R@10 | p50 |
|---|---|---|---|---|
| K=4096 纯词袋 | 0.2892 | 0.4673 | 0.2075 | 82 ms |
| K=4096 + RANSAC | **0.3204** | **0.5018** | **0.2179** | 818 ms |

### 4.1 怎么验收（从便宜到贵）

| 层级 | 命令 | 通过标准 |
|---|---|---|
| 1 自检 | `& $py -m tools.check_build` | 13/13 项，3–5 秒 |
| 2 基线 | `& $py -m scripts.evaluate --no-rerank --recall 6000 --topk 6000` | 55 查询，mAP 0.2892 ±0.005 |
| 3 重排 | `& $py -m scripts.evaluate --recall 6000 --topk 6000` | mAP 0.3204 ±0.005，比基线高 |
| 4 定性 | 自己拿一张图调 `retrieve()` | 同目标排前面，inliers > 0，分数降序 |

自检的顺序是“环境 → 数据 → 特征 → 词表 → 索引 → 同源 → 装配 → 单查询 →
库内自查 → 异常”，任一项失败即停并给出原因，不会掩盖后面的真问题。

延迟数字依赖机器（p50 差一两百毫秒正常）；mAP / P@10 / R@10 在同样的 55 查询和
同一份索引上应当逐位复现，对不上说明代码或数据被改过，不要只看“能查出图”就收工。

## 5. 磁盘占用与可删项

| 项 | 大小 | 能否删 |
|---|---|---|
| `data/oxford5k/images` | 1.9 GB | ❌ 原图唯一副本（db/query 是它的硬链接） |
| `data/features` | 1.8 GB | ❌ 检索时要用 |
| `b_code/data/features` | 3.5 GB | ⚠️ 只在重训词表时需要，可删 |
| `b_code/data/vocab` | 3 MB | ❌ 词表来源 |
| `artifacts/index` | 37 MB | ❌ 检索要用 |
| `oxbuild_images.tgz` | 1.9 GB | ⚠️ 备份，删除需要重启（句柄占用） |

## 6. 常见问题

**用错解释器**：换成没装 OpenCV 的 Python，查询特征会退回内置迷你 SIFT，
与 B 的词表不匹配，结果全乱。认出方法：`tools.check_build` 里“检索器装配”
仍显示 real，但查询分数异常低。

**用户上传的是库里的图**：它会以 score≈1.0 排第一。界面应标注“已在库中”。

**结果里的图片 404**：索引包含 5063 张（含 55 张查询图），静态目录要覆盖
`data/db` 与 `data/query`，或直接挂 `data/oxford5k/images`。

**索引与词表不匹配**：加载时抛 `DataMismatchError`，跑 `build_index` 重建。
