# 图像检索系统（Oxford5k）

SIFT + 词袋 + 倒排索引 + RANSAC 空间重排的实例检索系统。给一张图，返回库中
包含同一目标的其他图片。

- 不使用深度学习与预训练模型（课程要求）
- 可解释：每条结果都能追溯到具体的视觉词与几何内点
- 单机 CPU，无 GPU 依赖

> **仓库**：https://github.com/shw-sj/cv_2　**分支**：`A+B`
>
> 仓库提交代码、文档、`artifacts/vocab.npz` 与 `artifacts/index/`（37 MB）；
> `data/`（原图、特征、查询集）和 `b_code/data/` 不入库，需在本地准备。
> clone 下来约 43 MB，完整数据约 5 GB。

---

## 1. 目录结构

```
图像检索/
├─ README.md                 本文档
├─ config.py                 全部超参（路径、SIFT、词表、检索、验证）
├─ INTERFACE.md              接口契约（以代码为准）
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
├─ tools/                    一次性工具（不属于运行时链路）
│  ├─ run_b_extract.py       用 B 的函数单进程提特征 + 训词表
│  └─ adapt_b.py             B 的产物 → 本项目的特征 / 词表格式
│
├─ b_code/                   B 的代码与文档（原仓库；data/ 不入库）
│  ├─ bow.py / dataset.py / evaluate.py / run.py / config.py
│  ├─ docs/                  B 的设计文档与插图
│  └─ requirements-B.txt
│
├─ docs/
│  └─ A部分_设计与实验.md
│
├─ artifacts/
│  ├─ vocab.npz              K=4096 平铺词表
│  └─ index/                 倒排索引（37 MB，7 个文件）
│
└─ data/                     本地生成，不入库
   ├─ oxford5k/images/       5063 张原图
   ├─ oxford5k/gt/           220 个官方标注 txt
   ├─ db/                    5008 张库图（指向原图的硬链接）
   ├─ query/                 55 张查询图（硬链接）
   ├─ features/              5063 个适配后特征（rootSIFT，约 1.8 GB）
   └─ relevance.json         55 查询 / 2785 相关对（good∪ok）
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

索引由 A 构建；预构建的 `artifacts/index/` 随仓库提供，C 只调 `retrieve()`。

## 3. 从零跑通

> 以下命令在项目根目录执行；`python` 需带 `numpy` 与 `opencv-python`。
> Windows PowerShell 里把 `python` 换成你的解释器路径即可。

### 3.1 放数据

把 Oxford5k 的 `oxbuild_images`（5063 张 jpg）和 `gt_files_170407`（220 个 txt）
放到：

```
data/oxford5k/images/
data/oxford5k/gt/
```

### 3.2 划分库 / 查询

```bash
python -m scripts.make_oxford_split
```

生成 `data/db`、`data/query`、`data/relevance.json`。

### 3.3 生成 B 的特征与词表

让 B 的代码能找到图（Windows 用 junction，Linux / macOS 用 symlink）：

```bat
cmd /c mklink /J b_code\oxbuild_images data\oxford5k\images
cmd /c mklink /J b_code\gt_files_170407 data\oxford5k\gt
```

在 `b_code/run.py` 顶部把任务改成只跑需要的三步，并只训 K=4096：

```python
TASKS = ["index", "extract", "vocab"]
K_LIST = [4096]
```

然后：

```bash
cd b_code
python run.py
cd ..
```

产物：`b_code/data/index/`、`b_code/data/features/sift/`、`b_code/data/vocab/sift_k4096.npz`。

### 3.4 适配 + 建索引

```bash
python -m tools.adapt_b      # b_code/data → data/features + artifacts/vocab.npz
python -m scripts.build_index
```

`adapt_b.py` 会把 B 的原始 SIFT 做 rootSIFT 后写入 `data/features/`。
`artifacts/index/` 已随仓库提供；只有你改了 features 或 vocab 时，才需要
`build_index.py` 重新构建。

## 4. 常用命令

| 目的 | 命令 | 耗时 |
|---|---|---|
| 重建索引（一般不用） | `python -m scripts.build_index` | 约 4 分钟 |
| 评测（基线） | `python -m scripts.evaluate --no-rerank --recall 6000 --topk 6000` | 约 1 分钟 |
| 评测（重排） | `python -m scripts.evaluate --recall 6000 --topk 6000` | 约 6 分钟 |
| 单张查询 | 见下 | 约 1 秒 |

```python
from core.pipeline import Retriever
r = Retriever.from_dir()              # 启动时一次
out = r.retrieve("query.jpg", topk=20)
```

> `tools/check_build.py` 是 A 的本地自检脚本，未随仓库提交；验收以建索引 + 评测为准。

## 5. 指标（Oxford5k，55 查询）

| 配置 | mAP | P@10 | R@10 | p50 |
|---|---|---|---|---|
| K=4096 纯词袋 | 0.2892 | 0.4673 | 0.2075 | 82 ms |
| K=4096 + RANSAC | **0.3204** | **0.5018** | **0.2179** | 818 ms |

### 5.1 怎么验收（从便宜到贵）

| 层级 | 命令 | 通过标准 |
|---|---|---|
| 1 索引 | 仓库已带 `artifacts/index/`；重建才跑 `build_index` | 5063 张图，约 37 MB |
| 2 基线 | `python -m scripts.evaluate --no-rerank --recall 6000 --topk 6000` | 55 查询，mAP 0.2892 ±0.005 |
| 3 重排 | `python -m scripts.evaluate --recall 6000 --topk 6000` | mAP 0.3204 ±0.005，比基线高 |
| 4 定性 | 自己拿一张图调 `retrieve()` | 同目标排前面，inliers > 0，分数降序 |

延迟数字依赖机器（p50 差一两百毫秒正常）；mAP / P@10 / R@10 在同样的 55 查询和
同一份索引上应当逐位复现。重提特征或换 OpenCV 版本后要重新跑一遍，不要复用旧数字。

## 6. 磁盘占用与入库策略

| 项 | 大小 | 是否入库 |
|---|---|---|
| `data/oxford5k/images` | 1.9 GB | ❌ 本地数据，原图唯一副本 |
| `data/features` | 1.8 GB | ❌ 本地生成，检索要用 |
| `data/db`、`data/query` | 1.85 GB | ❌ 可由 `make_oxford_split` 重建 |
| `b_code/data` | 3.5 GB | ❌ 本地生成，运行时不读；重训词表时才用 |
| `artifacts/vocab.npz` | 1.8 MB | ✅ 入库（K=4096 词表） |
| `artifacts/index` | 37 MB | ✅ 入库（预构建索引） |

## 7. 常见问题

**clone 后没有 `data/`**：仓库不含图片和特征（`artifacts/index/` 已带）。
按第 3 节放 Oxford5k 原图与 GT，再跑 `make_oxford_split` →
B 的特征 / 词表 → `adapt_b`；index 已有，改了 features 才重建。
注意：index 在、features 缺失时 `Retriever.from_dir()` 会抛
`DataMismatchError`（不会回退 mock）；只做界面联调用 `USE_MOCK=1`。

**用错解释器**：换成没装 OpenCV 的 Python，查询特征会退回内置迷你 SIFT，
与 B 的词表不匹配，结果全乱。确认 `Retriever.from_dir().info()` 里
`data_source` 是 `real`。

**用户上传的是库里的图**：它会以 score≈1.0 排第一。界面应标注“已在库中”。

**结果里的图片 404**：索引包含 5063 张（含 55 张查询图），静态目录要覆盖
`data/db` 与 `data/query`，或直接挂 `data/oxford5k/images`。

**索引与词表不匹配**：加载时抛 `DataMismatchError`，跑
`python -m scripts.build_index` 重建。

**`b_code/data` 能删吗**：运行时不读，可以删；但重训词表、重跑 B 的评估或
`tools/adapt_b.py` 需要它，删了按 3.3 重建。
