# 成员 B 部分：SIFT + 词袋图像检索

这份代码负责查全链路的**前半段**：建库、提特征、训词典、编码成 BoW 向量、算 mAP。
检索排序的**后半段**（倒排索引加速、RANSAC 空间重排）在成员 A 那边；界面在成员 C 那边。

- 报告（设计思路与实验）：`docs/B部分_设计与实验.md`
- 本文档：怎么跑、产物长什么样、A 和 C 怎么接

数据规模：5063 张图、55 个查询、2840 个正样本（平均 51.6 个/查询）、11 类建筑。

---

## 1. 文件

| 文件                   | 行数 | 作用                          |   是否提交   |
| ---------------------- | ---: | ----------------------------- | :----------: |
| `config.py`          |   79 | 所有路径与参数                |      是      |
| `dataset.py`         |  282 | 解析标注、建索引、读图        |      是      |
| `bow.py`             |  473 | SIFT、词典、BoW、`BowIndex` |      是      |
| `evaluate.py`        |  207 | AP / mAP / P@K / R@K          |      是      |
| `run.py`             |  326 | 流水线入口（点运行即可）      |      是      |
| `plots.py`           |  161 | 只画图，指标不依赖它          | **否** |
| `requirements-B.txt` |   — | 依赖清单                      |      是      |
| `docs/B部分_设计与实验.md` |   — | 设计文档（约 2000 字）   |      是      |
| `docs/img/*.png`     |   — | 文档引用的 6 张插图           |      是      |

没有命令行参数。所有开关都是 `run.py` 顶部的常量。

文档插图放在 `docs/img/`，文档里用 `img/xxx.png` 相对路径引用；`results/` 被 `.gitignore` 忽略也不影响报告显示。

---

## 2. 运行

```powershell

python run.py            # IDE 里直接点运行也一样
```

需要目录里已有 `oxbuild_images/`（5063 张 jpg）和 `gt_files_170407/`（55×4 个 txt）。

运行哪个步骤，改 `run.py:43` 的 `TASKS`：

```python
TASKS = ["index", "extract", "vocab", "encode", "eval", "experiments"]
```

| 步骤            | 产物                             |   首次耗时 | 说明                                       |
| --------------- | -------------------------------- | ---------: | ------------------------------------------ |
| `index`       | `data/index/` 4 个文件         |      0.3 s | 解析标注、校验 ROI                         |
| `extract`     | `data/features/sift/*.npz`     | 3 分 14 秒 | 16 进程，26.1 张/秒                        |
| `vocab`       | `data/vocab/sift_k*.npz`       |      21 分 | 5 份词典：K=256/1024/4096/8192 + 原始 SIFT |
| `encode`      | `data/bow/sift_k*_p*.npz`      |     5 分 20 秒 | 5 份矩阵，消融需要，缺一不可               |
| `eval`        | `results/sift_k1024_roi_*`     |        3 s | 主方案指标                                 |
| `experiments` | `results/experiments.*`        |       26 s | 8 组消融                                   |

首次完整跑约 **30 分钟**；产物齐全后再点一次约 **40 秒**（自动跳过已有产物）。
只想快速看到指标时把 `K_LIST = [1024]`、`TASKS` 去掉 `experiments`，约 **6 分钟**。

常用开关：

```python
WORKERS = 16        # 进程数
LIMIT = None        # 调试时改 200，只跑前 200 张
K_LIST = [1024]     # 只想快速验证时只训一个 K
OVERWRITE = False   # True = 强制重算
FIGURES = True      # False = 不出图（plots.py 缺失时也会自动跳过）
```

---

## 3. 产物格式

### 3.1 `data/index/`

`images.csv`：`image_id, path, building, is_query_image`

`queries.csv`：`query_id, image_id, x1, y1, x2, y2, building, n_good, n_ok, n_junk, n_positives`
ROI 坐标是**左上原点**，`(x1, y1)` 左上、`(x2, y2)` 右下。

`gt.json`：`query_id -> {image_id, roi, building, good, ok, junk, positives}`
`positives = good ∪ ok`，`junk` 排序时要剔除。

`dataset_stats.json`：总数、每类建筑的图像/查询/正样本数、协议说明。

### 3.2 `data/features/sift/<image_id>.npz`

| 键       | 形状 / 类型         | 含义                                                |
| -------- | ------------------- | --------------------------------------------------- |
| `kp`   | `[N,5]` float32   | `x, y, size, angle, response`，**整图坐标** |
| `desc` | `[N,128]` float32 | SIFT 原始描述子（L2 未归一化）                      |
| `meta` | JSON 字符串         | `params / width / height / n_kp / time_ms / roi`  |

一图一个文件，加载就是 `np.load(path)`。

### 3.3 `data/vocab/sift_k<K>.npz`

`centroids [K,128]`、`meta`（`k, n_descriptors, n_iter, final_inertia, time_s`）。

### 3.4 `data/bow/sift_k<K>_p<power>.npz`

| 键            | 形状                  | 含义                             |
| ------------- | --------------------- | -------------------------------- |
| `matrix`    | `[N_db, K]` float32 | 每行一个 L2 归一化的 tf-idf 向量 |
| `idf`       | `[K]`               | `log(N/df)`                    |
| `image_ids` | `[N_db]`            | 与 `matrix` 行一一对应         |
| `counts`    | `[N_db, K]` int32   | 原始词频（调试用）               |
| `meta`      | JSON                  | 编码参数与统计                   |

### 3.5 `results/`

- `experiments.csv / .md / _full.json`：8 组消融
- `sift_k1024_roi_per_query.csv`：每个查询的 AP
- `sift_k1024_roi_summary.json`：mAP / P@K / R@K / 按建筑分解
- `report_sift_k1024_roi.md`：便于粘贴的表格
- `*.png`：关键点、词典收敛、词频、PR 曲线、检索示例、消融对比

### 3.6 `docs/img/`

文档里引用的 6 张图：`fig_kp_sift.png`、`fig_vocab_inertia_sift_k1024.png`、`fig_word_usage_sift_k1024.png`、`sift_k1024_roi_pr.png`、`sift_k1024_roi_examples.png`、`fig_exp_compare.png`，文档用 `img/xxx.png` 相对路径引用。重跑后如果想刷新这些图，手动从 `results/` 复制同名文件覆盖即可。

---

## 4. 给成员 A：重排接口

### 4.1 粗排

```python
import bow

idx = bow.BowIndex(k=1024, power=0.5).load()      # 加载 BoW 矩阵 + 词典，1 秒内
vec = idx.encode_image("oxbuild_images/all_souls_000013.jpg",
                       roi=(136.5, 34.1, 648.5, 955.7))
hits = idx.search(vec, topk=100, exclude=["all_souls_000013"])   # [(image_id, cosine), ...]
```

也可以直接给查询 id（内部会按 `gt.json` 裁 ROI）：

```python
vec  = idx.encode_query_id("all_souls_1")
hits = idx.search(vec, topk=100, exclude=[gt["all_souls_1"]["image_id"]],
                  ignore=gt["all_souls_1"]["junk"])
```

- `idx.score(vec)` 返回与**全库**的余弦相似度数组（`[N_db]`），自己做倒排加速时用这个。
- `search` 用 `np.argpartition`，5063 张全比对约 1 ms，直接暴力扫就够快。
- `search` **不会自动排除查询图自身**：不传 `exclude` 时，如果查询图在库里，它会以相似度
  1.0 排在第一位。协议要求剔除，所以算 mAP 时必须传 `exclude=[查询图 id]`。

### 4.2 拿关键点做 RANSAC

```python
import bow, dataset

gt = dataset.load_json(dataset.config.GT_JSON)

# 查询侧：必须按 ROI 现提，且不能缩图
q = bow.extract_from_path(dataset.ImageIndex.load().abs_path(gt["all_souls_1"]["image_id"]),
                          roi=gt["all_souls_1"]["roi"], max_side=None)
q_kp, q_desc = q["kp"][:, :2], q["desc"]        # [Nq,2] float32

# 库图侧：直接读存档
kp, desc, _ = bow.load_features(bow.feature_path("all_souls_000002"))
c_kp = kp[:, :2]                                 # [Nc,2]，整图坐标
```

**坐标必须对齐**：查询侧是 ROI 裁剪后的坐标，库图侧是整图坐标，配准前要给库图或查询加偏移：

```python
x1, y1 = gt["all_souls_1"]["roi"][:2]
c_kp = c_kp + np.array([x1, y1], dtype=np.float32)   # 换到同一个参考系
```

这一步漏了，RANSAC 会一个内点都找不到，症状是"重排后 mAP 反而下降"。

匹配建议：`cv2.BFMatcher(cv2.NORM_L2)` + `knnMatch(k=2)` + ratio test 0.75，
描述子用 `bow.root_sift(desc)` 与查询侧保持一致（查询侧提取时若传 `ROOT_SIFT` 语义，
用 `bow.counts_from_descriptors` 同一套归一化即可）。

### 4.3 评估

```python
import dataset, evaluate

gt = dataset.load_json(dataset.config.GT_JSON)
rec = gt["all_souls_1"]
ap, hits = evaluate.average_precision(ranked_ids, rec["positives"])   # 已剔除 junk 的排序列表
p10 = evaluate.precision_at(ranked_ids, rec["positives"], 10)
r10 = evaluate.recall_at(ranked_ids, rec["positives"], 10)
```

排序前要剔除查询图自身与 `rec["junk"]`（`evaluate.rank_scores` 已封装）。

粗排基线（K=1024）：**mAP 0.2145 / P@10 0.3782 / R@10 0.1282**，重排后应该高于这个数。

### 4.4 建议的模块签名

```python
def rerank(query_id: str, candidates: list[str], topk: int = 20) -> list[tuple[str, float]]:
    """对粗排候选做几何校验，返回重排后的 [(image_id, 新分数), ...]。"""
```

这样可以直接接 `candidates = [iid for iid, _ in hits]`。

---

## 5. 给成员 C：界面接口

```python
import bow, dataset

idx = bow.BowIndex(k=1024, power=0.5).load()       # 启动时加载一次
img_index = dataset.ImageIndex.load()              # image_id -> 绝对路径

hits = idx.search_image(user_path, topk=20)        # 用户拖进来的图
for image_id, score in hits:
    path = img_index.abs_path(image_id)            # 用来显示缩略图
```

- 用户在界面上框选 ROI 时，把 `roi=(x1, y1, x2, y2)`（**左上原点**）传给 `search_image`。
- 如果用户拖进来的图**本身就是库里的图**，它会以相似度 1.0 排第一；界面上要么过滤掉，
  要么在标题上标注"该图就在库中"。
- 只依赖 `bow.py` / `dataset.py` / `config.py`，**不需要** `plots.py`、matplotlib。
- 冷启动：加载 + 建索引约 1 秒（`matrix` 21 MB）；单张查询编码约 0.1 秒。
- 想显示"检索到第几张"，`score` 就是余弦相似度，可直接当相关度百分比。

---

## 6. 数据怎么给队友

**不要传 `data/`**（3.5 GB 特征 + 0.6 GB BoW），对方跑 `TASKS=["index","extract"]` 三分十秒就有一份
一模一样的；传 5 个 py + 本文档 = 80 KB，微信直接发。

对方需要原始数据 `oxbuild_images/`（1.89 GB）和 `gt_files_170407/`（0.1 MB）。

---

## 7. 常见坑

1. **中文路径**：`cv2.imread` 遇到含中文的路径会静默返回 `None`（不报错）。
   本项目的 `dataset.imread` 已做回退（`np.fromfile` + `cv2.imdecode`），别绕过它直接调 `cv2.imread`。
2. **`max_side`**：库图提取时 `MAX_SIDE=None`（原图）。查询也必须用原图分辨率，
   否则关键点尺度对不上、检索分数异常低。
3. **rootSIFT 只能开一次**：编码路径由 `counts_from_descriptors` 统一施加；
   `load_features` 默认 `root_sift_flag=False` 就是为此，别再叠一次开方（会让库端和查询端差一个开方）。
4. **junk 与自身**：Oxford5k 协议要求排序时剔除查询图自身和 `junk`，否则 mAP 会算错。
5. **多进程**：worker 里已 `cv2.setNumThreads(1)`，避免 16 进程 × OpenCV 内部线程把机器压死。
6. **词典 K 与 BoW 文件要配套**：`BowIndex(k=4096)` 需要 `sift_k4096_p0.5.npz` 和 `sift_k4096.npz`，
   否则 `load()` 会报文件不存在。

---

## 8. 复现数字

主方案（SIFT 1500 点 / K=1024 / rootSIFT / α=0.5 / ROI 查询）：

|    mAP |    P@5 |   P@10 |   R@10 | 中位首个正样本排名 |
| -----: | -----: | -----: | -----: | -----------------: |
| 0.2145 | 0.4473 | 0.3782 | 0.1282 |                1.0 |

消融：

| 配置              |    mAP |
| ----------------- | -----: |
| K=256             | 0.0755 |
| K=1024（主方案）  | 0.2145 |
| K=4096            | 0.2961 |
| K=8192            | 0.3054 |
| 不用 rootSIFT     | 0.2206 |
| α=1（tf 不取幂） | 0.1813 |
| 整图查询          | 0.2742 |
| K=4096 + 整图查询 | 0.3219 |

---

## 9. 环境

`numpy>=1.24`、`opencv-python>=4.8`；出图另需 `matplotlib>=3.7`。
刻意不依赖 scikit-learn / scipy / tqdm——k-means 与评估指标全用 numpy 手写（142 行）。
