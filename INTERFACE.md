# 接口契约（v1.0，冻结日期 2026-12-04）

> 这份文件是全组唯一的接口事实来源。任何人要改签名或字段，先在群里说，改这里，改版本号。
> 三个人按这份文件并行开发；谁的实现没到位，就用 mock 顶上，不允许互相等。

| 角色 | 负责 | 本文档对应章节 |
|---|---|---|
| **A（你）** | 代码架构、检索核心、RANSAC 重排、实验参数 | 全部；接口由 A 定义与维护 |
| **B** | 数据构建、SIFT/ORB 特征、词典训练、评估脚本 | §2（提供方）、§5（评估数据） |
| **C** | GUI、系统集成、依赖整合、文档整合 | §4（消费方） |

---

## 1. 目录与文件归属

```
图像检索/
├─ config.py                # A  所有超参，禁止散落在代码里
├─ core/
│  ├─ utils.py              # A  读图（中文路径安全）、计时、日志、文件哈希
│  ├─ features.py           # B  ★占位已写：cv2.SIFT 优先，缺失时用 A 的兜底实现
│  ├─ vocab_tree.py         # A  ★已写：层次 k-means 训练 / 逐层下降分配
│  ├─ index.py              # A  ★已写：倒排索引构建 / 保存 / 加载 / 检索
│  ├─ verify.py             # A  ★已写：RANSAC + 弱几何一致性重排
│  └─ pipeline.py           # A  ★已写：retrieve() 总入口（C 只调这个）
├─ scripts/
│  ├─ build_features.py     # B  批量提特征（A 先提供可跑的版本）
│  ├─ build_vocab.py        # B  训练词表
│  ├─ build_index.py        # A  建倒排索引
│  ├─ make_mock.py          # A  造合成数据，B/C 没数据也能开发
│  └─ check_all.py          # A  一键自检：数据→词表→索引→检索→mAP
├─ eval/
│  ├─ evaluate.py           # B  mAP / Recall@k / 延迟
│  └─ ablations.py          # A  跑 A/B/C 三组消融，出表
├─ app/                     # C  Flask 界面与接口
├─ data/                    # 不进 Git：图片、特征、索引
└─ docs/                    # 文档、PPT、图片
```

**★ 表示文件已经存在且可运行。** A 负责的文件不要被别人改；B 负责的 `features.py` 接口已冻结，B 只需替换其中 `_extract_*` 的实现。

---

## 2. B → A 的契约（B 是提供方）

### 2.1 单图特征

```python
extract(img_path: str) -> (kp: np.ndarray[N,4] float32, desc: np.ndarray[N,128] float32)
# kp 列顺序固定：x, y, scale, angle(度，逆时针为正)
# 无特征时返回 (np.zeros((0,4), np.float32), np.zeros((0,128), np.float32))，不要返回 None
```

### 2.2 特征落盘（B 的 build_features.py 产出）

```
data/features/<img_id>.npz      # 键：kp(float32[N,4]), desc(float32[N,128])
```

- `img_id`：不含扩展名的文件名，如 `000123`。
- 描述子必须是 **L2 归一化后** 再存（A 的量化默认不再归一化，若未归一化请在群里说明）。
- 不允许出现 `object` 数组、pickle；`np.load` 必须能独立读取。

### 2.3 词表

```python
train_vocab(feature_dir, k=10, depth=2) -> str        # 返回 vocab.npz 路径
train_vocab_from_descs(descs: np.ndarray[M,128], k=10, depth=2) -> str
quantize(desc: np.ndarray[N,128]) -> np.ndarray[N] int32   # 词 id，范围 [0, V)
```

`vocab.npz` 的键（A 的 `VocabTree.load()` 依赖，不能改名）：

| 键 | 类型 | 含义 |
|---|---|---|
| `centers` | float32[V, 128] | 全部节点中心，按层-节点展平 |
| `offsets` | int32[V] | 每个节点的中心在 `centers` 中的起始行 |
| `children` | int32[V+1] | 第 i 个节点的子节点起始下标（最后一个元素 = V） |
| `k` / `depth` | int32 | 分支数 / 层数 |
| `n_desc` | int32 | 训练用了多少描述子 |

**若 B 觉得层次结构麻烦**：允许退化为“平铺 k-means”，即 `depth=1`，此时根节点就是唯一一层，`centers` 形状 `[k,128]`，接口完全不变。A 的 `VocabTree` 对两种形态都兼容。

### 2.4 不做的事

**B 不建倒排索引。** 术语澄清：B 给的是“特征 + 词表”（原料），A 用词表把特征翻译成词、建倒排表（索引），C 只调 `retrieve()`。索引不跨人传递。

---

## 3. A → C 的契约（C 是唯一消费方）

### 3.1 Python 函数（C 的 Flask 直接 import）

```python
from core.pipeline import retrieve, Retriever

r = Retriever.from_dir()               # 启动时调一次，别每个请求都建
results = r.retrieve(image_path, topk=20)   # 也可用模块级 retrieve(image_path, topk)
```

返回结构（**字段名冻结**）：

```json
{
  "query_id": "20261204-153001",
  "time_ms": 842,
  "data_source": "real",
  "results": [
    {"img_id": "000123", "url": "/static/images/000123.jpg",
     "score": 0.8731, "bow": 0.6420, "inliers": 156}
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `query_id` | str | 服务端生成，便于日志对账 |
| `time_ms` | int | 服务端总耗时 |
| `data_source` | `"real"` / `"mock"` | **C 的界面上必须显示**；mock 时提示“演示数据” |
| `score` | float | 融合分，0–1，降序 |
| `bow` | float | 词袋相似度（无重排时为空，填 0.0） |
| `inliers` | int | RANSAC 内点数（无重排时为 0） |

### 3.2 错误行为（C 必须按这个提示）

| 异常类型 | 触发 | C 的提示 |
|---|---|---|
| `MissingArtifactError` | 索引或词表缺失 | “索引不存在，请先运行 scripts/build_index.py” |
| `DataMismatchError` | 索引/词表/特征版本号或哈希不一致 | “索引与数据不匹配，请重建索引” |
| `BadImageError` | 上传文件不是可解码图片 | “请上传 jpg / png 图片” |
| `EmptyIndexError` | 索引为空 | “图库为空，请先入库” |

### 3.3 前端删除线

C 不读 `data/features/`、不读 `artifacts/`、不 import `core.index` 之外的任何内部模块。**C 只需要 `retrieve()` 和上面四个异常。**

---

## 4. 时间与资源预算（A 的实验参数默认值）

| 参数 | 默认 | 可选 | 说明 |
|---|---|---|---|
| `VOCAB_K` | 10 | 10 | 每层分支 |
| `VOCAB_DEPTH` | 2 | 1 / 2 / 3 | 2 层 = 100 词；3 层 = 1000 词 |
| `TOPK_RECALL` | 50 | 30 / 50 / 100 | 进入重排的候选数 |
| `VERIFY_TOPK` | 20 | 10 / 20 | 实际做 RANSAC 的候选数 |
| `RATIO` | 0.75 | 0.7 / 0.75 / 0.8 | Lowe ratio test |
| `RANSAC_ITERS` | 200 | 100 / 200 / 500 | 三对点估仿射 |
| `RANSAC_THRESH` | 6.0 px | 4 / 6 / 8 | 内点判定像素误差 |
| `WGC_MIN_SUPPORT` | 3 | 2 / 3 / 5 | 弱几何一致性最小支持度 |
| `MIN_INLIERS` | 4 | — | 少于该值视为未命中 |

**四天的现实值：`VOCAB_K=10, VOCAB_DEPTH=2`（100 个词）。** 不是我保守：100 词在 400 张图上召回就能用，10³ 词建表时间翻 10 倍但 mAP 只涨一点，四天不划算。文档里把“10⁴/10⁵ 词”写成“设计容量”，实验用 100 词，并解释原因——这是加分项，不是减分项。

---

## 5. 数据契约（B 负责数据，A 只认格式）

```
data/db/<img_id>.jpg               # 图库图片
data/query/<query_id>.jpg          # 查询图
data/relevance.json                # 标注，见下
```

`relevance.json`（A 的 evaluate.py 直接读，B 必须按此格式产出）：

```json
{
  "queries": {
    "q_0001": {"img": "query/q_0001.jpg", "relevant": ["000123", "000457"]},
    "q_0002": {"img": "query/q_0002.jpg", "relevant": ["000010"]}
  },
  "classes": {"000123": "landmark_01", "000457": "landmark_01"}
}
```

- `relevant` 只列**真正同一目标**的库图 id，不含 query 自身。
- `classes` 可选，用于算 Recall@k 之外的分组统计。

---

## 6. 变更记录

| 版本 | 日期 | 变更 | 人 |
|---|---|---|---|
| v1.0 | 2026-12-04 | 初版：冻结 `extract / train_vocab / quantize / retrieve` 与返回字段 | A |
