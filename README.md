# Oxford5k 对象图像检索

用 SIFT、视觉词袋、倒排索引和 RANSAC 空间重排检索同一地标的照片。桌面界面可选择 Oxford5k 的官方查询图，预览标注选区、查看排名，并现场计算 AP 和 mAP。全流程在 CPU 上运行，纯传统方法，不依赖深度学习或预训练模型。

## 结果

| 指标 | 值 | 说明 |
|---|---:|---|
| mAP（Oxford 梯形） | **0.3160** | 界面口径，`--ap-mode oxford` |
| mAP（标准 AP） | 0.3204 | 命令行默认，`--ap-mode standard` |
| P@10 | 0.5018 | 与 AP 积分方式无关 |
| R@10 | 0.2179 | 同上 |
| 单次查询 p50 | 1.26 s | 随机器波动，其中几何验证约占 89% |

配置：SIFT 1500 点 / K=4096 词表 / 召回后验证前 20 个候选 / 融合权重 0.35 + 0.65。

两个 mAP 只差 PR 曲线的积分方式（梯形 vs 阶梯），结论完全一致。选哪个口径、怎么切换见[评测口径](#评测口径)。

## 环境

Python 3.10 或更新版本。首次运行时，在项目根目录安装依赖。

```powershell
python -m pip install -r requirements.txt
python -m tkinter   # 能弹出窗口说明 Tkinter 正常
```

依赖只有 `numpy`、`opencv-python`、`Pillow` 三个第三方包，界面另外用到标准库 `Tkinter`。

## 数据准备

| 路径 | 内容 | 来源 |
|---|---|---|
| `data/oxford5k/images/` | 5063 张 JPG 原图 | 下载 `oxford5k.tar.gz` |
| `data/oxford5k/gt/` | 55 组官方标注，每组 `query` / `good` / `ok` / `junk` 四个 txt | 下载 `gt_files_170407.tgz` |
| `data/features/` | 5063 个适配后的 NPZ（rootSIFT），与索引配套 | 「从零复现」第 2 步生成 |
| `data/baseline/` | B 的 SIFT 特征（约 4.17 GB）、词表和 BoW 编码 | 第 1 步（或 `scripts.baseline.run`）生成 |
| `artifacts/vocab.npz` | K=4096 词表 | 随仓库提供，也可由第 2 步重建 |
| `artifacts/index/` | 倒排索引 7 个文件（37.3 MiB） | 随仓库提供，也可由第 3 步重建 |

原图和标注可从 [Oxford Buildings 数据页](https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/) 获取：`oxford5k.tar.gz`（5063 张图）和 `gt_files_170407.tgz`（55 组标注）。

### 0 把压缩包摆成项目要的目录

两个包解压后都会**多套一层目录**（`oxford5k/`、`gt_files_170407/`），而代码要求 `*.jpg` 和 `*_query.txt` 直接在目录根下。在项目根目录执行：

```powershell
New-Item -ItemType Directory -Force data\oxford5k\images, data\oxford5k\gt | Out-Null

tar -xzf .\oxford5k.tar.gz       -C data\oxford5k\images
tar -xzf .\gt_files_170407.tgz   -C data\oxford5k\gt

# 摊平多出来的那一层（没有这一层时这两行会自动跳过）
if (Test-Path data\oxford5k\images\oxford5k) {
    Get-ChildItem data\oxford5k\images\oxford5k\*.jpg | Move-Item -Destination data\oxford5k\images
    Remove-Item data\oxford5k\images\oxford5k -Recurse
}
if (Test-Path data\oxford5k\gt\gt_files_170407) {
    Get-ChildItem data\oxford5k\gt\gt_files_170407\*.txt | Move-Item -Destination data\oxford5k\gt
    Remove-Item data\oxford5k\gt\gt_files_170407 -Recurse
}
```

摆好之后先核对数量，对不上就先别往下走：

```powershell
(Get-ChildItem data\oxford5k\images\*.jpg).Count       # 应为 5063
(Get-ChildItem data\oxford5k\gt\*_query.txt).Count     # 应为 55
(Get-ChildItem data\oxford5k\gt\*.txt).Count           # 应为 220（55 组 × query/good/ok/junk）
```

`data/oxford5k/gt/` 里应该是 `all_souls_000000_query.txt`、`all_souls_000000_good.txt` 这样的平铺文件，不能再有子目录。

磁盘预留 10 GB 以上：图片 + `data/baseline/features` 原始特征（约 4.17 GB）+ 适配后的 `data/features` + 索引（39 MB）。

`data/` 不进仓库。复制项目到另一台电脑时，图片、标注和 `data/features/` 要一并带上——只有 `artifacts/` 是跑不起来的，缺特征会退化成 mock 演示数据。已有数据可以用 `--images` 和 `--gt` 指向别处。默认从 `data/features/` 读特征，也兼容项目根目录的 `features/`。

`artifacts/` 已随项目提供，所以数据齐全时可以直接跳过下面所有训练步骤；要重新提特征或换词表，才需要走「从零复现」那一节。

## 快速开始

在 VS Code 中打开项目根目录的 [main.py](main.py)，点击右上角的 **运行 Python 文件**；也可以在项目根目录执行：

```powershell
python main.py
```

启动后先确认用的是真实数据而不是演示数据：

```powershell
python -c "from core.pipeline import Retriever; print(Retriever.from_dir(auto_mock=False).info())"
```

应输出 `data_source='real'`、5063 张图片、4096 个视觉词。如果抛 `MissingArtifactError`，说明 `artifacts/` 或 `data/features/` 不完整，按下一节重建。

## 从零复现（数据就位后约 25 分钟）

前提：按上一节把 `data/oxford5k/images/` 和 `data/oxford5k/gt/` 摆好，数量核对通过。

| 步骤 | 命令 | 产物 | 参考耗时 |
|---|---|---|---|
| 1 特征 + 词表 | `python -m scripts.run_b_extract --k 4096` | `data/baseline/features/sift/`、`data/baseline/vocab/sift_k4096.npz` | 约 15 分钟 |
| 2 适配 | `python -m scripts.adapt_b --overwrite` | `data/features/`、`artifacts/vocab.npz` | 1–3 分钟 |
| 3 建索引 | `python -m scripts.build_index` | `artifacts/index/`（7 文件） | 约 4 分钟 |
| 4 评测 | `python -m scripts.evaluate --gt data/oxford5k/gt --ap-mode oxford` | 终端输出 mAP / P@10 / R@10 / p50 / p95 | 约 2 分钟 |

```powershell
python -m scripts.run_b_extract --k 4096
python -m scripts.adapt_b --overwrite
python -m scripts.build_index
python -m scripts.evaluate --gt data/oxford5k/gt --ap-mode oxford
```

四步的成功判据：

- **第 1 步**：末尾打印「词表完成」。这一步是单进程，提 5063 张特征约 10 分钟（随机器波动），k-means 训练 K=4096 约 5 分 43 秒。特征文件已存在时会打印「特征已齐备，跳过提取」，只补词表。跑完 `data/baseline/features/sift/` 下应有 5063 个 npz。
- **第 2 步**：打印词表哈希和「转换 5063 张」。这一步把 B 的原始描述子做 L1 → sqrt → L2 的 rootSIFT 变换，并压成 `kp[N,4] + desc[N,128]`。跑完 `(Get-ChildItem data\features\*.npz).Count` 应为 5063。
- **第 3 步**：打印
  ```
  图片      5063
  词表      4096 词
  倒排项    4,874,062
  索引体积  37.3 MB
  耗时      约 249 s
  ```
- **第 4 步**：先打印 `数据源 real 库图 5063 词表 4096`，最后是 `mAP 0.3160`、`P@10 0.5018`。

跑完再启动界面，界面上点「计算 mAP」得到的数和第 4 步一致。

两个容易踩的点：

- `adapt_b` 的默认词表路径**写死为 K=4096**（`data/baseline/vocab/sift_k4096.npz`）。如果第 1 步用了别的 `--k`，第 2 步要显式指定 `--b-vocab data/baseline/vocab/sift_k8192.npz`。
- 换词表或换特征后必须重跑第 3 步。索引的 `vocab_sha1` 对不上时加载会直接抛 `DataMismatchError`，不会拿旧索引凑合着查。

### 只重跑评测

索引建好后，调参只需要重复第 4 步，不必重建：

```powershell
# 纯词袋基线（关闭几何重排）
python -m scripts.evaluate --gt data/oxford5k/gt --no-rerank

# 验证候选数 10 和 20 的对比
python -m scripts.evaluate --gt data/oxford5k/gt --verify-topk 10
python -m scripts.evaluate --gt data/oxford5k/gt --verify-topk 20

# 只跑 2 个查询，快速验证流程
python -m scripts.evaluate --gt data/oxford5k/gt --limit 2
```

`--gt` 直接读官方标注目录，`--images` 默认就是 `data/oxford5k/images`。省略 `--gt` 时脚本改读 `data/relevance.json` 并在 `data/query/` 下找查询图，这份文件要先跑 `python -m scripts.make_oxford_split` 生成；两种入口得到的指标是一样的。

## 评测口径

`scripts/evaluate.py` 通过 `--ap-mode` 切换三种 AP 实现（见 [core/evaluation.py](core/evaluation.py)）：

| `--ap-mode` | 算法 | 谁在用 |
|---|---|---|
| `standard`（默认） | 命中位精度求和 ÷ 正样本数 \|P\| | 命令行默认 |
| `hits` | 同上，但 ÷ 实际命中数 | 与 B 基线 `scripts/baseline/evaluate.py` 的算法一致 |
| `oxford` | PR 曲线梯形积分 ÷ \|P\| | 界面（`ui/retrieval.py`），Oxford 官方协议 |

三者只影响 mAP，P@10 / R@10 / 延迟都不受影响。同一套系统下：`oxford` 是 0.3160，`standard` 是 0.3204。

**注意**：界面写死 `oxford`，命令行默认 `standard`。想复现界面上看到的数，必须显式加 `--ap-mode oxford`；否则会得到高 0.0044 的标准 AP。写报告时也应注明用的是哪一个。

## 复现 B 的完整实验（约 30 分钟）

```powershell
python -m scripts.baseline.run
```

`scripts/baseline/run.py` 顶部的开关控制跑什么：

| 变量 | 作用 |
|---|---|
| `TASKS` | 执行步骤：`index` / `extract` / `vocab` / `encode` / `eval` / `experiments` |
| `K_LIST` | 训练哪几档词典，默认 `256 / 1024 / 4096 / 8192` |
| `WORKERS` | 提特征的并行进程数，默认 16 |
| `OVERWRITE` | `True` 时重算已有产物 |
| `EXPERIMENTS` | 8 组消融配置（主方案、K 消融、rootSIFT 开关、α=1、整图查询等） |

产物写入 `data/baseline/`，查询级与汇总指标在 `data/baseline/results/`（`*_summary.json`、`*_per_query.csv`、`experiments.csv`）。16 进程提特征约 3 分 09 秒；四档词典加全部消融一起约 30 分钟。

跑完之后，「从零复现」的第 1 步可以直接跳过（特征和词表已经就绪），从第 2 步 `adapt_b` 开始即可。

## 目录结构

| 路径 | 用途 |
|---|---|
| `ui/` | Tkinter 窗口和后台检索任务 |
| `core/` | 特征、召回、重排、标注和指标 |
| `scripts/` | 提特征、建索引和评测命令，`scripts/baseline/` 保存词袋基线代码 |
| `artifacts/` | 随项目提供的 K=4096 词表和 5063 张图片的倒排索引 |
| `data/` | 本地图片和标注、检索特征，以及可重建的 `data/baseline/` 实验产物 |
| `docs/` | 项目文档与实验插图 |

运行桌面界面需要 `ui/`、`core/`、配套的 `artifacts/` 和检索数据。只有重建索引或复现实验时才需要 `scripts/` 和基线产物。

## 关键参数

集中在 [config.py](config.py) 的 `Config`：

| 参数 | 值 | 说明 |
|---|---|---|
| `sift_nfeatures` | 1500 | 每图最多保留的关键点数（实测平均 1382） |
| `root_sift` | `True` | L1 → sqrt → L2，与 B 的编码一致 |
| `topk_recall` | 50 | 召回条数的**下限**；界面和评测都传全库，实际是对全库打分后取前 `verify_topk` 验证 |
| `verify_topk` | 20 | 做几何验证的候选数 |
| `ratio` | 0.75 | Lowe ratio test |
| `ransac_iters` | 200 | RANSAC 采样次数（批量向量化） |
| `ransac_thresh` | 6.0 | 重投影内点阈值（像素） |
| `min_inliers` | 4 | 低于此视为未命中 |
| `min_promote` | 10 | 达到才允许插到词袋排序之前 |
| `score_bow_weight` | 0.35 | 融合分里词袋分的权重，其余 0.65 给内点 |
| `wgc_scale_bins` / `wgc_angle_bins` | 10 / 10 | WGC 的尺度-角度直方图尺寸 |
| `tf_scheme` / `idf_scheme` | `sqrt` / `log` | tf 开方、idf 取 log(N/df) |
| `max_image_mb` | 10 | 单张图片大小上限 |
| `seed` | 42 | 全局随机种子 |

## 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `FileNotFoundError: 找不到 *_query.txt` | 标注目录多套了一层（`gt_files_170407/`），或包没解压 | 把 `*.txt` 摊平到 `data/oxford5k/gt/` 根下 |
| 日志「待提取 0/5063 张」或提示没有 jpg | 图片目录多套了一层（`images/oxford5k/`） | 把 `*.jpg` 摊平到 `data/oxford5k/images/` 根下 |
| `MissingArtifactError: 索引不存在` | `artifacts/index/` 缺失 | 跑 `python -m scripts.build_index` |
| `MissingArtifactError: 词表不存在` | `artifacts/vocab.npz` 缺失 | 跑 `python -m scripts.adapt_b` |
| `DataMismatchError: 词表哈希不一致` | 换了词表但没重建索引 | 重跑 `build_index` |
| `EmptyIndexError: 特征目录为空` | `data/features/` 是空的 | 跑 `adapt_b` |
| `BadImageError: 超过 10 MB` | 图片过大 | 调 `config.max_image_mb`，或换图 |
| 界面出现「演示数据」字样 | 索引或特征缺失，自动降级到 mock | 用 `Retriever.from_dir(auto_mock=False)` 暴露真实报错 |
| `cv2.imread` 返回 `None` | Windows 上中文路径 | 本项目读图统一走 PIL（`core.utils.imread_rgb`），正常路径不会遇到；自己写脚本时也请用 PIL 或 `np.fromfile + imdecode` |

需要演示效果但不想跑真实检索时，可以强制走 mock：

```powershell
$env:USE_MOCK = "1"
python main.py
Remove-Item Env:USE_MOCK
```

## 已知限制

- 全流程在 CPU 上跑，几何重排对前 20 个候选逐个做 RANSAC，是单次查询耗时的主要来源（约占 89%）
- 词典规模只扫了 256 / 1024 / 4096 / 8192 四档。4096 到 8192 只涨 0.009 mAP 却多花一倍训练时间，所以停在这里，没有继续往上
- 停用词阈值 0.02 是试出来的，没做网格搜索
- 不支持增量索引：换特征、换词表或多加图片，都必须全量重建
- `core/utils.py` 的 `human_bytes` 按 1024 进制换算却把单位标成 `MB`，所以脚本打印的「37.3 MB」实际是 37.34 MiB
- `config.py` 里对根目录 `features/` 的兼容是历史遗留，新数据不必走这条路

## 文档

| 文档 | 内容 |
|---|---|
| [桌面界面与运行指南](docs/C操作指南.md) | 数据准备、启动、重建索引、命令行评测和排错 |
| [接口与数据格式](docs/INTERFACE.md) | 检索 API、结果字段、词表、特征和标注格式 |
| [A 部分设计与实验](docs/A部分_设计与实验.md) | 倒排索引、几何验证和重排实验 |
| [B 部分设计与实验](docs/B部分_设计与实验.md) | 数据、SIFT、视觉词表与词袋基线实验 |
| [B 部分运行与产物](docs/B部分_运行与产物.md) | 运行独立词袋流水线及读取产物 |
