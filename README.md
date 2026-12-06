# Oxford5k 对象图像检索

用 SIFT、视觉词袋、倒排索引和 RANSAC 空间重排检索同一地标的照片。桌面界面可选择 Oxford5k 的官方查询图，预览标注选区、查看排名，并计算 AP 和 mAP。全流程在 CPU 上运行。

## 快速开始

使用 Python 3.10 或更新版本。首次运行时，在项目根目录安装依赖。

```powershell
python -m pip install -r requirements.txt
```

在 VS Code 中打开项目根目录的 [main.py](main.py)，点击右上角的 **运行 Python 文件**。也可以在项目根目录执行 `python main.py`。

默认从 `data/oxford5k/images/` 读原图，从 `data/oxford5k/gt/` 读官方标注。已有数据可以直接通过 `--images` 和 `--gt` 指定。真实检索还需要与 `artifacts/index/` 配套的特征。默认目录为 `data/features/`，也兼容已经放在项目根目录的 `features/`。

当前工作区的图片、标注和检索特征都在 `data/` 中。该目录由 Git 忽略，复制项目到另一台电脑时请一并带上。

## 复现 B 的词袋基线

```powershell
python -m scripts.baseline.run
```

`run.py` 顶部的 `TASKS`、`K_LIST`、`OVERWRITE` 控制跑哪些步骤、训练哪几档词典、要不要重算已有产物。产物写入 `data/baseline/`，不进仓库；完整跑一遍约 30 分钟，其中特征约占 4.17 GB。

## 文档

| 文档 | 内容 |
|---|---|
| [桌面界面与运行指南](docs/C操作指南.md) | 数据准备、启动、重建索引、命令行评测和排错 |
| [接口与数据格式](docs/INTERFACE.md) | 检索 API、结果字段、词表、特征和标注格式 |
| [A 部分设计与实验](docs/A部分_设计与实验.md) | 倒排索引、几何验证和重排实验 |
| [B 部分设计与实验](docs/B部分_设计与实验.md) | 数据、SIFT、视觉词表与词袋基线实验 |
| [B 部分运行与产物](docs/B部分_运行与产物.md) | 运行独立词袋流水线及读取产物 |

## 项目结构

| 路径 | 用途 |
|---|---|
| `ui/` | Tkinter 窗口和后台检索任务 |
| `core/` | 特征、召回、重排、标注和指标 |
| `scripts/` | 提特征、建索引和评测命令，`scripts/baseline/` 保存词袋基线代码 |
| `artifacts/` | 随项目提供的 K=4096 词表和 5063 张图片的倒排索引 |
| `data/` | 本地图片和标注、检索特征，以及可重建的 `data/baseline/` 实验产物 |
| `docs/` | 项目文档与实验插图 |

运行桌面界面需要 `ui/`、`core/`、配套的 `artifacts/` 和检索数据。只有重建索引或复现实验时才需要 `scripts/` 和基线产物。Python 的 `__pycache__/` 和空的 `.tmp/` 可以清理。

## 已知限制

- 全流程在 CPU 上跑，几何重排对前 20 个候选逐个做 RANSAC，是单次查询耗时的主要来源
- 词典规模只扫了 256 / 1024 / 4096 / 8192 四档。4096 到 8192 只涨 0.009 mAP 却多花一倍训练时间，所以停在这里，没有继续往上
- 停用词阈值 0.02 是试出来的，没做网格搜索
- `config.py` 里对根目录 `features/` 的兼容是历史遗留，新数据不必走这条路
