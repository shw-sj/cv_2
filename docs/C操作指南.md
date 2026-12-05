# 桌面界面与运行指南

## 环境和数据

在项目根目录运行 `python -m pip install -r requirements.txt`。界面依赖 Python 自带的 Tkinter，可用 `python -m tkinter` 检查安装。

| 文件 | 默认位置 | 用途 |
|---|---|---|
| Oxford5k JPG 原图 | `data/oxford5k/images/` | 预览和检索官方查询图 |
| 解压后的官方标注 | `data/oxford5k/gt/` | 55 组标注，每组含 `query`、`good`、`ok` 和 `junk` 四个文本文件 |
| 已适配的特征 | `data/features/` | 与预构建索引配套的 5063 个 NPZ 文件 |
| 词表和倒排索引 | `artifacts/vocab.npz` 和 `artifacts/index/` | 项目已带的真实检索产物 |

原图和标注也可使用现有的外部目录。可从 Oxford VGG 获取原始数据和评估标注。[Oxford Buildings 数据页](https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/)

如果已有项目配套的 `features.zip`，其中包含顶层 `features/`，用 PowerShell 解压到 `data/`：

```powershell
Expand-Archive .\features.zip -DestinationPath .\data
```

兼容项目根目录下的 `features/`。两个目录都有 NPZ 时优先使用 `data/features/`。可用以下命令查看索引状态：

```powershell
python -c "from core.pipeline import Retriever; print(Retriever.from_dir(auto_mock=False).info())"
```

预构建索引的状态应为 `real`、5063 张图片和 4096 个视觉词。

## 启动和操作

在编辑器中打开项目根目录的 [main.py](../main.py)，点击 **运行 Python 文件**。默认读取项目内的 `data/oxford5k/`。

也可以在项目根目录运行以下命令。

```powershell
python main.py
```

1. 选择地标和官方查询图。预览会绘制标注的 ROI，坐标以原图像素为单位。
2. 点击 **开始检索**。默认展示排名前 10 张图片的缩略图，点击可查看大图。切换到 **完整排名** 可以查看全部文件名、词袋相似度和用于提权的几何内点数，双击某行可打开图片。页脚显示结果数和耗时。
3. 点击 **计算 mAP**。界面依次查询已加载的官方标注，并在右上角显示进度和结果。检索与评估在后台运行，完整评估的耗时取决于机器。

界面用当前查询自己的 `good ∪ ok` 作为正样本，排名中排除查询图本身和 `junk`。AP 用 Oxford 梯形积分计算，mAP 是这些查询的 AP 平均值。[Oxford 官方评估说明](https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/)

## 生成特征和重建索引

已有匹配的特征、词表和索引时可直接启动。需要重新提特征或换词表时，在默认数据路径就绪后执行：

```powershell
python -m scripts.run_b_extract --k 4096
python -m scripts.adapt_b --overwrite
python -m scripts.build_index
```

第一步可以接收与界面相同的 `--images` 和 `--gt` 参数，并将原始特征和词表写入 `data/baseline/`。第二步将基线特征转换到 `data/features/`。更换图像或 SIFT 参数时，为新数据在独立的项目目录重建，确保训练、适配和索引用的是同一套数据。完整的 B 实验见 [B 部分运行与产物](B部分_运行与产物.md)。

## 命令行评测

直接使用官方文件，并选用和界面相同的 AP 口径：

```powershell
python -m scripts.evaluate --images data/oxford5k/images --gt data/oxford5k/gt --ap-mode oxford
```

可加 `--limit 2` 先验证两张查询。复现 A 部分报告中的历史指标时，先运行 `python -m scripts.make_oxford_split` 生成 `data/db/`、`data/query/` 和 `data/relevance.json`，再运行 `python -m scripts.evaluate`。CLI 默认使用历史 `standard` AP，使用 `--no-rerank` 可评测纯词袋基线。

## 常见问题

- **找不到官方标注或查询图。** 检查 `--images` 和 `--gt` 是否直接指向 JPG 或 TXT 所在的目录。
- **索引缺少对应特征或词表哈希不一致。** 补齐配套文件，或按上面的步骤重新生成。
- **需要展示模拟结果。** PowerShell 中设置 `$env:USE_MOCK = "1"` 后启动。界面会显示演示数据，AP 和 mAP 暂停计算。使用 `Remove-Item Env:USE_MOCK` 恢复真实检索。
