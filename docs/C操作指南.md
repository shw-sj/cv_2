# C 操作指南（A+B 分支）

> 目标：把仓库跑起来，接上 Flask 界面。
> C 只依赖 `core.pipeline.retrieve()` / `Retriever`，不读 `data/features`、
> `artifacts/index` 的内部格式。

## 1. 仓库里有什么、缺什么

`A+B` 分支已经有：

- `core/`、`scripts/`、`tools/`、`config.py`、`README.md`、`INTERFACE.md`
- `b_code/`（B 的代码与文档）
- `artifacts/vocab.npz`（K=4096 词表，1.8 MB）

GitHub 上没有、需要本地补的：

| 缺的东西 | 大小 | 用途 | 怎么补 |
|---|---:|---|---|
| `data/oxford5k/`（images + gt） | 1.85 GB | 显示结果；重建 db/query | A 发 `oxford5k.zip`，解压到 `data/` |
| `data/features/`（5063 个 npz） | 1.8 GB | 真实检索、RANSAC 重排 | A 发 `features.zip`，解压到 `data/` |
| `artifacts/index/`（7 个文件） | 37 MB | 真实检索 | A 发 `index/`，或 `python -m scripts.build_index` |
| `data/relevance.json` | 0.3 MB | 官方 55 查询 demo / 评测 | A 发，或 `make_oxford_split` |
| `data/db` + `data/query` | 1.85 GB | 静态显示（可选） | `python -m scripts.make_oxford_split`；也可以直接挂 `data/oxford5k/images` |
| `b_code/data` | 3.5 GB | 只有重训词表 / 重跑 B 评估才要 | C 不需要 |
| `tools/check_build.py` | — | A 的本地自检，未入库 | C 不需要 |
| 根目录 `requirements.txt` | — | 依赖清单 | 按 2.3 节手动装 |
| `app/` | — | C 自己的 Flask 界面 | 按第 3 节写 |

**最小真实运行包**（找 A 要）：

```
features.zip      → data/features/
oxford5k.zip      → data/oxford5k/
index/            → artifacts/index/       （或自己 build）
relevance.json    → data/relevance.json    （可选，官方查询 demo 用）
```

只做界面联调的话，什么都不用要：`Retriever.from_dir()` 找不到 index/vocab
会自动回退 mock，但结果是假数据。

## 2. 一次性准备

### 2.1 Clone

```bash
git clone -b A+B https://github.com/shw-sj/cv_2.git
cd cv_2
```

### 2.2 放数据

假设 `features.zip`、`oxford5k.zip` 放在项目根目录；zip 里自带
`features/`、`oxford5k/` 顶层目录，所以解压到 `data`：

```powershell
Expand-Archive .\features.zip  -DestinationPath data
Expand-Archive .\oxford5k.zip  -DestinationPath data
```

得到：

```
data/features/          5063 个 npz
data/oxford5k/images/   5063 张 jpg
data/oxford5k/gt/       220 个 txt
```

如果 A 直接给了 `index/`：

```
artifacts/index/
  meta.json  word_ptr.npy  posting_img.npy  posting_w.npy
  doc_norm.npy  idf.npy  img_ids.json
```

没有 index 就自己建（约 4 分钟）：

```bash
python -m scripts.build_index
```

想用 `data/db` + `data/query` 而不是 `data/oxford5k/images` 做静态目录，再跑：

```bash
python -m scripts.make_oxford_split
```

它需要 `data/oxford5k/gt`，会生成 `data/db`、`data/query`、`data/relevance.json`。

### 2.3 环境

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install numpy opencv-python-headless flask
```

A 的环境是 Python 3.13.5 / numpy 2.3.4 / opencv-python-headless 5.1.0.95 /
Flask 2.3.3。只做界面 4.x 的 OpenCV 也能跑；要逐位复现 mAP 就对齐 OpenCV 版本。

### 2.4 自检

```bash
python -c "from core.pipeline import Retriever; r=Retriever.from_dir(); print(r.info())"
```

期望：`data_source: real`、`images: 5063`、`words: 4096`。

- 显示 `mock`：`artifacts/index` 或 `artifacts/vocab.npz` 不在。
- 抛 `DataMismatchError`：`data/features` 少于 5063，或没解压到 `data/features`。

再跑一张真实查询：

```bash
python -c "from core.pipeline import Retriever; r=Retriever.from_dir(); out=r.retrieve(r'data/oxford5k/images/all_souls_000013.jpg', topk=3); print(out['data_source'], out['time_ms']); print(out['results'])"
```

期望：top1 是它自己（score 1.0，inliers > 0），耗时约 1–2 秒。

## 3. Flask 接入

最小骨架（`app.py`）：

```python
import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from core.pipeline import Retriever
from core.utils import (BadImageError, DataMismatchError, EmptyIndexError,
                        MissingArtifactError)

ROOT = Path(__file__).resolve().parent

app = Flask(
    __name__,
    static_folder=str(ROOT / "data" / "oxford5k" / "images"),
    static_url_path="/static/images",
)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB

retriever = Retriever.from_dir()                       # 启动时一次


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/search")
def search():
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "请上传图片"}), 400

    suffix = Path(f.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        return jsonify({"error": "请上传 jpg / png 图片"}), 400

    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    f.save(path)
    try:
        return jsonify(retriever.retrieve(path, topk=20))
    except BadImageError:
        return jsonify({"error": "请上传 jpg / png 图片"}), 400
    except MissingArtifactError:
        return jsonify({"error": "索引不存在，请先运行 scripts/build_index.py"}), 500
    except DataMismatchError:
        return jsonify({"error": "索引与数据不匹配，请重建索引"}), 500
    except EmptyIndexError:
        return jsonify({"error": "图库为空，请先入库"}), 500
    finally:
        Path(path).unlink(missing_ok=True)
```

要点：

- `Retriever.from_dir()` **只在启动时调一次**，别每个请求都建。
- 返回 JSON 字段固定：`query_id / time_ms / data_source / results[]`，
  每条结果有 `img_id / url / score / bow / inliers`。
- `url` 是 `/static/images/<img_id>.jpg`；`static_folder` 指到
  `data/oxford5k/images` 就能命中全部 5063 张（含 55 张查询图）。
- 界面上**必须显示 `data_source`**；`mock` 时标注“演示数据”，否则会把假结果
  当成真实效果。
- 上传限制 10 MB（`config.py` 的 `max_image_mb`），Flask 的
  `MAX_CONTENT_LENGTH` 与它对齐；超限会返回 413。
- 不要 `import core.index`，也不要直接读 `data/features` 或 `artifacts/`。

如果 C 想用 `data/db` + `data/query` 做静态目录，替代 `static_folder`：

```python
from flask import abort, send_from_directory

@app.get("/static/images/<path:name>")
def image(name):
    for d in (ROOT / "data" / "db", ROOT / "data" / "query"):
        if (d / name).is_file():
            return send_from_directory(d, name)
    abort(404)
```

两种方式二选一，`data/oxford5k/images` 更省事。

## 4. 常见问题

**启动后 `data_source` 是 mock**：`artifacts/index` 或 `artifacts/vocab.npz`
缺失。`vocab.npz` 在仓库里；index 要么找 A 要，要么跑 `build_index`。

**抛 `DataMismatchError`**：`data/features` 的文件数少于索引的 5063 张。
重新解压 `features.zip` 到 `data/`，或重建索引。

**结果图片 404**：静态目录没覆盖全部 5063 张。直接挂
`data/oxford5k/images`（推荐），或同时挂 `data/db` + `data/query`。

**上传 10MB 以上报 413**：调大 `MAX_CONTENT_LENGTH`，或在前端先压缩；
`config.py` 的 `max_image_mb` 也一起改。

**第一次请求慢**：模型/索引加载在启动时；不要在每个请求里调 `from_dir()`。

**`b_code/data` 需要吗**：C 不需要。它只在重训词表、重跑 B 的评估时用；
C 的界面只走 `retrieve()`。

**`data/db`、`data/query` 现在没有**：不影响 C，只要 `data/oxford5k/images`
在、静态目录指向它；要用官方查询 demo 再跑 `make_oxford_split`。

## 5. 验收清单

- [ ] `Retriever.from_dir().info()` → `real / 5063 / 4096`
- [ ] 上传一张图，结果能返回，缩略图能显示（无 404）
- [ ] `data_source` 在界面上可见；mock 时有“演示数据”提示
- [ ] 错误图片（txt/超大文件）返回 400，不是 500
- [ ] 单次查询约 1–2 秒，`retrieve()` 只装配一次
- [ ] 结果按 `score` 降序，`inliers` 字段有值
