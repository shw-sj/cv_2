# -*- coding: utf-8 -*-
"""通用工具：读图（中文路径安全）、计时、日志、哈希、异常类型。

这里的每个函数都被 core/ 和 scripts/ 复用，不要在这里写业务逻辑。
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------- 异常
class RetrievalError(RuntimeError):
    """所有业务异常的基类。C 的界面按类型给提示，不要抛裸 Exception。"""


class MissingArtifactError(RetrievalError):
    """索引或词表不存在。"""


class DataMismatchError(RetrievalError):
    """索引 / 词表 / 特征的版本号或哈希不一致。"""


class BadImageError(RetrievalError):
    """文件无法解码为图片。"""


class EmptyIndexError(RetrievalError):
    """图库为空。"""


# ---------------------------------------------------------------- 日志
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    return logger


# ---------------------------------------------------------------- 读图
def imread_rgb(path: str | Path) -> np.ndarray:
    """读图返回 RGB uint8 [H,W,3]。

    优先 PIL：cv2.imread 在 Windows 上读不了中文路径（静默返回 None），
    这是本项目最容易浪费半小时的坑，所以统一走 PIL。
    """
    from PIL import Image, UnidentifiedImageError

    path = Path(path)
    if not path.is_file():
        raise BadImageError(f"文件不存在：{path}")
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise BadImageError(f"无法解码图片：{path}（{exc}）") from exc
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise BadImageError(f"图片通道异常：{path} {arr.shape}")
    return arr


def imwrite_rgb(path: str | Path, arr: np.ndarray, quality: int = 90) -> None:
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=quality)


def to_gray_float(rgb: np.ndarray) -> np.ndarray:
    """RGB → 灰度 float32 [0,1]，用 ITU-R BT.601 权重。"""
    rgb = rgb.astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return gray / 255.0


def crop_roi(rgb: np.ndarray, roi) -> np.ndarray:
    """按 (x1, y1, x2, y2) 裁剪，左上原点，越界自动夹紧。"""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in roi[:4])
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    xi1, xi2 = max(0, int(round(x1))), min(w, int(round(x2)))
    yi1, yi2 = max(0, int(round(y1))), min(h, int(round(y2)))
    if xi2 - xi1 < 8 or yi2 - yi1 < 8:
        return rgb
    return rgb[yi1:yi2, xi1:xi2]


def resize_long_side(rgb: np.ndarray, long_side: int) -> np.ndarray:
    """把长边缩到 long_side，短边等比。用于控制特征提取耗时。"""
    from PIL import Image

    h, w = rgb.shape[:2]
    if max(h, w) <= long_side:
        return rgb
    scale = long_side / max(h, w)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    im = Image.fromarray(rgb).resize(new_size, Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------- 计时
@contextmanager
def timer(bucket: dict | None = None, key: str = "ms"):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - t0) * 1000.0
        if bucket is not None:
            bucket[key] = elapsed


def now_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------- 哈希
def sha1_of_array(arr: np.ndarray) -> str:
    """对数组做稳定哈希：形状 + dtype + 内容。用于索引/词表一致性校验。"""
    h = hashlib.sha1()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def sha1_of_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- JSON
def save_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 小工具
def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def list_images(folder: str | Path, exts=(".jpg", ".jpeg", ".png", ".bmp")) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)
