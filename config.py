"""全局配置：路径与超参。"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

# 路径
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# 兼容根目录旧版 features/
_features = DATA_DIR / "features"
_legacy_features = ROOT / "features"
if not any(_features.glob("*.npz")) and any(_legacy_features.glob("*.npz")):
    _features = _legacy_features

PATHS = {
    "oxford_images": DATA_DIR / "oxford5k" / "images",
    "oxford_gt": DATA_DIR / "oxford5k" / "gt",
    "db_images": DATA_DIR / "db",
    "query_images": DATA_DIR / "query",
    "features": _features,
    "artifacts": ROOT / "artifacts",
    "vocab": ROOT / "artifacts" / "vocab.npz",
    "index": ROOT / "artifacts" / "index",
    "relevance": DATA_DIR / "relevance.json",
    "eval_out": ROOT / "artifacts" / "eval",
}


# 超参
@dataclass
class Config:
    # 特征（与 B 对齐）
    sift_nfeatures: int = 1500
    root_sift: bool = True          # L1 → sqrt → L2

    # 词表
    vocab_k: int = 10
    vocab_depth: int = 2            # 层数，词数 = k^depth
    vocab_seed: int = 42
    vocab_sample_desc: int = 200_000

    # 检索
    topk_recall: int = 50
    verify_topk: int = 20
    stopword_ratio: float = 0.0     # 0=不用，0.02=去掉最高频 2%
    tf_scheme: str = "sqrt"         # raw / sqrt / log
    idf_scheme: str = "log"         # log / none

    enable_rerank: bool = True      # --no-rerank 可关

    # 几何验证
    ratio: float = 0.75             # Lowe ratio
    ransac_iters: int = 200
    ransac_thresh: float = 6.0      # 内点像素误差
    min_inliers: int = 4            # 少于视为未命中
    min_promote: int = 10           # 达到才插到词袋排序前
    wgc_enabled: bool = True
    wgc_min_support: int = 3
    wgc_scale_bins: int = 10
    wgc_angle_bins: int = 10
    score_bow_weight: float = 0.35  # w*bow + (1-w)*inlier

    # 系统
    max_image_mb: int = 10
    request_timeout_s: float = 10.0
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


CFG = Config()

# USE_MOCK=1 走 mock，联调用
USE_MOCK = os.environ.get("USE_MOCK", "0") == "1"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")


# 索引/词表版本，对不上直接报错
INDEX_FORMAT_VERSION = 3
FEATURE_FORMAT_VERSION = 1
