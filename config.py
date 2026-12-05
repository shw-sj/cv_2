# -*- coding: utf-8 -*-
"""全局配置：所有超参集中在这里，禁止散落在业务代码里。

改参数只改这个文件；文档里的"实验参数表"就是从这里抄的。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent

PATHS = {
    "db_images": ROOT / "data" / "db",
    "query_images": ROOT / "data" / "query",
    "features": ROOT / "data" / "features",
    "artifacts": ROOT / "artifacts",
    "vocab": ROOT / "artifacts" / "vocab.npz",
    "index": ROOT / "artifacts" / "index",
    "relevance": ROOT / "data" / "relevance.json",
    "eval_out": ROOT / "artifacts" / "eval",
}

for _p in (PATHS["db_images"], PATHS["query_images"], PATHS["features"],
           PATHS["artifacts"], PATHS["eval_out"]):
    _p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 超参
@dataclass
class Config:
    # --- 特征（与 B 的 SIFT 配置对齐） ---
    sift_nfeatures: int = 1500     # cv2.SIFT 的关键点上限
    root_sift: bool = True         # 描述子做 rootSIFT（L1 → sqrt → L2）

    # --- 词表 ---
    vocab_k: int = 10          # 每层分支数
    vocab_depth: int = 2       # 层数：1=平铺 k-means，2=10^2，3=10^3
    vocab_seed: int = 42       # 固定种子，保证可复现
    vocab_sample_desc: int = 200_000   # 训练词表最多采样多少描述子

    # --- 检索 ---
    topk_recall: int = 50      # 召回阶段取多少候选
    verify_topk: int = 20      # 实际做几何验证的候选数
    stopword_ratio: float = 0.0    # 0 = 不做停用词（与 B 对齐）；0.02 = 去掉最高频 2%
    tf_scheme: str = "sqrt"    # raw / sqrt / log —— 消融时改这里
    idf_scheme: str = "log"    # log / none

    enable_rerank: bool = True    # 评测基线时用 --no-rerank 关掉

    # --- 几何验证（A 的 verify.py） ---
    ratio: float = 0.75        # Lowe ratio test
    ransac_iters: int = 200
    ransac_thresh: float = 6.0  # 内点像素误差
    min_inliers: int = 4        # 少于该值视为未命中
    min_promote: int = 10       # 内点数达到该值才允许插到词袋排序之前
    wgc_enabled: bool = True
    wgc_min_support: int = 3    # 弱几何一致性最小支持度
    wgc_scale_bins: int = 10
    wgc_angle_bins: int = 10
    score_bow_weight: float = 0.35   # 融合分 = w*bow_norm + (1-w)*inlier_norm

    # --- 系统 ---
    max_image_mb: int = 10
    request_timeout_s: float = 10.0
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


CFG = Config()

# 环境变量开关：USE_MOCK=1 时即使有真数据也走 mock（联调用）
USE_MOCK = os.environ.get("USE_MOCK", "0") == "1"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")


# 版本号：索引与词表都要带，加载时对不上直接报错，不给"查出一堆错图"的机会
INDEX_FORMAT_VERSION = 3
FEATURE_FORMAT_VERSION = 1
