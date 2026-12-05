# -*- coding: utf-8 -*-
"""检索总入口：装配 → 召回 → 重排 → 融合 → 返回 JSON。"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from config import CFG, PATHS, USE_MOCK
from core.features import extract, extract_from_array
from core.index import InvertedIndex, build_index_from_pairs
from core.search import search
from core.utils import (
    BadImageError,
    DataMismatchError,
    MissingArtifactError,
    crop_roi,
    get_logger,
    imread_rgb,
    now_stamp,
)
from core.verify import fusion_score, verify_pair
from core.vocab_tree import VocabTree

log = get_logger("pipeline")

URL_PREFIX = "/static/images"
_REF_LONG_SIDE = 720.0


# 特征来源

class RealStore:
    """读 B 落盘的 features/*.npz，带 LRU 缓存。"""

    source = "real"

    def __init__(self, feature_dir):
        self.dir = Path(feature_dir)
        self.ids = sorted(p.stem for p in self.dir.glob("*.npz"))
        self._cache: OrderedDict[str, tuple] = OrderedDict()
        self._lock = threading.Lock()
        self._cap = 512

    def get(self, img_id: str):
        with self._lock:
            if img_id in self._cache:
                self._cache.move_to_end(img_id)
                return self._cache[img_id]
        path = self.dir / f"{img_id}.npz"
        if not path.is_file():
            raise MissingArtifactError(f"缺少特征文件：{path}")
        with np.load(path) as data:
            item = (data["kp"].astype(np.float32), data["desc"].astype(np.float32))
        with self._lock:
            self._cache[img_id] = item
            if len(self._cache) > self._cap:
                self._cache.popitem(last=False)
        return item


class MockStore:
    """内存里合成的特征：让 C 在 B 的数据到位前就能联调。

    8 个隐主题，每张库图绑定一个主题；查询图按文件内容哈希选主题，
    因此同一张图每次查询结果一致，不会出现“演示时结果乱跳”。
    """

    source = "mock"

    def __init__(self, n_images: int = 48, n_topics: int = 8, dim: int = 128,
                 per_image: int = 220, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.topics = rng.normal(size=(n_topics, dim)).astype(np.float32)
        self.topics /= np.linalg.norm(self.topics, axis=1, keepdims=True)
        self.dim = dim
        self.ids = [f"m{i:03d}" for i in range(n_images)]
        self._data: dict[str, tuple] = {}
        for i, img_id in enumerate(self.ids):
            topic = i % n_topics
            desc = self._sample(topic, per_image, rng)
            kp = self._kp(per_image, rng)
            self._data[img_id] = (kp, desc)

    def _sample(self, topic: int, n: int, rng) -> np.ndarray:
        d = self.topics[topic][None, :] + 0.35 * rng.normal(size=(n, self.dim))
        return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)

    @staticmethod
    def _kp(n: int, rng) -> np.ndarray:
        kp = np.stack([rng.uniform(0, 640, n), rng.uniform(0, 480, n),
                       rng.uniform(0.8, 2.0, n), rng.uniform(0, 360, n)], axis=1)
        return kp.astype(np.float32)

    def get(self, img_id: str):
        return self._data[img_id]

    def query_features(self, image_path) -> tuple:
        raw = Path(image_path).read_bytes()
        seed = int.from_bytes(raw[:64].ljust(64, b"\0"), "little") % (2 ** 32)
        rng = np.random.default_rng(seed)
        topic = int(seed % len(self.topics))
        desc = self._sample(topic, 200, rng)
        return self._kp(200, rng), desc

    def all_descs(self) -> np.ndarray:
        return np.vstack([d for _, d in self._data.values()])

    def pairs(self):
        for img_id in self.ids:
            yield img_id, self._data[img_id][1]


class Retriever:
    def __init__(self, vocab: VocabTree, index: InvertedIndex, store,
                 cfg=CFG, data_source: str = "real"):
        self.vocab = vocab
        self.index = index
        self.store = store
        self.cfg = cfg
        self.data_source = data_source
        self._db_cache: OrderedDict[str, tuple] = OrderedDict()
        self._lock = threading.Lock()
        self.last_timing: dict = {}

    @classmethod
    def from_dir(cls, cfg=CFG, auto_mock: bool = True) -> "Retriever":
        if USE_MOCK:
            log.warning("USE_MOCK=1，强制使用 mock 数据")
            return cls._build_mock(cfg)
        try:
            vocab = VocabTree.load(PATHS["vocab"])
            index = InvertedIndex.load(PATHS["index"], vocab=vocab)
        except MissingArtifactError as exc:
            if not auto_mock:
                raise
            log.warning("未找到索引或词表（%s），回退到 mock 数据", exc)
            return cls._build_mock(cfg)

        store = RealStore(PATHS["features"])
        missing = sorted(set(index.img_ids) - set(store.ids))
        if missing:
            examples = "、".join(missing[:3])
            raise DataMismatchError(
                f"{store.dir} 缺少索引中的 {len(missing)} 个特征文件，如 {examples}。"
                "请补齐特征，或用现有特征重建索引。"
            )
        return cls(vocab, index, store, cfg, index.meta.data_source)

    @classmethod
    def _build_mock(cls, cfg=CFG) -> "Retriever":
        store = MockStore()
        vocab = VocabTree.train(store.all_descs(), k=cfg.vocab_k,
                                depth=cfg.vocab_depth, seed=cfg.vocab_seed)
        index = build_index_from_pairs(store.pairs(), vocab, cfg=cfg, data_source="mock")
        log.warning("已启用 mock 数据：%s", index)
        return cls(vocab, index, store, cfg, "mock")

    def retrieve(self, image_path, topk: int = 20, roi=None) -> dict:
        path = Path(image_path)
        if not path.is_file():
            raise BadImageError(f"文件不存在：{path}")
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > self.cfg.max_image_mb:
            raise BadImageError(f"图片 {size_mb:.1f} MB，超过 {self.cfg.max_image_mb} MB 限制")

        t0 = time.perf_counter()
        if self.data_source == "mock":
            kp, desc = self.store.query_features(path)
        elif roi is not None:
            # Oxford5k 协议：查询图按 ROI 裁剪后再提特征。
            # 关键点坐标要加回 ROI 偏移，否则和库图的整图坐标不在同一参考系，
            # 方便后续用原图坐标做几何验证。
            kp, desc = extract_from_array(crop_roi(imread_rgb(path), roi))
            x1, y1 = min(roi[0], roi[2]), min(roi[1], roi[3])
            kp[:, 0] += float(x1)
            kp[:, 1] += float(y1)
        else:
            kp, desc = extract(path)
        return self._retrieve(kp, desc, topk, t0)

    def retrieve_desc(self, desc, kp=None, topk: int = 20) -> dict:
        """评测用：已有特征时跳过提特征这一步。"""
        if kp is None:
            kp = np.zeros((len(desc), 4), np.float32)
        return self._retrieve(np.asarray(kp, np.float32),
                              np.asarray(desc, np.float32), topk, time.perf_counter())

    def _retrieve(self, kp, desc, topk: int, t0: float) -> dict:
        cfg = self.cfg
        out = {"query_id": now_stamp(), "time_ms": 0,
               "data_source": self.data_source, "results": []}

        ids = self.vocab.assign(desc)
        t1 = time.perf_counter()
        # 召回数至少覆盖调用方要的 topk，否则 topk>50 时结果会被悄悄截断
        hits = search(self.index, ids, topk=max(cfg.topk_recall, topk), cfg=cfg)
        t2 = time.perf_counter()
        if not hits:
            out["time_ms"] = int((time.perf_counter() - t0) * 1000)
            return out

        verified = []
        for hit in (hits[: cfg.verify_topk] if cfg.enable_rerank else []):
            dkp, ddesc, dids = self._db_entry(hit.img_id)
            res = verify_pair(kp, desc, ids, dkp, ddesc, dids, cfg=cfg,
                              db_long_side=_REF_LONG_SIDE)
            verified.append((hit, res))
        t3 = time.perf_counter()

        max_bow = max(h.score for h in hits) or 1.0
        max_inl = max((r.inliers for _, r in verified), default=0) or 1

        # 保守重排：内点数过阈值的候选按内点排序提前，其余保持词袋原序。
        # 注意：列表顺序就是最终排名，不再做全局按分数排序，否则尾部会插到前面。
        promoted = [(res.inliers, hit.img_id, hit.score)
                    for hit, res in verified if res.inliers >= cfg.min_promote]
        promoted.sort(key=lambda x: (-x[0], x[1]))
        promoted_ids = {x[1] for x in promoted}

        ranked = []
        for inl, img_id, bow in promoted:
            ranked.append((fusion_score(bow, inl, max_bow, max_inl, cfg),
                           img_id, bow, inl))
        ranked += [(hit.score, hit.img_id, hit.score, 0)
                   for hit in hits if hit.img_id not in promoted_ids]

        out["results"] = [
            {"img_id": img_id,
             "url": f"{URL_PREFIX}/{img_id}.jpg",
             "score": round(float(score), 4),
             "bow": round(float(bow), 4),
             "inliers": int(inl)}
            for score, img_id, bow, inl in ranked[:topk]
        ]
        out["time_ms"] = int((time.perf_counter() - t0) * 1000)
        self.last_timing = {
            "extract_ms": round((t1 - t0) * 1000, 1),
            "recall_ms": round((t2 - t1) * 1000, 1),
            "verify_ms": round((t3 - t2) * 1000, 1),
            "total_ms": out["time_ms"],
        }
        return out

    def _db_entry(self, img_id: str) -> tuple:
        with self._lock:
            if img_id in self._db_cache:
                self._db_cache.move_to_end(img_id)
                return self._db_cache[img_id]
        kp, desc = self.store.get(img_id)
        entry = (kp, desc, self.vocab.assign(desc))
        with self._lock:
            self._db_cache[img_id] = entry
            if len(self._db_cache) > 512:
                self._db_cache.popitem(last=False)
        return entry

    # 状态
    def info(self) -> dict:
        return {
            "data_source": self.data_source,
            "images": self.index.n_images,
            "words": self.index.n_words,
            "postings": int(len(self.index.posting_img)),
            "vocab": repr(self.vocab),
            "built_at": self.index.meta.built_at,
            "timing": dict(self.last_timing),
        }


def retrieve(image_path, topk: int = 20, roi=None) -> dict:
    """模块级便捷函数。每次调用都会重新装配，只建议脚本里用。"""
    return Retriever.from_dir().retrieve(image_path, topk=topk, roi=roi)
