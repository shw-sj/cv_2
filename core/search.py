# -*- coding: utf-8 -*-
"""倒排检索打分：把查询的词序列变成 top-k 候选。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import CFG
from core.utils import l2_normalize


@dataclass(frozen=True)
class SearchHit:
    img_id: str
    score: float
    index: int

    def as_dict(self) -> dict:
        return {"img_id": self.img_id, "score": float(self.score)}


def _tf_weight(tf: np.ndarray, scheme: str) -> np.ndarray:
    """与建库时保持一致的 tf 变换。"""
    if scheme == "sqrt":
        return np.sqrt(tf)
    if scheme == "log":
        return np.where(tf > 0, 1.0 + np.log(np.maximum(tf, 1.0)), 0.0)
    return tf.astype(np.float32)


def query_weights(index, word_ids, cfg=CFG) -> np.ndarray:
    """查询的词序列 → V 维归一化权重向量。"""
    V = int(index.n_words)
    ids = np.asarray(word_ids, dtype=np.int32).ravel()
    ids = ids[(ids >= 0) & (ids < V)]
    if ids.size == 0:
        return np.zeros(V, np.float32)

    tf = np.bincount(ids, minlength=V).astype(np.float32)
    scheme = getattr(index, "tf_scheme", cfg.tf_scheme)
    w = _tf_weight(tf, scheme)

    idf = getattr(index, "idf", None)
    if idf is not None:
        # 停用词在 idf 里是 0，乘完自然消失
        w = w * np.asarray(idf, dtype=np.float32)

    return l2_normalize(w.astype(np.float32))


def search(index, word_ids, topk: int = 50, min_score: float = 0.0,
           cfg=CFG) -> list[SearchHit]:
    """按词序列检索，返回按分数降序的 top-k。"""
    q = query_weights(index, word_ids, cfg)
    if not q.any():
        return []

    scores = np.zeros(len(index.img_ids), np.float32)
    wp = index.word_ptr
    posting_img = index.posting_img
    posting_w = index.posting_w

    for w in np.nonzero(q)[0]:
        lo, hi = int(wp[w]), int(wp[w + 1])
        if lo >= hi:
            continue
        # 同一个词在同一张图里只出现一次，直接花式索引累加即可
        scores[posting_img[lo:hi]] += q[w] * posting_w[lo:hi]

    if min_score > 0:
        scores[scores < min_score] = 0.0

    return _topk(scores, index.img_ids, topk)


def search_desc(index, vocab, desc, topk: int = 50, min_score: float = 0.0,
                cfg=CFG) -> list[SearchHit]:
    """从描述子直接检索：先量化，再打分。"""
    ids = vocab.assign(np.asarray(desc, dtype=np.float32))
    return search(index, ids, topk=topk, min_score=min_score, cfg=cfg)


def search_batch(index, queries, topk: int = 50, cfg=CFG) -> list[list[SearchHit]]:
    """批量检索。queries 是 (query_id, word_ids) 的序列，供评测脚本使用。"""
    return [search(index, ids, topk=topk, cfg=cfg) for _, ids in queries]


def _topk(scores: np.ndarray, img_ids: list[str], topk: int) -> list[SearchHit]:
    n = len(scores)
    if n == 0:
        return []
    k = min(int(topk), n)
    if k <= 0:
        return []

    if k < n:
        part = np.argpartition(-scores, k - 1)[:k]
    else:
        part = np.arange(n)

    # 分数降序；同分按图片下标升序，保证结果可复现
    order = np.lexsort((part, -scores[part]))
    picked = part[order]
    return [SearchHit(img_ids[int(i)], float(scores[int(i)]), int(i)) for i in picked]


if __name__ == "__main__":
    # 内存里的假索引，只用于查看数据结构，不读写任何文件
    class _Demo:
        n_words = 4
        word_ptr = np.array([0, 2, 5, 8, 11], np.int32)
        posting_img = np.array([0, 2, 0, 1, 3, 1, 2, 4, 2, 3, 4], np.int32)
        posting_w = np.array([0.95, 0.51, 0.22, 0.22, 0.22, 0.60, 0.30, 0.30,
                              0.25, 0.72, 0.25], np.float32)
        img_ids = [f"d000{i}" for i in range(5)]
        idf = np.array([0.51, 0.22, 0.22, 0.22], np.float32)
        tf_scheme = "sqrt"

    demo = _Demo()
    hits = search(demo, np.array([0, 0, 1], np.int32), topk=3)
    for h in hits:
        print(f"{h.img_id}  {h.score:.4f}")
