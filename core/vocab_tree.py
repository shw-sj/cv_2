# -*- coding: utf-8 -*-
"""层次 k-means 词汇树：训练、分配、存取"""

from __future__ import annotations

import numpy as np

from core.utils import get_logger, sha1_of_array

log = get_logger("vocab")


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """分块计算平方欧氏距离，避免一次性开大矩阵。"""
    out = np.empty((len(X), len(C)), np.float32)
    step = max(1, 2_000_000 // max(len(C), 1))
    for s in range(0, len(X), step):
        chunk = X[s:s + step]
        out[s:s + step] = (np.sum(chunk ** 2, 1)[:, None]
                           - 2.0 * chunk @ C.T + np.sum(C ** 2, 1)[None, :])
    np.maximum(out, 0.0, out=out)
    return out


def _kmeans(X: np.ndarray, k: int, seed: int, iters: int = 25) -> np.ndarray:
    """k-means++ 初始化 + Lloyd 迭代。"""
    n = len(X)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, X.shape[1]), np.float32)

    centers[0] = X[rng.integers(n)]
    closest = np.sum((X - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(closest.sum())
        if total <= 0:
            centers[i] = X[rng.integers(n)]
        else:
            centers[i] = X[rng.choice(n, p=closest / total)]
        closest = np.minimum(closest, np.sum((X - centers[i]) ** 2, axis=1))

    for _ in range(iters):
        labels = np.argmin(_sq_dists(X, centers), axis=1)
        new = centers.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new[j] = X[mask].mean(axis=0)
        shift = float(np.sum((new - centers) ** 2))
        centers = new
        if shift < 1e-3:
            break
    return centers


class VocabTree:
    def __init__(self, centers, offsets, children, k, depth, n_desc, flat=False):
        self.centers = np.ascontiguousarray(centers, dtype=np.float32)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self.children = np.ascontiguousarray(children, dtype=np.int32)
        self.k = int(k)
        self.depth = int(depth)
        self.n_desc = int(n_desc)
        self.flat = bool(flat)
        if len(self.offsets) != len(self.children):
            raise ValueError("offsets 与 children 长度必须都为 V+1")
        self._build_leaf_map()

    def _build_leaf_map(self) -> None:
        """叶子节点编号 → 紧凑词 id（0..n_words-1），内部节点为 -1。"""
        if self.flat:
            self.leaf_map = np.arange(self.k, dtype=np.int32)
            return
        leaf = np.nonzero(self.children[:-1] == self.children[1:])[0]
        self.leaf_map = np.full(self.n_nodes, -1, np.int32)
        self.leaf_map[leaf] = np.arange(len(leaf), dtype=np.int32)

    # ------------------------------------------------------------ 属性
    @property
    def n_nodes(self) -> int:
        return len(self.offsets) - 1

    def is_leaf(self, node: int) -> bool:
        return self.flat or self.children[node] == self.children[node + 1]

    @property
    def n_words(self) -> int:
        """有效视觉词数：树模式为叶子数，平铺模式为 k。"""
        if self.flat:
            return self.k
        return int(np.sum(self.leaf_map >= 0))

    def hash(self) -> str:
        return sha1_of_array(self.centers)

    # ------------------------------------------------------------ 分配
    def assign(self, desc: np.ndarray, chunk: int = 4096) -> np.ndarray:
        if len(desc) == 0:
            return np.zeros(0, np.int32)
        desc = np.asarray(desc, dtype=np.float32)
        out = np.empty(len(desc), np.int32)
        for s in range(0, len(desc), chunk):
            out[s:s + chunk] = self._assign_block(desc[s:s + chunk])
        return out

    def _assign_block(self, block: np.ndarray) -> np.ndarray:
        n = len(block)
        if self.flat:
            C = self.centers[self.offsets[0]:self.offsets[1]]
            return np.argmin(_sq_dists(block, C), axis=1).astype(np.int32)

        cur = np.zeros(n, np.int32)
        out = np.zeros(n, np.int32)
        pending = np.ones(n, bool)
        while pending.any():
            for nd in np.unique(cur[pending]):
                nd = int(nd)
                m = pending & (cur == nd)
                if self.is_leaf(nd):
                    out[m] = self.leaf_map[nd]
                    pending[m] = False
                    continue
                C = self.centers[self.offsets[nd]:self.offsets[nd + 1]]
                pick = np.argmin(_sq_dists(block[m], C), axis=1)
                # 子节点编号从 children[nd]+1 开始：节点 0 是根，永远不是任何人的子节点
                cur[m] = self.children[nd] + 1 + pick
        return out

    # ------------------------------------------------------------ 训练
    @classmethod
    def train(cls, descs: np.ndarray, k: int = 10, depth: int = 2,
              seed: int = 42, max_desc: int = 200_000) -> "VocabTree":
        descs = np.asarray(descs, dtype=np.float32)
        if len(descs) < k * 2:
            raise ValueError(f"描述子太少（{len(descs)}），至少需要 {k * 2} 个")

        rng = np.random.default_rng(seed)
        if len(descs) > max_desc:
            descs = descs[rng.choice(len(descs), max_desc, replace=False)]
        n_desc = len(descs)

        if depth <= 1:
            C = _kmeans(descs, min(k, len(descs)), seed)
            return cls(C, np.array([0, len(C)], np.int32),
                       np.array([0, 0], np.int32),
                       k=len(C), depth=1, n_desc=n_desc, flat=True)

        blocks: list[np.ndarray] = []
        kids: list[list[int]] = []
        queue: list[tuple[int, np.ndarray, int]] = []

        blocks.append(_kmeans(descs, k, seed))
        kids.append([])
        queue.append((0, descs, 1))

        while queue:
            node, X, level = queue.pop(0)
            # depth=2 表示“根 + 两层”，即 1 + k + k² 个节点
            if level >= depth + 1 or len(X) < k * 2:
                continue
            C = blocks[node]
            labels = np.argmin(_sq_dists(X, C), axis=1)
            for c in range(len(C)):
                sub = X[labels == c]
                if len(sub) < k * 2:
                    continue                      # 太小，留作叶子
                child = len(blocks)
                blocks.append(_kmeans(sub, k, seed + child))
                kids.append([])
                kids[node].append(child)
                queue.append((child, sub, level + 1))

        offsets = np.zeros(len(blocks) + 1, np.int32)
        for i, b in enumerate(blocks):
            offsets[i + 1] = offsets[i] + len(b)
        centers = np.vstack(blocks).astype(np.float32)
        children = np.zeros(len(blocks) + 1, np.int32)
        for i, ch in enumerate(kids):
            children[i + 1] = children[i] + len(ch)

        tree = cls(centers, offsets, children, k=k, depth=depth, n_desc=n_desc)
        ids = tree.assign(descs[: min(200, len(descs))])
        if len(ids) and (ids.min() < 0 or ids.max() >= tree.n_words):
            raise RuntimeError("词汇树分配越界，训练逻辑有误")
        return tree

    # ------------------------------------------------------------ 存取
    def save(self, path) -> None:
        np.savez_compressed(
            path,
            centers=self.centers,
            offsets=self.offsets,
            children=self.children,
            k=np.int32(self.k),
            depth=np.int32(self.depth),
            n_desc=np.int32(self.n_desc),
            flat=np.int8(1 if self.flat else 0),
        )

    @classmethod
    def load(cls, path) -> "VocabTree":
        from pathlib import Path

        from core.utils import MissingArtifactError

        if not Path(path).is_file():
            raise MissingArtifactError(f"词表不存在：{path}（请先运行 scripts/build_vocab.py）")
        with np.load(path) as f:
            return cls(f["centers"], f["offsets"], f["children"],
                       int(f["k"]), int(f["depth"]), int(f["n_desc"]),
                       bool(int(f["flat"])))

    def __repr__(self) -> str:
        return (f"VocabTree(nodes={self.n_nodes}, words={self.n_words}, "
                f"k={self.k}, depth={self.depth}, flat={self.flat})")
