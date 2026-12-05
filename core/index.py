"""倒排索引：构建、校验、存取。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from config import CFG, INDEX_FORMAT_VERSION, FEATURE_FORMAT_VERSION, PATHS
from core.utils import (DataMismatchError, EmptyIndexError, MissingArtifactError,
                        get_logger, load_json, save_json)

log = get_logger("index")


@dataclass
class IndexMeta:
    format_version: int = INDEX_FORMAT_VERSION
    vocab_sha1: str = ""
    feature_fmt: int = FEATURE_FORMAT_VERSION
    n_images: int = 0
    n_words: int = 0
    n_postings: int = 0
    built_at: str = ""
    params: dict = field(default_factory=dict)
    data_source: str = "real"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "IndexMeta":
        known = {f for f in cls.__dataclass_fields__}      # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class InvertedIndex:
    word_ptr: np.ndarray
    posting_img: np.ndarray
    posting_w: np.ndarray
    doc_norm: np.ndarray
    idf: np.ndarray
    img_ids: list[str]
    meta: IndexMeta
    tf_scheme: str = "sqrt"

    @property
    def n_words(self) -> int:
        return int(self.meta.n_words)

    @property
    def n_images(self) -> int:
        return int(self.meta.n_images)

    def __repr__(self) -> str:
        return (f"InvertedIndex(images={self.n_images}, words={self.n_words}, "
                f"postings={len(self.posting_img)}, source={self.meta.data_source})")

    # ------------------------------------------------------------ 存取
    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "word_ptr.npy", self.word_ptr)
        np.save(directory / "posting_img.npy", self.posting_img)
        np.save(directory / "posting_w.npy", self.posting_w)
        np.save(directory / "doc_norm.npy", self.doc_norm)
        np.save(directory / "idf.npy", self.idf)
        save_json(directory / "img_ids.json", self.img_ids)
        save_json(directory / "meta.json", self.meta.to_dict())
        return directory

    @classmethod
    def load(cls, directory, vocab=None) -> "InvertedIndex":
        directory = Path(directory)
        meta_path = directory / "meta.json"
        if not meta_path.is_file():
            raise MissingArtifactError(f"索引不存在：{meta_path}（请先运行 scripts/build_index.py）")

        meta = IndexMeta.from_dict(load_json(meta_path))
        if meta.format_version != INDEX_FORMAT_VERSION:
            raise DataMismatchError(
                f"索引格式版本 {meta.format_version} ≠ 当前 {INDEX_FORMAT_VERSION}，请重建索引")
        if vocab is not None and meta.vocab_sha1 != vocab.hash():
            raise DataMismatchError(
                f"索引与词表不同源（索引 {meta.vocab_sha1} / 词表 {vocab.hash()}），请重建索引")

        try:
            arrays = {name: np.load(directory / f"{name}.npy")
                      for name in ("word_ptr", "posting_img", "posting_w",
                                   "doc_norm", "idf")}
            img_ids = load_json(directory / "img_ids.json")
        except FileNotFoundError as exc:
            raise MissingArtifactError(f"索引文件缺失：{exc.filename}") from exc

        idx = cls(
            word_ptr=arrays["word_ptr"].astype(np.int32),
            posting_img=arrays["posting_img"].astype(np.int32),
            posting_w=arrays["posting_w"].astype(np.float32),
            doc_norm=arrays["doc_norm"].astype(np.float32),
            idf=arrays["idf"].astype(np.float32),
            img_ids=list(img_ids),
            meta=meta,
            tf_scheme=str(meta.params.get("tf_scheme", "sqrt")),
        )
        idx.validate()
        return idx

    def validate(self) -> None:
        """结构自检：长度、指针单调、下标范围、数值有限。"""
        V, N = self.meta.n_words, self.meta.n_images
        P = len(self.posting_img)
        checks = [
            (len(self.word_ptr) == V + 1, "word_ptr 长度应为 V+1"),
            (len(self.posting_w) == P, "posting_w 与 posting_img 长度不等"),
            (len(self.doc_norm) == N, "doc_norm 长度应为 N"),
            (len(self.idf) == V, "idf 长度应为 V"),
            (len(self.img_ids) == N, "img_ids 长度应为 N"),
            (int(self.word_ptr[0]) == 0 and int(self.word_ptr[-1]) == P, "word_ptr 首尾指针错误"),
            (np.all(np.diff(self.word_ptr) >= 0), "word_ptr 非单调"),
            (P == 0 or (self.posting_img.min() >= 0 and self.posting_img.max() < N),
             "posting_img 下标越界"),
            (np.all(np.isfinite(self.posting_w)), "posting_w 含 nan/inf"),
        ]
        for ok, msg in checks:
            if not ok:
                raise DataMismatchError(f"索引损坏：{msg}")


# ================================================================ 构建
def _tf_weight(tf: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "sqrt":
        return np.sqrt(tf)
    if scheme == "log":
        return np.where(tf > 0, 1.0 + np.log(np.maximum(tf, 1.0)), 0.0)
    return tf.astype(np.float32)


def build_index(feature_dir, vocab, cfg=CFG, data_source: str = "real") -> InvertedIndex:
    """从特征目录构建倒排索引。"""
    feature_dir = Path(feature_dir)
    files = sorted(feature_dir.glob("*.npz"))
    if not files:
        raise EmptyIndexError(f"特征目录为空：{feature_dir}（请先运行 scripts/build_features.py）")

    def pairs():
        for f in files:
            with np.load(f) as data:
                if "desc" not in data:
                    raise DataMismatchError(f"特征文件缺少 desc 键：{f}")
                yield f.stem, data["desc"].astype(np.float32)

    return build_index_from_pairs(pairs(), vocab, cfg=cfg, data_source=data_source)


def build_index_from_pairs(pairs, vocab, cfg=CFG,
                           data_source: str = "real") -> InvertedIndex:
    """从 (img_id, desc) 序列构建。mock 模式直接传内存里的数据，不必落盘。"""
    V = int(vocab.n_words)
    rows_w: list[np.ndarray] = []
    rows_i: list[np.ndarray] = []
    rows_v: list[np.ndarray] = []
    img_ids: list[str] = []
    doc_norm: list[float] = []
    df = np.zeros(V, np.int64)

    t0 = time.perf_counter()
    for img_idx, (img_id, desc) in enumerate(pairs):
        desc = np.asarray(desc, dtype=np.float32)
        ids = vocab.assign(desc)
        tf = np.bincount(ids, minlength=V).astype(np.float32) if len(ids) else np.zeros(V, np.float32)
        nz = np.nonzero(tf)[0]
        df[nz] += 1

        img_ids.append(img_id)
        rows_i.append(np.full(len(nz), img_idx, np.int32))
        rows_w.append(nz.astype(np.int32))
        rows_v.append(tf[nz])
        doc_norm.append(0.0)                       # 占位，算完 idf 再回填

        if (img_idx + 1) % 200 == 0:
            log.info("量化进度 %d", img_idx + 1)

    N = len(img_ids)
    if N == 0:
        raise EmptyIndexError("没有任何可用特征")

    # idf：df 越小权重越高；停用词置 0（查询侧乘同一个 idf，自动被忽略）
    idf = np.log(N / np.maximum(df, 1.0)).astype(np.float32)
    # 停用词：出现率超过阈值，但最多只清掉词表的 10%，且至少出现过 3 次。
    # 小图库（几十张）里几乎所有词都“常见”，不设上限会把整个词表清空。
    common = (np.where((df / max(N, 1) > cfg.stopword_ratio) & (df >= 3))[0]
              if cfg.stopword_ratio > 0 else np.zeros(0, np.int64))
    if len(common):
        limit = max(1, int(0.10 * V))
        if len(common) > limit:
            common = common[np.argsort(-df[common])[:limit]]
        idf[common] = 0.0

    # 每张图的权重：tf 变换 × idf，再按文档向量 L2 归一化
    all_w = []
    for k_img in range(N):
        tf = rows_v[k_img]
        w = _tf_weight(tf, cfg.tf_scheme) * idf[rows_w[k_img]]
        norm = float(np.linalg.norm(w))
        doc_norm[k_img] = norm
        all_w.append(w / norm if norm > 0 else w)

    # 按 (word, img) 归并成 CSR
    word = np.concatenate(rows_w) if rows_w else np.zeros(0, np.int32)
    img = np.concatenate(rows_i) if rows_i else np.zeros(0, np.int32)
    val = np.concatenate(all_w) if all_w else np.zeros(0, np.float32)
    order = np.lexsort((img, word))
    word, img, val = word[order], img[order], val[order]

    counts = np.bincount(word, minlength=V)
    word_ptr = np.zeros(V + 1, np.int32)
    word_ptr[1:] = np.cumsum(counts).astype(np.int32)

    meta = IndexMeta(
        format_version=INDEX_FORMAT_VERSION,
        vocab_sha1=vocab.hash(),
        feature_fmt=FEATURE_FORMAT_VERSION,
        n_images=N,
        n_words=V,
        n_postings=int(len(word)),
        built_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        params={
            "k": int(cfg.vocab_k),
            "depth": int(cfg.vocab_depth),
            "tf_scheme": cfg.tf_scheme,
            "idf_scheme": cfg.idf_scheme,
            "stopword_ratio": float(cfg.stopword_ratio),
        },
        data_source=data_source,
    )
    idx = InvertedIndex(
        word_ptr=word_ptr,
        posting_img=img.astype(np.int32),
        posting_w=val.astype(np.float32),
        doc_norm=np.asarray(doc_norm, np.float32),
        idf=idf,
        img_ids=img_ids,
        meta=meta,
        tf_scheme=cfg.tf_scheme,
    )
    idx.validate()
    log.info("索引构建完成：%s，耗时 %.1fs", idx, time.perf_counter() - t0)
    return idx


def save_index(index: InvertedIndex, directory=None) -> Path:
    return index.save(directory or PATHS["index"])
