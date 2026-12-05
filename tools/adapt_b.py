# -*- coding: utf-8 -*-
"""把 B 的产物适配成 A 的索引输入。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from config import PATHS, ROOT
from core.features import root_sift
from core.utils import get_logger
from core.vocab_tree import VocabTree

log = get_logger("adapt")

B_FEATURES = ROOT / "b_code" / "data" / "features" / "sift"
B_VOCAB = ROOT / "b_code" / "data" / "vocab" / "sift_k4096.npz"


def adapt_vocab(src: Path, dst: Path) -> VocabTree:
    with np.load(src) as f:
        centroids = f["centroids"].astype(np.float32)
    k = len(centroids)
    vocab = VocabTree(
        centers=centroids,
        offsets=np.array([0, k], np.int32),
        children=np.array([0, 0], np.int32),
        k=k, depth=1, n_desc=0, flat=True,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(dst)
    return vocab


def adapt_features(b_dir: Path, out_dir: Path, ids: set[str],
                   overwrite: bool = False) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(b_dir.glob("*.npz"))
    todo = [f for f in files if f.stem in ids]
    done = skipped = 0
    t0 = time.time()
    for i, f in enumerate(todo, 1):
        dst = out_dir / f"{f.stem}.npz"
        if dst.exists() and not overwrite:
            skipped += 1
            continue
        with np.load(f) as d:
            kp = d["kp"][:, :4].astype(np.float32)
            desc = root_sift(d["desc"].astype(np.float32))
        np.savez_compressed(dst, kp=kp, desc=desc)
        done += 1
        if i % 200 == 0 or i == len(todo):
            el = max(time.time() - t0, 1e-6)
            print(f"  {i}/{len(todo)}  {i/el:.1f} 张/秒  剩余约 {el/i*(len(todo)-i)/60:.1f} 分",
                  flush=True)
    return done, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-features", default=str(B_FEATURES))
    ap.add_argument("--b-vocab", default=str(B_VOCAB))
    ap.add_argument("--out-features", default=str(PATHS["features"]))
    ap.add_argument("--out-vocab", default=str(PATHS["vocab"]))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    b_feat = Path(args.b_features)
    if not b_feat.is_dir():
        print(f"[错误] B 的特征目录不存在：{b_feat}")
        return 2
    if not Path(args.b_vocab).is_file():
        print(f"[错误] B 的词表不存在：{args.b_vocab}")
        return 2

    vocab = adapt_vocab(Path(args.b_vocab), Path(args.out_vocab))
    print(f"词表    {vocab}  哈希 {vocab.hash()}")
    print(f"输出    {args.out_vocab}")

    ids = {p.stem for p in b_feat.glob("*.npz")}
    print(f"入库    {len(ids)} 张（含 55 张查询图，排序时排除自身）")

    t0 = time.time()
    done, skipped = adapt_features(b_feat, Path(args.out_features), ids,
                                   overwrite=args.overwrite)
    print()
    print(f"转换    {done} 张（跳过 {skipped}）")
    print(f"耗时    {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
