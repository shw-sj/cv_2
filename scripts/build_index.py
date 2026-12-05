# -*- coding: utf-8 -*-
"""建倒排索引：特征 + 词表 → artifacts/index/。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from config import CFG, PATHS
from core.index import build_index_from_pairs
from core.utils import (DataMismatchError, EmptyIndexError, MissingArtifactError,
                        get_logger, human_bytes, l2_normalize)
from core.vocab_tree import VocabTree

log = get_logger("build_index")

EXIT_OK = 0
EXIT_MISSING = 2      # 输入不存在 / 为空
EXIT_BAD_FORMAT = 3   # 格式或范围不符


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="构建倒排索引")
    ap.add_argument("--features", default=str(PATHS["features"]),
                    help="特征目录（*.npz，键 kp/desc）")
    ap.add_argument("--vocab", default=str(PATHS["vocab"]),
                    help="vocab.npz 路径")
    ap.add_argument("--output", default=str(PATHS["index"]),
                    help="索引输出目录")
    ap.add_argument("--limit", type=int, default=0,
                    help="只处理前 N 张（调试用，0 表示全部）")
    ap.add_argument("--allow-renorm", action="store_true", default=True,
                    help="特征未归一化时自动归一化（默认开启）")
    return ap.parse_args(argv)


def check_inputs(files: list[Path], vocab: VocabTree) -> bool:
    """抽检特征格式。返回 True 表示需要归一化。"""
    probe = files[: min(5, len(files))]
    norms = []
    for f in probe:
        with np.load(f) as data:
            if "desc" not in data:
                raise DataMismatchError(f"{f.name} 缺少 desc 键（应为 kp/desc）")
            desc = data["desc"]
            if desc.ndim != 2 or desc.shape[1] != 128:
                raise DataMismatchError(
                    f"{f.name} 的 desc 形状为 {desc.shape}，应为 [N,128]；"
                    f"请检查 B 的 extract()")
            if len(desc) == 0:
                log.warning("%s 没有描述子，将被跳过", f.name)
                continue
            norms.append(float(np.median(np.linalg.norm(desc, axis=1))))

    if not norms:
        raise DataMismatchError("抽检的 5 张图全部没有描述子")

    need_norm = any(abs(n - 1.0) > 0.05 for n in norms)
    if need_norm:
        log.warning("特征未做 L2 归一化（中位模长 %.3f），已自动归一化；"
                    "建议让 B 在 extract() 里修正", float(np.median(norms)))

    # 词表范围自检：随便挑一个描述子量化，结果必须落在 [0, n_words)
    with np.load(probe[0]) as data:
        sample = data["desc"][: min(20, len(data["desc"]))].astype(np.float32)
    if need_norm:
        sample = l2_normalize(sample)
    ids = vocab.assign(sample)
    if len(ids) and (ids.min() < 0 or ids.max() >= vocab.n_words):
        raise DataMismatchError(
            f"量化结果越界（{ids.min()}..{ids.max()}，词表 {vocab.n_words} 个词），"
            f"词表与特征不是同一套")
    return need_norm


def main(argv=None) -> int:
    args = parse_args(argv)
    feat_dir = Path(args.features)

    if not feat_dir.is_dir():
        print(f"[错误] 特征目录不存在：{feat_dir}")
        print("       请准备特征，或按 README 运行 scripts.run_b_extract 和 scripts.adapt_b")
        return EXIT_MISSING

    files = sorted(feat_dir.glob("*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[错误] 特征目录为空：{feat_dir}")
        print("       请准备特征，或按 README 运行 scripts.run_b_extract 和 scripts.adapt_b")
        return EXIT_MISSING

    try:
        vocab = VocabTree.load(args.vocab)
    except MissingArtifactError as exc:
        print(f"[错误] {exc}")
        return EXIT_MISSING

    print(f"词表    {vocab}  哈希 {vocab.hash()}")
    print(f"特征    {len(files)} 个文件  ({feat_dir})")

    try:
        need_norm = check_inputs(files, vocab)
    except DataMismatchError as exc:
        print(f"[错误] {exc}")
        return EXIT_BAD_FORMAT

    def pairs():
        for i, f in enumerate(files, 1):
            with np.load(f) as data:
                desc = data["desc"].astype(np.float32)
            if need_norm and len(desc):
                desc = l2_normalize(desc)
            if i % 100 == 0 or i == len(files):
                log.info("量化 %d/%d", i, len(files))
            yield f.stem, desc

    t0 = time.perf_counter()
    try:
        index = build_index_from_pairs(pairs(), vocab, cfg=CFG)
    except (DataMismatchError, EmptyIndexError) as exc:
        print(f"[错误] {exc}")
        return EXIT_BAD_FORMAT
    elapsed = time.perf_counter() - t0

    out_dir = Path(args.output)
    index.save(out_dir)
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())

    print()
    print("索引构建完成")
    print(f"  图片      {index.n_images}")
    print(f"  词表      {vocab.n_words} 词（{vocab.n_nodes} 节点）")
    print(f"  倒排项    {len(index.posting_img):,}")
    print(f"  索引体积  {human_bytes(size)}")
    print(f"  耗时      {elapsed:.1f} s")
    print(f"  词表哈希  {index.meta.vocab_sha1}")
    print(f"  输出      {out_dir}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
