# -*- coding: utf-8 -*-
"""把 Oxford5k 原始图片 + 官方 GT 拆成项目要的目录结构"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from config import PATHS
from core.oxford import load_queries
from core.utils import save_json


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=PATHS["oxford_images"])
    ap.add_argument("--gt", type=Path, default=PATHS["oxford_gt"])
    ap.add_argument("--copy", action="store_true", help="复制而不是硬链接")
    args = ap.parse_args()

    img_dir, gt_dir = args.images, args.gt
    if not img_dir.is_dir():
        print(f"[错误] 图片目录不存在：{img_dir}")
        return 2
    if not gt_dir.is_dir():
        print(f"[错误] GT 目录不存在：{gt_dir}（先解压 gt_files_170407.tgz）")
        return 2

    images = sorted(p for p in img_dir.glob("*.jpg"))
    if not images:
        print(f"[错误] {img_dir} 下没有 jpg")
        return 2
    by_stem = {p.stem: p for p in images}

    queries: dict[str, dict] = {}
    classes: dict[str, str] = {}
    used: set[str] = set()

    try:
        annotations = load_queries(gt_dir)
    except (OSError, ValueError) as exc:
        print(f"[错误] {exc}")
        return 3
    for query in annotations:
        qid = query.image_id
        if qid not in by_stem:
            print(f"[警告] 查询图缺失：{qid}")
            continue
        relevant = sorted(query.relevant & by_stem.keys())
        if not relevant:
            print(f"[警告] {qid} 没有相关图")
            continue
        queries[qid] = {"img": f"query/{qid}.jpg", "relevant": relevant,
                        "junk": sorted(query.junk), "roi": query.roi}
        used.add(qid)

    if not queries:
        print("[错误] 没有解析到任何查询，检查 GT 目录结构")
        return 3

    db_dir, q_dir = PATHS["db_images"], PATHS["query_images"]
    for d in (db_dir, q_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 库图 = 全部图片 - 查询图
    n_db = 0
    for stem, src in by_stem.items():
        if stem in used:
            continue
        link_or_copy(src, db_dir / src.name, copy=args.copy)
        classes[stem] = stem.rsplit("_", 1)[0]
        n_db += 1

    for qid in used:
        link_or_copy(by_stem[qid], q_dir / f"{qid}.jpg", copy=args.copy)

    save_json(PATHS["relevance"], {"queries": queries, "classes": classes})

    n_rel = sum(len(v["relevant"]) for v in queries.values())
    print(f"库图    {n_db}")
    print(f"查询    {len(queries)}")
    print(f"相关对  {n_rel}（平均每查询 {n_rel / len(queries):.1f} 张）")
    print(f"标注    {PATHS['relevance']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
