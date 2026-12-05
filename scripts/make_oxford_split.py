# -*- coding: utf-8 -*-
"""把 Oxford5k 原始图片 + 官方 GT 拆成项目要的目录结构"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from config import PATHS
from core.utils import save_json

ROOT = Path("data/oxford5k")
IMG_DIR = ROOT / "images"
GT_DIR = ROOT / "gt"


def norm_id(token: str) -> str:
    """GT 里的 id 形如 'oxc1_all_souls_000013 136.5 34.1 ...'，图片名是 all_souls_000013.jpg。"""
    name = token.strip().split()[0] if token.strip() else ""
    stem = Path(name).stem
    return stem[5:] if stem.startswith("oxc1_") else stem


def read_list(path: Path) -> list[str]:
    """good / ok / junk 文件，每行一个 image_id。"""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        sid = norm_id(line)
        if sid:
            out.append(sid)
    return out


def read_queries(path: Path) -> list[tuple[str, list[float] | None]]:
    """查询文件每行：id x1 y1 x2 y2（ROI，左上原点）。"""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        qid = norm_id(parts[0])
        roi = [float(v) for v in parts[1:5]] if len(parts) >= 5 else None
        if qid:
            out.append((qid, roi))
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)                 # 同盘硬链接，几乎不占额外空间
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(IMG_DIR))
    ap.add_argument("--gt", default=str(GT_DIR))
    ap.add_argument("--copy", action="store_true", help="复制而不是硬链接")
    args = ap.parse_args()

    img_dir, gt_dir = Path(args.images), Path(args.gt)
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

    for qfile in sorted(gt_dir.glob("*_query.txt")):
        stem = qfile.stem                     # e.g. all_souls_1_query
        group = stem[: -len("_query")]        # all_souls_1
        landmark = group.rsplit("_", 1)[0]    # all_souls
        for qid, roi in read_queries(qfile):
            if qid not in by_stem:
                print(f"[警告] 查询图缺失：{qid}")
                continue
            good = read_list(gt_dir / f"{group}_good.txt")
            ok = read_list(gt_dir / f"{group}_ok.txt")
            junk = set(read_list(gt_dir / f"{group}_junk.txt"))
            pos = list(dict.fromkeys(good + ok))
            relevant = [g for g in pos if g in by_stem and g != qid and g not in junk]
            if not relevant:
                print(f"[警告] {qid} 没有相关图")
                continue
            queries[qid] = {"img": f"query/{qid}.jpg", "relevant": relevant,
                            "junk": sorted(junk), "roi": roi}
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
        dst = db_dir / src.name
        if args.copy:
            if not dst.exists():
                shutil.copy2(src, dst)
        else:
            link_or_copy(src, dst)
        classes[stem] = stem.rsplit("_", 1)[0]
        n_db += 1

    for qid in used:
        dst = q_dir / f"{qid}.jpg"
        src = by_stem[qid]
        if args.copy:
            if not dst.exists():
                shutil.copy2(src, dst)
        else:
            link_or_copy(src, dst)

    save_json(PATHS["relevance"], {"queries": queries, "classes": classes})

    n_rel = sum(len(v["relevant"]) for v in queries.values())
    print(f"库图    {n_db}")
    print(f"查询    {len(queries)}")
    print(f"相关对  {n_rel}（平均每查询 {n_rel / len(queries):.1f} 张）")
    print(f"标注    {PATHS['relevance']}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
