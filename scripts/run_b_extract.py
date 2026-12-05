# -*- coding: utf-8 -*-
"""用 B 的实现单进程提取特征并训练词表。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from scripts.baseline import bow, config, dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Oxford5k 原始图片目录")
    parser.add_argument("--gt", type=Path, help="Oxford5k 官方标注目录")
    parser.add_argument("--k", type=int, default=config.VOCAB_SIZE_DEFAULT, help="词表大小")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k 必须为正数")

    if args.images or args.gt or not config.IMAGES_CSV.is_file():
        dataset.build_index(images_dir=args.images or config.IMAGES_DIR, gt_dir=args.gt or config.GT_DIR)

    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)
    index = dataset.ImageIndex.load()
    ids = list(index.ids)
    params = dict(config.SIFT_PARAMS)

    todo = [iid for iid in ids if not bow.feature_path(iid).exists()]
    print(f"待提取 {len(todo)}/{len(ids)} 张，参数 nfeatures={params.get('nfeatures')}", flush=True)
    if not todo:
        print("特征已齐全，跳过提取", flush=True)
    else:
        t0 = time.time()
        fails = []
        for i, iid in enumerate(todo, 1):
            job = (iid, index.abs_path(iid), str(bow.feature_path(iid)),
                   params, None, config.MAX_SIDE)
            r = bow.extract_and_save(job)
            if not r["ok"]:
                fails.append((iid, r["error"]))
            if i % 100 == 0 or i == len(todo):
                el = max(time.time() - t0, 1e-6)
                eta = el / i * (len(todo) - i) / 60
                print(f"  {i}/{len(todo)}  {i/el:.1f} 张/秒  剩余约 {eta:.1f} 分", flush=True)
        print(f"提取完成，失败 {len(fails)} 张", flush=True)
        for iid, err in fails[:10]:
            print(f"  失败 {iid}: {err}", flush=True)
        if fails:
            return 1

    print(f"开始训词表 K={args.k}", flush=True)
    bow.train_vocabulary(k=args.k, verbose=True)
    print("词表完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
