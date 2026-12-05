# -*- coding: utf-8 -*-
"""用 B 的实现单进程提特征 + 训词表。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# 中文路径会让 cv2.imread 先失败一次再回退，这里把 OpenCV 的告警压掉
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

ROOT = Path(__file__).resolve().parents[1]
B_DIR = str(ROOT / "b_code")
sys.path.insert(0, B_DIR)

import cv2          # noqa: E402
import bow          # noqa: E402
import config       # noqa: E402
import dataset      # noqa: E402

try:
    cv2.setLogLevel(0)
except Exception:
    pass


def main() -> int:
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

    print("开始训词表 K=1024（B 的 train_vocabulary）", flush=True)
    bow.train_vocabulary(k=config.VOCAB_SIZE_DEFAULT, verbose=True)
    print("词表完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
