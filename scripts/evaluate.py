# -*- coding: utf-8 -*-
"""评测：mAP / P@10 / R@10 / 延迟。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from config import CFG, PATHS
from core.evaluation import average_precision
from core.oxford import load_queries
from core.pipeline import Retriever
from core.utils import load_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=10000, help="返回条数，默认全库排序")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-rerank", action="store_true", help="关闭几何重排，只跑词袋基线")
    ap.add_argument("--recall", type=int, default=10000, help="召回候选数，默认全库")
    ap.add_argument("--ap-mode", choices=["standard", "hits", "oxford"], default="standard")
    ap.add_argument("--verify-topk", type=int, default=0, help="验证候选数，0=用 config")
    ap.add_argument("--gt", type=Path, help="直接读取官方标注目录，跳过 data/relevance.json")
    ap.add_argument("--images", type=Path, default=PATHS["oxford_images"],
                    help="使用 --gt 时的原始图片目录")
    args = ap.parse_args()

    cfg = replace(CFG)
    if args.no_rerank:
        cfg.enable_rerank = False
    if args.recall:
        cfg.topk_recall = args.recall
    if args.verify_topk:
        cfg.verify_topk = args.verify_topk
    retr = Retriever.from_dir(cfg)
    info = retr.info()
    print(f"数据源  {info['data_source']}   库图 {info['images']}   词表 {info['words']}")
    if info["data_source"] != "real":
        print("[警告] 当前是 mock 数据，指标没有意义")

    if args.gt is not None:
        queries = [
            (query.image_id, query.roi, query.relevant, query.junk)
            for query in load_queries(args.gt)
        ]
        image_dir = args.images
    else:
        records = load_json(PATHS["relevance"])["queries"]
        queries = [
            (qid, rec.get("roi"), set(rec["relevant"]), set(rec.get("junk", [])))
            for qid, rec in records.items()
        ]
        image_dir = PATHS["query_images"]
    if args.limit:
        queries = queries[: args.limit]

    aps, p10s, r10s, times, fails = [], [], [], [], 0
    for n, (qid, roi, relevant, junk) in enumerate(queries, 1):
        img = image_dir / f"{qid}.jpg"
        if not img.is_file():
            fails += 1
            continue
        out = retr.retrieve(img, topk=args.topk, roi=roi)
        ranked = [r["img_id"] for r in out["results"]
                  if r["img_id"] != qid and r["img_id"] not in junk]
        top10 = ranked[:10]
        hit10 = sum(1 for r in top10 if r in relevant)

        aps.append(average_precision(ranked, relevant, args.ap_mode))
        p10s.append(hit10 / 10.0)
        r10s.append(hit10 / len(relevant) if relevant else 0.0)
        times.append(out["time_ms"])

        if not args.quiet and n % 10 == 0:
            print(f"  {n}/{len(queries)}  mAP≈{sum(aps)/len(aps):.4f}", flush=True)

    if not aps:
        print("[错误] 没有成功评测的查询")
        return 2

    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[min(len(times) - 1, int(len(times) * 0.95))]

    print()
    print(f"查询数    {len(aps)}" + (f"（失败 {fails}）" if fails else ""))
    print(f"mAP       {sum(aps)/len(aps):.4f}")
    print(f"P@10      {sum(p10s)/len(p10s):.4f}")
    print(f"R@10      {sum(r10s)/len(r10s):.4f}")
    print(f"延迟 p50  {p50} ms")
    print(f"延迟 p95  {p95} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
