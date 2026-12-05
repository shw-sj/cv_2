# -*- coding: utf-8 -*-
"""评测：mAP / P@10 / R@10 / 延迟。"""

from __future__ import annotations

import argparse
import sys
import time

from config import PATHS
from core.pipeline import Retriever
from core.utils import load_json


def average_precision(ranked: list[str], relevant: set[str], mode: str = "standard") -> float:
    """standard：除以正样本总数（标准 AP）；hits：除以命中数（B 的口径）。"""
    if not relevant:
        return 0.0
    precs = []
    hits = 0
    for i, rid in enumerate(ranked, 1):
        if rid in relevant:
            hits += 1
            precs.append(hits / i)
    if not precs:
        return 0.0
    return sum(precs) / (len(relevant) if mode == "standard" else len(precs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=10000, help="返回条数，默认全库排序")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-rerank", action="store_true", help="关闭几何重排，只跑词袋基线")
    ap.add_argument("--recall", type=int, default=10000, help="召回候选数，默认全库")
    ap.add_argument("--ap-mode", choices=["standard", "hits"], default="standard")
    ap.add_argument("--verify-topk", type=int, default=0, help="验证候选数，0=用 config")
    args = ap.parse_args()

    from config import CFG
    if args.no_rerank:
        CFG.enable_rerank = False
    if args.recall:
        CFG.topk_recall = args.recall
    if args.verify_topk:
        CFG.verify_topk = args.verify_topk
    retr = Retriever.from_dir()
    info = retr.info()
    print(f"数据源  {info['data_source']}   库图 {info['images']}   词表 {info['words']}")
    if info["data_source"] != "real":
        print("[警告] 当前是 mock 数据，指标没有意义")

    rel = load_json(PATHS["relevance"])
    queries = list(rel["queries"].items())
    if args.limit:
        queries = queries[: args.limit]

    aps, p10s, r10s, times, fails = [], [], [], [], 0
    for n, (qid, rec) in enumerate(queries, 1):
        img = PATHS["query_images"] / f"{qid}.jpg"
        if not img.is_file():
            fails += 1
            continue
        out = retr.retrieve(img, topk=args.topk, roi=rec.get("roi"))
        junk = set(rec.get("junk", []))
        ranked = [r["img_id"] for r in out["results"]
                  if r["img_id"] != qid and r["img_id"] not in junk]
        relevant = set(rec["relevant"])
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
