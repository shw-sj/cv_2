"""评估：Oxford5k 协议的 AP/mAP/P@K/R@K。

协议同 Philbin et al. 2007：剔除查询图自身与 junk 后按余弦排序，
正样本 = good ∪ ok，AP = 各命中位置 Precision 的均值，mAP = 55 个查询的平均。
"""
import json
import time
from dataclasses import asdict, dataclass

import numpy as np

if __package__:
    from . import bow, config, dataset
else:
    import bow
    import config
    import dataset


def _plots():
    """绘图模块是可选的：没提交 plots.py 时返回 None。"""
    try:
        if __package__:
            from . import plots
        else:
            import plots
    except ImportError:
        return None
    return plots


# 指标
@dataclass
class QueryResult:
    query_id: str
    building: str
    image_id: str
    n_positives: int
    n_junk: int
    ap: float
    p5: float
    p10: float
    p20: float
    r10: float
    first_pos_rank: object
    n_pos_in_top100: int
    n_valid: int


def average_precision(ranked_ids, positives):
    """AP 与命中位置（1-based）。"""
    pos = set(positives)
    if not pos:
        return 0.0, []
    hits, precisions = [], []
    for i, iid in enumerate(ranked_ids, start=1):
        if iid in pos:
            hits.append(i)
            precisions.append(len(hits) / i)
    return (float(np.mean(precisions)), hits) if hits else (0.0, [])


def precision_at(ranked_ids, positives, k):
    pos = set(positives)
    return float(sum(1 for x in ranked_ids[:k] if x in pos) / k) if k else 0.0


def recall_at(ranked_ids, positives, k):
    pos = set(positives)
    return float(sum(1 for x in ranked_ids[:k] if x in pos) / len(pos)) if pos else 0.0


def rank_scores(scores, image_ids, exclude=(), ignore=()):
    """分数降序的图像 id 列表，剔除查询图自身与 junk。"""
    bad = set(exclude) | set(ignore)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return [image_ids[i] for i in order if image_ids[i] not in bad]


def evaluate_scores(query_vectors, matrix, image_ids, gt, query_ids=None):
    """逐查询算指标 -> (结果列表, PR 曲线数据)。"""
    results, curves = [], {}
    for qid in list(query_ids or query_vectors):
        rec = gt[qid]
        positives, junk = rec["positives"], rec.get("junk", [])
        pos_set = set(positives)
        ranked = rank_scores(matrix @ query_vectors[qid].astype(np.float32), image_ids,
                             exclude=[rec["image_id"]], ignore=junk)
        ap, hits = average_precision(ranked, positives)
        curves[qid] = ([n / len(positives) for n in range(1, len(hits) + 1)],
                       [n / i for n, i in enumerate(hits, start=1)])
        results.append(QueryResult(
            query_id=qid, building=rec.get("building", config.building_of(rec["image_id"])),
            image_id=rec["image_id"], n_positives=len(positives), n_junk=len(junk),
            ap=round(ap, 6), p5=round(precision_at(ranked, positives, 5), 6),
            p10=round(precision_at(ranked, positives, 10), 6),
            p20=round(precision_at(ranked, positives, 20), 6),
            r10=round(recall_at(ranked, positives, 10), 6),
            first_pos_rank=hits[0] if hits else None,
            n_pos_in_top100=sum(1 for x in ranked[:100] if x in pos_set),
            n_valid=len(ranked)))
    return results, curves


def summarize(results):
    """汇总 mAP 等指标，并按建筑分解。"""
    aps = np.array([r.ap for r in results], dtype=np.float64)
    by_building = {}
    for b in sorted({r.building for r in results}):
        sub = [r for r in results if r.building == b]
        by_building[b] = {"n_queries": len(sub),
                          "mAP": round(float(np.mean([r.ap for r in sub])), 4),
                          "P@10": round(float(np.mean([r.p10 for r in sub])), 4)}
    first = [r.first_pos_rank for r in results if r.first_pos_rank]
    return {"n_queries": len(results),
            "mAP": round(float(aps.mean()), 4),
            "mAP_median": round(float(np.median(aps)), 4),
            "mAP_std": round(float(aps.std()), 4),
            "mAP_min": round(float(aps.min()), 4),
            "mAP_max": round(float(aps.max()), 4),
            "P@5": round(float(np.mean([r.p5 for r in results])), 4),
            "P@10": round(float(np.mean([r.p10 for r in results])), 4),
            "P@20": round(float(np.mean([r.p20 for r in results])), 4),
            "R@10": round(float(np.mean([r.r10 for r in results])), 4),
            "median_first_pos_rank": float(np.median(first)) if first else None,
            "mean_first_pos_rank": round(float(np.mean(first)), 2) if first else None,
            "n_queries_no_hit": sum(1 for r in results if not r.first_pos_rank),
            "by_building": by_building}


# 查询编码与一键评估
def encode_queries(k=config.VOCAB_SIZE_DEFAULT, power=config.BOW_POWER,
                   query_mode=config.QUERY_MODE_DEFAULT, root_sift_flag=config.ROOT_SIFT,
                   idf=None, centroids=None, gt=None, verbose=True):
    """编码 55 个查询；query_mode=roi 按 gt 裁剪，full 用整图。"""
    gt = gt or dataset.load_json(config.GT_JSON)
    index = dataset.ImageIndex.load()
    if centroids is None:
        centroids = bow.load_vocabulary(k, root_sift_flag)["centroids"]
    if idf is None:
        with np.load(str(config.bow_path(k, power, root_sift_flag)), allow_pickle=False) as z:
            idf = np.asarray(z["idf"], dtype=np.float32)

    out, t0 = {}, time.perf_counter()
    for n, (qid, rec) in enumerate(sorted(gt.items()), 1):
        gray = dataset.read_gray(index.abs_path(rec["image_id"]), max_side=config.MAX_SIDE)
        if query_mode == "roi":
            gray = dataset.crop_roi(gray, rec["roi"])
        _, desc, _ = bow.extract_from_gray(gray)
        counts = bow.counts_from_descriptors(desc, centroids, root_sift_flag)
        out[qid] = bow.weight_counts(counts[None, :], idf, power=power)[0]
    if verbose:
        print(f"[eval] {len(out)} 个查询编码完成，"
              f"用时 {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def evaluate_bow(k=config.VOCAB_SIZE_DEFAULT, power=config.BOW_POWER,
                 query_mode=config.QUERY_MODE_DEFAULT, root_sift_flag=config.ROOT_SIFT,
                 tag=None, make_figures=True, verbose=True):
    """评估一个配置，落盘 results/<tag>_{per_query.csv,summary.json,pr_curves.json,pr.png}。"""
    tag = tag or f"sift_k{k}_{query_mode}"
    with np.load(str(config.bow_path(k, power, root_sift_flag)), allow_pickle=False) as z:
        matrix = np.ascontiguousarray(z["matrix"], dtype=np.float32)
        idf = np.asarray(z["idf"], dtype=np.float32)
        image_ids = [str(s) for s in z["image_ids"]]
        bow_meta = json.loads(str(z["meta"])) if "meta" in z else {}
    gt = dataset.load_json(config.GT_JSON)

    qvecs = encode_queries(k=k, power=power, query_mode=query_mode,
                           root_sift_flag=root_sift_flag, idf=idf, gt=gt, verbose=verbose)
    results, curves = evaluate_scores(qvecs, matrix, image_ids, gt)
    summary = summarize(results)
    summary.update({"tag": tag, "kind": "sift", "k": k, "power": power,
                    "query_mode": query_mode, "root_sift": bool(root_sift_flag),
                    "n_db_images": len(image_ids),
                    "encode_time_s": bow_meta.get("encode_time_s"),
                    "descriptors_per_image_mean": bow_meta.get("descriptors_per_image")})

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset.write_csv([asdict(r) for r in results], config.RESULTS_DIR / f"{tag}_per_query.csv")
    dataset.save_json(summary, config.RESULTS_DIR / f"{tag}_summary.json")
    dataset.save_json({q: {"recall": r, "precision": p} for q, (r, p) in curves.items()},
                      config.RESULTS_DIR / f"{tag}_pr_curves.json")
    mod = _plots() if make_figures else None
    if mod is None:
        pass
    else:
        try:
            mod.plot_pr_curves(curves, summary, config.RESULTS_DIR / f"{tag}_pr.png")
        except Exception as exc:   # 画图失败不影响指标
            print(f"[eval] 画图失败: {exc}", flush=True)
    if verbose:
        print(f"[eval] {tag}: mAP={summary['mAP']:.4f} P@10={summary['P@10']:.4f} "
              f"R@10={summary['R@10']:.4f}", flush=True)
    return {"summary": summary, "results": results, "curves": curves,
            "query_vectors": qvecs, "matrix": matrix, "image_ids": image_ids}


def markdown_report(summary, results):
    """可粘贴进设计文档的 markdown 结果表。"""
    lines = [f"### {summary['tag']}", "",
             f"- 配置：词典 K={summary['k']}，query={summary['query_mode']}，"
             f"rootSIFT={summary['root_sift']}，库图像 {summary['n_db_images']} 张",
             f"- **mAP = {summary['mAP']:.4f}**（中位数 {summary['mAP_median']:.4f}，"
             f"标准差 {summary['mAP_std']:.4f}），P@5={summary['P@5']:.4f}，"
             f"P@10={summary['P@10']:.4f}，R@10={summary['R@10']:.4f}",
             "", "| 建筑 | 查询数 | mAP | P@10 |", "|---|---:|---:|---:|"]
    for b, v in summary["by_building"].items():
        lines.append(f"| {b} | {v['n_queries']} | {v['mAP']:.4f} | {v['P@10']:.4f} |")
    lines += ["", "AP 最低的 5 个查询：", "",
              "| query | AP | 正样本数 | 首个正样本排名 |", "|---|---:|---:|---:|"]
    for r in sorted(results, key=lambda r: r.ap)[:5]:
        lines.append(f"| {r.query_id} | {r.ap:.4f} | {r.n_positives} | {r.first_pos_rank} |")
    return "\n".join(lines)
