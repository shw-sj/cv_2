#!/usr/bin/env python
"""索引 -> 特征 -> 词典 -> BoW -> 评估 -> 消融"""

import os
import time

import cv2

if __package__:
    from . import bow, config, dataset, evaluate
else:
    import bow
    import config
    import dataset
    import evaluate

# 消融矩阵：name 是图表/文档里的显示名，tag 是产物文件名前缀
EXPERIMENTS = [
    dict(name="sift_k1024", tag="sift_k1024_roi", k=1024, power=0.5, root_sift=True,
         query_mode="roi", note="主方案"),
    dict(name="sift_k256", tag="sift_k256", k=256, power=0.5, root_sift=True,
         query_mode="roi", note="词典规模 K=256"),
    dict(name="sift_k4096", tag="sift_k4096", k=4096, power=0.5, root_sift=True,
         query_mode="roi", note="词典规模 K=4096"),
    dict(name="sift_k8192", tag="sift_k8192", k=8192, power=0.5, root_sift=True,
         query_mode="roi", note="词典规模 K=8192"),
    dict(name="sift_k1024_raw", tag="sift_k1024_raw", k=1024, power=0.5, root_sift=False,
         query_mode="roi", note="去掉 rootSIFT"),
    dict(name="sift_k1024_p1", tag="sift_k1024_p1", k=1024, power=1.0, root_sift=True,
         query_mode="roi", note="tf 不取幂 α=1"),
    dict(name="sift_k1024_full", tag="sift_k1024_full", k=1024, power=0.5, root_sift=True,
         query_mode="full", note="整图作查询（不裁 ROI）"),
    dict(name="sift_k4096_full", tag="sift_k4096_full", k=4096, power=0.5, root_sift=True,
         query_mode="full", note="K=4096 + 整图查询（最优组合）"),
]
METRICS = ["mAP", "P@5", "P@10", "P@20", "R@10"]

# 运行配置
TASKS = ["index", "extract", "vocab", "encode", "eval", "experiments"]
WORKERS = 16                        # 多进程数
OVERWRITE = False                   # True = 重算已有产物
LIMIT = None                        # 只跑前 N 张图（调试），None = 全部
K_LIST = list(config.VOCAB_SIZES)   # 要训练的词典规模
K_MAIN = config.VOCAB_SIZE_DEFAULT  # 编码/评估用的词典规模
POWER = config.BOW_POWER            # tf 幂律 α
ROOT_SIFT = True                    # 是否用 rootSIFT
QUERY_MODE = config.QUERY_MODE_DEFAULT
VOCAB_ITERS = config.VOCAB_KMEANS_ITERS
VOCAB_TOL = config.VOCAB_KMEANS_TOL
VOCAB_PER_IMAGE = config.VOCAB_SAMPLE_PER_IMAGE
VOCAB_IMAGES = config.VOCAB_TRAIN_IMAGES
VOCAB_SEED = config.VOCAB_SEED
NFEATURES = None                    # 覆盖 SIFT 参数，None = 用 config.SIFT_PARAMS
CONTRAST = None
EDGE = None
MAX_SIDE = config.MAX_SIDE


# index
def step_index():
    """解析标注 -> images.csv / queries.csv / gt.json / dataset_stats.json。"""
    stats = dataset.build_index()
    index = dataset.ImageIndex.load()
    verify = dataset.verify_dataset(index, dataset.load_queries())
    stats["verify"] = verify
    dataset.save_json(stats, config.STATS_JSON)


# extract
def _extract_init():
    cv2.setNumThreads(1)


def step_extract():
    """对全库提特征，一图一个 npz，支持断点续跑与多进程。"""
    import concurrent.futures as cf

    index = dataset.ImageIndex.load()
    ids = index.ids[:LIMIT] if LIMIT else index.ids
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    params = dict(config.SIFT_PARAMS)
    if NFEATURES:
        params["nfeatures"] = NFEATURES
    if CONTRAST:
        params["contrastThreshold"] = CONTRAST
    if EDGE:
        params["edgeThreshold"] = EDGE

    todo = []
    for iid in ids:
        path = bow.feature_path(iid)
        if OVERWRITE or not path.exists():
            todo.append((iid, index.abs_path(iid), str(path), params, None, MAX_SIDE))
    sm_path = config.feature_dir() / "summary.json"
    print(f"[extract] 待提取 {len(todo)}/{len(ids)} 张，进程 {WORKERS}", flush=True)
    if not todo and sm_path.exists():       # 别用空跑覆盖原有的耗时统计
        print("[extract] 特征已齐全，跳过（要重算请把 OVERWRITE 设为 True）", flush=True)
        return

    t0, fails = time.perf_counter(), 0
    with cf.ProcessPoolExecutor(max_workers=WORKERS, initializer=_extract_init) as ex:
        for r in ex.map(bow.extract_and_save, todo, chunksize=8):
            if not r["ok"]:
                fails += 1
                print(f"  失败 {r['image_id']}: {r['error']}", flush=True)
    elapsed = time.perf_counter() - t0

    summary = bow.summarize_feature_dir()
    summary.update({"params": params, "elapsed_s": round(elapsed, 2),
                    "throughput_img_s": round(len(todo) / max(elapsed, 1e-9), 2),
                    "n_failed": fails})
    dataset.save_json(summary, sm_path)
    print(f"[extract] {summary['n_images']} 张，均值 {summary['n_kp_mean']:.0f} 个/图，"
          f"{elapsed:.1f}s，{summary['throughput_img_s']:.1f} 图/s", flush=True)


# vocab
def step_vocab():
    """训练主方案与消融需要的词典；样本只采一次，rootSIFT 在行上可复用。"""
    need = [(k, ROOT_SIFT) for k in K_LIST]
    need += [(e["k"], e["root_sift"]) for e in EXPERIMENTS]
    todo = [c for c in dict.fromkeys(need)
            if OVERWRITE or not config.vocab_path(*c).exists()]
    if not todo:
        print("[vocab] 词典都已存在，跳过（要重训请把 OVERWRITE 设为 True）", flush=True)
        return

    ids = dataset.vocab_train_ids(dataset.ImageIndex.load(), VOCAB_IMAGES, VOCAB_SEED)
    X_raw, info = bow.sample_descriptors(ids, per_image=VOCAB_PER_IMAGE,
                                         root_sift_flag=False, seed=VOCAB_SEED)
    print(f"[vocab] 样本 {info['n_descriptors']:,} x {info['dim']}，训练 {todo}", flush=True)

    runs = []
    for k, root_sift in todo:
        X = bow.root_sift(X_raw) if root_sift else X_raw
        res = bow.train_vocabulary(k=k, image_ids=ids, per_image=VOCAB_PER_IMAGE,
                                   iters=VOCAB_ITERS, tol=VOCAB_TOL, seed=VOCAB_SEED,
                                   root_sift_flag=root_sift, X=X, sample_info=info)
        meta = res["meta"]
        runs.append({"k": k, "root_sift": root_sift, "n_descriptors": meta["n_descriptors"],
                     "n_iter": meta["n_iter"], "final_inertia": meta["final_inertia"],
                     "time_s": meta["time_s"], "file_mb": meta["file_mb"]})

    out = config.RESULTS_DIR / "vocab_sift_summary.json"
    old = dataset.load_json(out) if out.exists() else {}
    merged = {(int(r["k"]), bool(r.get("root_sift", True))): r for r in old.get("runs", [])}
    merged.update({(int(r["k"]), bool(r["root_sift"])): r for r in runs})   # 同配置覆盖
    out_runs = [{"k": k, "root_sift": rs,
                 **{kk: v for kk, v in r.items() if kk not in ("k", "root_sift")}}
                for (k, rs), r in sorted(merged.items())]
    dataset.save_json({"sample": info, "runs": out_runs}, out)
    print(f"[vocab] 汇总 -> {out}", flush=True)


# encode
def step_encode():
    """按 EXPERIMENTS 需要的 (K, α, rootSIFT) 逐个编码，已有的跳过。"""
    need = [(K_MAIN, POWER, ROOT_SIFT)]
    need += [(e["k"], e["power"], e["root_sift"]) for e in EXPERIMENTS]
    todo = [c for c in dict.fromkeys(need) if OVERWRITE or not config.bow_path(*c).exists()]
    if not todo:
        print("[encode] BoW 矩阵都已存在，跳过（要重算请把 OVERWRITE 设为 True）", flush=True)
        return
    for k, power, root_sift in todo:
        res = bow.encode_dataset(k=k, workers=WORKERS, power=power,
                                 root_sift_flag=root_sift, limit=LIMIT)
        meta = res["meta"]
        print(f"[encode] k={k} α={power} rootSIFT={root_sift}：{meta['n_images']} 张，"
              f"每图唯一词 {meta['unique_words_per_image_mean']:.0f}/{k}，"
              f"死词 {meta['dead_words']}", flush=True)


# eval
def step_eval():
    """单配置评估：指标表、逐查询明细和 markdown 报告。"""
    res = evaluate.evaluate_bow(K_MAIN, power=POWER, query_mode=QUERY_MODE,
                                root_sift_flag=ROOT_SIFT)
    s, results = res["summary"], res["results"]

    report = config.RESULTS_DIR / f"report_{s['tag']}.md"
    report.write_text(evaluate.markdown_report(s, results) + "\n", encoding="utf-8")
    print(f"[eval] 报告 -> {report}", flush=True)


# experiments
def _exp_available(e):
    return (config.bow_path(e["k"], e["power"], e["root_sift"]).exists()
            and config.vocab_path(e["k"], e["root_sift"]).exists())


def step_experiments():
    """跑完整消融矩阵，汇总成表。"""
    runs, missing, table = [], [], []
    for e in EXPERIMENTS:
        if not _exp_available(e):
            missing.append(e["name"])
            print(f"[exp] 跳过 {e['name']}：缺少词典或 BoW 文件", flush=True)
            continue
        print(f"[exp] {e['name']}：K={e['k']} power={e['power']} "
              f"rootSIFT={e['root_sift']} query={e['query_mode']}", flush=True)
        r = evaluate.evaluate_bow(e["k"], power=e["power"], query_mode=e["query_mode"],
                                  root_sift_flag=e["root_sift"], tag=e["tag"], verbose=False)
        s = dict(r["summary"])
        s["eval_tag"] = e["tag"]          # 产物文件名
        s["tag"] = e["name"]              # 图表与文档里的显示名
        s["note"] = e["note"]
        runs.append(s)
        table.append({"tag": s["tag"], "note": s["note"], "K": s["k"], "power": s["power"],
                      "rootSIFT": int(s["root_sift"]), "query": s["query_mode"],
                      "images": s["n_db_images"], **{m: s.get(m) for m in METRICS},
                      "mAP_median": s.get("mAP_median"), "mAP_std": s.get("mAP_std"),
                      "median_first_pos_rank": s.get("median_first_pos_rank"),
                      "n_queries_no_hit": s.get("n_queries_no_hit"),
                      "encode_time_s": s.get("encode_time_s")})
        print(f"       mAP={s['mAP']:.4f} P@10={s['P@10']:.4f} R@10={s['R@10']:.4f}", flush=True)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset.write_csv(table, config.RESULTS_DIR / "experiments.csv",
                      ["tag", "note", "K", "power", "rootSIFT", "query", "images", *METRICS,
                       "mAP_median", "mAP_std", "median_first_pos_rank",
                       "n_queries_no_hit", "encode_time_s"])
    dataset.save_json({"runs": runs, "missing": missing},
                      config.RESULTS_DIR / "experiments_full.json")

    lines = ["# 消融实验结果", "",
             "所有配置共用同一图像库与评估协议（正样本 good ∪ ok，剔除 junk 与查询图自身）。", "",
             "| 配置 | K | power | rootSIFT | 查询 | mAP | P@10 | R@10 | 说明 |",
             "|---|---:|---:|:--:|:--:|---:|---:|---:|---|"]
    for s in runs:
        lines.append(f"| `{s['tag']}` | {s['k']} | {s['power']} | "
                     f"{'是' if s['root_sift'] else '否'} | {s['query_mode']} | "
                     f"{s['mAP']:.4f} | {s['P@10']:.4f} | {s['R@10']:.4f} | {s['note']} |")
    if missing:
        lines += ["", f"缺少产物的配置：{', '.join(missing)}"]
    (config.RESULTS_DIR / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[exp] 汇总 -> results/experiments.csv / .md / _full.json", flush=True)


STEPS = {"index": step_index, "extract": step_extract, "vocab": step_vocab,
         "encode": step_encode, "eval": step_eval, "experiments": step_experiments}


def main():
    """按 TASKS 的顺序跑完，已有的产物自动跳过。"""
    config.ensure_dirs()
    t_all = time.perf_counter()
    for name in TASKS:
        if name not in STEPS:
            raise SystemExit(f"未知步骤 {name!r}，可选：{list(STEPS)}")
        print(f"\n===== {name} =====", flush=True)
        t0 = time.perf_counter()
        STEPS[name]()
        print(f"[{name}] {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"[done] 全部用时 {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
