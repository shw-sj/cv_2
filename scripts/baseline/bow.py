"""特征链路：SIFT 提取 → K-均值视觉词典 → tf-idf BoW 编码。
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import config, dataset
else:
    import config
    import dataset

DESC_DIM, DESC_DTYPE = 128, np.float32   # SIFT 描述子 4×4×8 = 128 维


# 描述子变换
def root_sift(desc, eps=1e-7):
    """rootSIFT：L1 归一化后开方，d = sqrt(d / (||d||_1 + eps))。"""
    d = np.asarray(desc, dtype=np.float32).copy()
    if d.size == 0:
        return d
    d /= d.sum(axis=1, keepdims=True) + eps
    np.sqrt(d, out=d)
    return d


def to_encoding_matrix(desc, root_sift_flag=True):
    """存储的描述子 -> 聚类/量化矩阵；rootSIFT 只在这里施加一次。"""
    d = np.asarray(desc, dtype=np.float32)
    return root_sift(d) if root_sift_flag else d


# 特征提取
_EXTRACTORS = {}


def make_extractor(params=None):
    """按参数缓存 SIFT 提取器，重复调用复用同一对象。"""
    params = dict(params or config.SIFT_PARAMS)
    key = json.dumps(params, sort_keys=True)
    if key not in _EXTRACTORS:
        _EXTRACTORS[key] = cv2.SIFT_create(**params)
    return _EXTRACTORS[key]


def keypoints_to_array(kps):
    """KeyPoint 列表 -> float32[N,5]：(x, y, size, angle, response)。"""
    if not kps:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array([[k.pt[0], k.pt[1], k.size, k.angle, k.response] for k in kps],
                    dtype=np.float32)


def extract_from_gray(gray, params=None, mask=None):
    """灰度图 -> (kp[N,5], desc[N,128], 耗时 ms)。"""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    t0 = time.perf_counter()
    kps, desc = make_extractor(params).detectAndCompute(gray, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if desc is None:
        desc = np.zeros((0, DESC_DIM), dtype=DESC_DTYPE)
    else:
        desc = np.ascontiguousarray(desc.astype(DESC_DTYPE, copy=False))
    return keypoints_to_array(kps or []), desc, elapsed_ms


def extract_from_path(path, params=None, roi=None, max_side=config.MAX_SIDE):
    """读图并提特征；roi=(x1,y1,x2,y2) 时先裁剪。"""
    gray = dataset.read_gray(path, max_side=max_side)
    if roi is not None:
        gray = dataset.crop_roi(gray, roi)
    kp, desc, ms = extract_from_gray(gray, params)
    return {"kp": kp, "desc": desc,
            "meta": {"params": dict(params or config.SIFT_PARAMS),
                     "width": int(gray.shape[1]), "height": int(gray.shape[0]),
                     "n_kp": int(kp.shape[0]), "time_ms": round(ms, 3),
                     "roi": list(roi) if roi is not None else None}}


# 特征存档：一图一个 npz
def feature_path(image_id, base_dir=None):
    return (Path(base_dir) if base_dir else config.feature_dir()) / f"{image_id}.npz"


def save_features(path, kp, desc, meta):
    """存 npz，不压缩：描述子近似随机，压缩收益低而加载更慢。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, kp=kp, desc=desc, meta=np.array(json.dumps(meta, ensure_ascii=False)))


def load_features(path, root_sift_flag=False):
    """读 npz -> (kp, desc, meta)。

    root_sift_flag 默认 False：编码路径由 counts_from_descriptors 统一施加一次，
    否则库端会开两次方、查询端只开一次，两边空间不一致。
    """
    with np.load(str(path), allow_pickle=False) as z:
        kp, desc = z["kp"], z["desc"]
        meta = json.loads(str(z["meta"])) if "meta" in z else {}
    return kp, (root_sift(desc) if root_sift_flag else desc), meta


def summarize_feature_dir(base_dir=None):
    """汇总特征目录统计，只读 meta。"""
    base = Path(base_dir) if base_dir else config.feature_dir()
    n_kp, times, n_imgs = [], [], 0
    for f in sorted(base.glob("*.npz")):
        try:
            with np.load(str(f), allow_pickle=False) as z:
                meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        except Exception:   # 损坏文件跳过
            continue
        n_kp.append(int(meta.get("n_kp", 0)))
        times.append(float(meta.get("time_ms", 0.0)))
        n_imgs += 1
    if not n_imgs:
        return {"n_images": 0}
    arr = np.asarray(n_kp, dtype=np.float64)
    bins = [0, 250, 500, 750, 1000, 1250, 1500, 2000, 3000, 1e9]
    return {"n_images": n_imgs, "n_kp_total": int(arr.sum()),
            "n_kp_mean": float(arr.mean()), "n_kp_median": float(np.median(arr)),
            "n_kp_min": int(arr.min()), "n_kp_max": int(arr.max()), "desc_dim": DESC_DIM,
            "time_ms_mean": float(np.mean(times)) if times else 0.0,
            "n_kp_hist": np.histogram(arr, bins=bins)[0].tolist()}


def extract_and_save(job):
    """多进程 worker：一张图 提取 -> 存档，单图失败只返回 ok=False。"""
    image_id, image_path, out_path, params, roi, max_side = job
    try:
        res = extract_from_path(image_path, params=params, roi=roi, max_side=max_side)
        save_features(out_path, res["kp"], res["desc"], res["meta"])
        return {"image_id": image_id, "ok": True,
                "n_kp": int(res["kp"].shape[0]), "time_ms": res["meta"]["time_ms"]}
    except Exception as exc:   # 单图失败不中断整批
        return {"image_id": image_id, "ok": False, "error": repr(exc), "n_kp": 0, "time_ms": 0.0}


# 视觉词典：k-means++ 初始化 + Lloyd 迭代
def sample_descriptors(image_ids, per_image=100, root_sift_flag=config.ROOT_SIFT,
                       seed=config.VOCAB_SEED, base_dir=None):
    """每图随机采 per_image 个描述子拼成训练集（按 seed 可复现）。"""
    rng = np.random.default_rng(seed)
    chunks, n_used, n_empty = [], 0, 0
    for iid in image_ids:
        path = feature_path(iid, base_dir)
        if not path.exists():
            n_empty += 1
            continue
        with np.load(str(path), allow_pickle=False) as z:
            X = to_encoding_matrix(z["desc"], root_sift_flag)
        if X.shape[0] == 0:
            n_empty += 1
            continue
        take = min(per_image, X.shape[0])
        chunks.append(X[rng.choice(X.shape[0], size=take, replace=False)])
        n_used += 1
    if not chunks:
        raise RuntimeError("没有采到描述子，先运行 run.py 的 extract 步骤")
    X = np.concatenate(chunks, axis=0)
    return X, {"n_images": n_used, "n_images_missing": n_empty, "n_descriptors": int(X.shape[0]),
               "dim": int(X.shape[1]), "per_image": per_image, "seed": seed}


def _chunk_size(k, target_elems=2e7):
    return max(500, min(50_000, int(target_elems / max(k, 1))))


def assign_labels(X, centroids, chunk=None):
    """分配最近中心 -> (labels int32, dist2)，分块避免 k×N 大矩阵。"""
    X = np.ascontiguousarray(X, dtype=np.float32)
    C = np.ascontiguousarray(centroids, dtype=np.float32)
    chunk = chunk or _chunk_size(C.shape[0])
    c2 = np.einsum("ij,ij->i", C, C)
    labels = np.empty(X.shape[0], dtype=np.int32)
    dist2 = np.empty(X.shape[0], dtype=np.float32)
    for s in range(0, X.shape[0], chunk):
        xb = X[s:s + chunk]
        d = np.einsum("ij,ij->i", xb, xb)[:, None] - 2.0 * (xb @ C.T) + c2[None, :]
        idx = np.argmin(d, axis=1)
        labels[s:s + xb.shape[0]] = idx
        dist2[s:s + xb.shape[0]] = d[np.arange(xb.shape[0]), idx]
    np.maximum(dist2, 0.0, out=dist2)
    return labels, dist2


def kmeans_pp_init(X, k, seed=0, verbose=False):
    """k-means++：按 D(x)² 概率选下一个中心。"""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    C = np.empty((k, X.shape[1]), dtype=np.float32)
    C[0] = X[int(rng.integers(n))]
    d2 = np.einsum("ij,ij->i", X - C[0], X - C[0])
    for j in range(1, k):
        total = float(d2.sum())
        if total <= 0:      # 样本数少于 k，随机补点
            C[j] = X[int(rng.integers(n))]
            continue
        C[j] = X[int(rng.choice(n, p=d2 / total))]
        np.minimum(d2, np.einsum("ij,ij->i", X - C[j], X - C[j]), out=d2)
        if verbose and (j + 1) % 256 == 0:
            print(f"  k-means++ 初始化 {j + 1}/{k}", flush=True)
    return C


def kmeans(X, k, iters=25, tol=1e-4, seed=0, init=None, verbose=True):
    """Lloyd 迭代：min Σ_k Σ_{x∈cluster k} ||x - m_k||²，返回中心与 J 曲线。"""
    X = np.ascontiguousarray(X, dtype=np.float32)
    n, dim = X.shape
    if k > n:
        raise ValueError(f"聚类数 k={k} 大于样本数 {n}")

    t0 = time.perf_counter()
    C = init.astype(np.float32, copy=True) if init is not None else kmeans_pp_init(X, k, seed, verbose)
    hist, prev, n_iter = [], np.inf, 0
    for it in range(iters):
        labels, dist2 = assign_labels(X, C)
        inertia = float(dist2.sum(dtype=np.float64))
        hist.append(inertia)
        counts = np.bincount(labels, minlength=k).astype(np.float64)
        sums = np.empty((k, dim), dtype=np.float64)   # 逐维 bincount 求和，比 add.at 快
        for d in range(dim):
            sums[:, d] = np.bincount(labels, weights=X[:, d], minlength=k)
        nonempty = counts > 0
        C[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)

        empty = np.flatnonzero(~nonempty)             # 空簇用随机样本重播种
        if empty.size:
            rng = np.random.default_rng(seed + it)
            C[empty] = X[rng.choice(n, size=empty.size, replace=False)]

        n_iter = it + 1
        rel = (prev - inertia) / max(abs(prev), 1e-12)
        if verbose:
            print(f"  iter {n_iter:3d}/{iters}  J={inertia:.6e}  空簇={empty.size}", flush=True)
        if np.isfinite(prev) and rel < tol:
            if verbose:
                print(f"  相对下降 {rel:.2e} < tol={tol:g}，提前收敛", flush=True)
            break
        prev = inertia

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"  k-means 完成: k={k} 迭代 {n_iter} 次，用时 {elapsed:.1f}s",
              flush=True)
    return {"centroids": C, "inertia": np.asarray(hist, dtype=np.float64),
            "n_iter": n_iter, "time_s": elapsed}


def train_vocabulary(k=config.VOCAB_SIZE_DEFAULT, image_ids=None,
                     per_image=config.VOCAB_SAMPLE_PER_IMAGE, iters=config.VOCAB_KMEANS_ITERS,
                     tol=config.VOCAB_KMEANS_TOL, seed=config.VOCAB_SEED,
                     root_sift_flag=config.ROOT_SIFT, verbose=True, X=None, sample_info=None):
    """训练并保存词典到 data/vocab/；传入 X 可让多个 K 复用同一批样本。"""
    if X is None:
        if image_ids is None:
            image_ids = dataset.vocab_train_ids(dataset.ImageIndex.load(), config.VOCAB_TRAIN_IMAGES, seed)
        print(f"[vocab] k={k} 训练图像={len(image_ids)} 每图采样={per_image}", flush=True)
        X, sample_info = sample_descriptors(image_ids, per_image=per_image,
                                            root_sift_flag=root_sift_flag, seed=seed)
    sample_info = sample_info or {"n_images": len(image_ids or []), "per_image": per_image,
                                  "n_descriptors": int(X.shape[0]), "seed": seed}
    print(f"[vocab] 训练描述子 {X.shape[0]} x {X.shape[1]}", flush=True)
    res = kmeans(X, k=k, iters=iters, tol=tol, seed=seed, verbose=verbose)

    path = config.vocab_path(k, root_sift_flag)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, centroids=res["centroids"], k=np.array(k), dim=np.array(X.shape[1]),
             seed=np.array(seed), root_sift=np.array(bool(root_sift_flag)),
             inertia=res["inertia"], n_iter=np.array(res["n_iter"]),
             time_s=np.array(res["time_s"]), n_descriptors=np.array(X.shape[0]),
             train_ids=np.array(json.dumps(list(image_ids or []))),
             sample_info=np.array(json.dumps(sample_info, ensure_ascii=False)))
    final_j = float(res["inertia"][-1]) if len(res["inertia"]) else None
    meta = {"k": k, "dim": int(X.shape[1]), "seed": seed, "root_sift": bool(root_sift_flag),
            "n_descriptors": int(X.shape[0]), "n_train_images": sample_info["n_images"],
            "per_image": per_image, "n_iter": int(res["n_iter"]),
            "time_s": round(float(res["time_s"]), 2), "final_inertia": final_j,
            "inertia_curve": [float(v) for v in res["inertia"]],
            "file_mb": round(path.stat().st_size / 1e6, 3), "path": str(path)}
    dataset.save_json(meta, path.with_suffix(".json"))
    print(f"[vocab] 已保存: {path} ({meta['file_mb']:.1f} MB)", flush=True)
    return {"path": path, "meta": meta, "inertia": res["inertia"], "centroids": res["centroids"]}


def load_vocabulary(k=config.VOCAB_SIZE_DEFAULT, root_sift_flag=config.ROOT_SIFT):
    """读词典 -> {centroids [k,dim], k, dim, root_sift, meta}。"""
    path = config.vocab_path(k, root_sift_flag)
    if not path.exists():
        raise FileNotFoundError(f"词典不存在: {path}（先运行 run.py 的 vocab 步骤）")
    with np.load(str(path), allow_pickle=False) as z:
        centroids = np.ascontiguousarray(z["centroids"], dtype=np.float32)
        k_file = int(z["k"]) if "k" in z else k
        root_sift_file = bool(z["root_sift"]) if "root_sift" in z else root_sift_flag
    meta_path = path.with_suffix(".json")
    return {"centroids": centroids, "k": k_file, "dim": int(centroids.shape[1]),
            "root_sift": root_sift_file,
            "meta": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}}


# BoW 编码：硬分配 + tf-idf
def counts_from_descriptors(desc, centroids, root_sift_flag=config.ROOT_SIFT):
    """描述子 -> 视觉单词计数 int32[K]（硬分配到最近中心）。"""
    X = to_encoding_matrix(desc, root_sift_flag)
    k = centroids.shape[0]
    if X.shape[0] == 0:
        return np.zeros(k, dtype=np.int32)
    labels, _ = assign_labels(X, centroids)
    return np.bincount(labels, minlength=k).astype(np.int32)


def compute_idf(counts):
    """idf_w = log(N / df_w)，df 为含该词的图像数，从未出现的词权重置 0。"""
    n = counts.shape[0]
    df = (counts > 0).sum(axis=0).astype(np.float64)
    idf = np.zeros(counts.shape[1], dtype=np.float32)
    nz = df > 0
    idf[nz] = np.log(n / df[nz])
    return idf


def weight_counts(counts, idf=None, power=config.BOW_POWER, l2=config.BOW_L2):
    """计数 -> tf-idf：v_w = (count_w / Σcount)^power · idf_w，末尾 L2 归一化。"""
    c = np.asarray(counts, dtype=np.float32)
    total = c.sum(axis=1, keepdims=True)
    total[total <= 0] = 1.0
    tf = c / total
    if power != 1.0:
        tf = np.power(tf, np.float32(power))
    if idf is not None:
        tf *= idf[None, :].astype(np.float32)
    if l2:
        norm = np.linalg.norm(tf, axis=1, keepdims=True)
        norm[norm <= 0] = 1.0
        tf /= norm
    return tf.astype(np.float32)


_W = {}


def _init_worker(centroids, root_sift_flag):
    cv2.setNumThreads(1)
    _W.update(centroids=centroids, root_sift=root_sift_flag)


def _encode_one(job):
    i, image_id, fpath = job
    try:
        _, desc, _ = load_features(fpath, root_sift_flag=False)
        return i, counts_from_descriptors(desc, _W["centroids"], _W["root_sift"])
    except Exception as exc:   # 单图损坏不中断整批
        print(f"[encode] 失败 {image_id}: {exc}", flush=True)
        return i, np.zeros(int(_W["centroids"].shape[0]), dtype=np.int32)


def encode_dataset(k=config.VOCAB_SIZE_DEFAULT, workers=config.NUM_WORKERS,
                   power=config.BOW_POWER, root_sift_flag=config.ROOT_SIFT,
                   limit=None, verbose=True):
    """编码整个图像库，保存 data/bow/sift_k<k>_p<power>[_raw].npz。"""
    import concurrent.futures as cf

    centroids = load_vocabulary(k, root_sift_flag)["centroids"]
    ids = [iid for iid in dataset.ImageIndex.load().ids if feature_path(iid).exists()]
    if limit:
        ids = ids[:limit]
    if not ids:
        raise RuntimeError("没有可编码的特征文件，先运行 run.py 的 extract 步骤")
    print(f"[encode] k={k} 图像={len(ids)} 进程={workers} power={power}", flush=True)

    counts = np.zeros((len(ids), k), dtype=np.int32)
    jobs = [(i, iid, str(feature_path(iid))) for i, iid in enumerate(ids)]
    t0 = time.perf_counter()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                initargs=(centroids, root_sift_flag)) as ex:
        for n, (i, c) in enumerate(ex.map(_encode_one, jobs, chunksize=16), 1):
            counts[i] = c
            if verbose and n % 500 == 0:
                print(f"  编码 {n}/{len(jobs)}", flush=True)
    elapsed = time.perf_counter() - t0

    idf = compute_idf(counts)
    matrix = weight_counts(counts, idf, power=power, l2=config.BOW_L2)
    nz_per_img = (counts > 0).sum(axis=1)
    meta = {"k": k, "power": power, "n_images": len(ids),
            "n_descriptors": int(counts.sum()), "root_sift": bool(root_sift_flag),
            "encode_time_s": round(elapsed, 2),
            "descriptors_per_image": round(float(counts.sum(axis=1).mean()), 2),
            "unique_words_per_image_mean": round(float(nz_per_img.mean()), 2),
            "dead_words": int((counts.sum(axis=0) == 0).sum()),
            "idf_min": float(idf.min()), "idf_max": float(idf.max()),
            "sparsity": float((counts == 0).mean())}

    path = config.bow_path(k, power, root_sift_flag)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, matrix=matrix, idf=idf, image_ids=np.array(ids), counts=counts,
             meta=np.array(json.dumps(meta, ensure_ascii=False)))
    dataset.save_json(meta, path.with_suffix(".json"))
    print(f"[encode] 已保存 {path} ({path.stat().st_size / 1e6:.1f} MB)，用时 "
          f"{elapsed:.1f}s，每图唯一词 {nz_per_img.mean():.0f}/{k}", flush=True)
    meta["path"] = str(path)
    return {"path": path, "meta": meta, "matrix": matrix, "idf": idf,
            "image_ids": ids, "counts": counts}


class BowIndex:
    """检索封装，A/C 直接用：

        idx = BowIndex(k=1024).load()
        vec = idx.encode_image("query.jpg", roi=(x1, y1, x2, y2))
        hits = idx.search(vec, topk=10)        # [(image_id, cosine), ...]
    """

    def __init__(self, k=config.VOCAB_SIZE_DEFAULT, power=config.BOW_POWER,
                 root_sift_flag=config.ROOT_SIFT, bow_file=None, image_index=None):
        self.k, self.power, self.root_sift_flag = k, power, root_sift_flag
        self.bow_file = Path(bow_file) if bow_file else config.bow_path(k, power, root_sift_flag)
        self.image_index = image_index
        self.matrix = self.idf = self.centroids = None
        self.image_ids, self.meta = [], {}

    def load(self):
        if not self.bow_file.exists():
            raise FileNotFoundError(f"BoW 矩阵不存在: {self.bow_file}（先运行 run.py 的 encode 步骤）")
        with np.load(str(self.bow_file), allow_pickle=False) as z:
            self.matrix = np.ascontiguousarray(z["matrix"], dtype=np.float32)
            self.idf = np.asarray(z["idf"], dtype=np.float32)
            self.image_ids = [str(s) for s in z["image_ids"]]
            self.meta = json.loads(str(z["meta"])) if "meta" in z else {}
        voc = load_vocabulary(self.k, self.root_sift_flag)
        self.centroids, self.k = voc["centroids"], voc["k"]
        if self.image_index is None:
            self.image_index = dataset.ImageIndex.load()
        return self

    def encode_gray(self, gray):
        """灰度图 -> tf-idf BoW 向量。"""
        _, desc, _ = extract_from_gray(gray)
        counts = counts_from_descriptors(desc, self.centroids, self.root_sift_flag)
        return weight_counts(counts[None, :], self.idf, power=self.power, l2=config.BOW_L2)[0]

    def encode_image(self, path, roi=None):
        """图像文件 -> BoW 向量；roi=(x1,y1,x2,y2) 时只编码查询区域。"""
        gray = dataset.read_gray(path, max_side=config.MAX_SIDE)
        return self.encode_gray(dataset.crop_roi(gray, roi) if roi is not None else gray)

    def encode_query_id(self, query_id, gt=None):
        rec = (gt or dataset.load_json(config.GT_JSON))[query_id]
        return self.encode_image(self.image_index.abs_path(rec["image_id"]), roi=rec["roi"])

    def score(self, vec):
        """与库中每张图的余弦相似度（供 A 部分重排前使用）。"""
        if self.matrix is None:
            raise RuntimeError("请先调用 load()")
        return self.matrix @ np.asarray(vec, dtype=np.float32)

    def search(self, vec, topk=10, exclude=(), ignore=()):
        """返回 Top-K [(image_id, cosine)]；exclude=查询图自身，ignore=junk。"""
        scores = self.score(vec)
        bad = set(exclude) | set(ignore)
        if bad:
            scores = np.where([iid not in bad for iid in self.image_ids], scores, -np.inf)
        topk = min(topk, scores.shape[0])
        idx = np.argpartition(-scores, topk - 1)[:topk]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.image_ids[i], float(scores[i])) for i in idx]

    def search_image(self, path, topk=10, roi=None, **kw):
        """图像文件 -> Top-K（roi 可只检索查询区域）。"""
        return self.search(self.encode_image(path, roi=roi), topk=topk, **kw)
