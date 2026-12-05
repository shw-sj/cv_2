"""数据层：图像/JSON/CSV 读写、Oxford5k 索引构建与标注校验。"""
import csv
import glob
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import config
else:
    import config


# 图像读取
def imread(path, flags=cv2.IMREAD_COLOR):
    """读图；cv2.imread 遇到非 ASCII 路径会返回 None，退回 imdecode。"""
    img = cv2.imread(str(path), flags)
    if img is not None:
        return img
    if not Path(path).exists():
        raise FileNotFoundError(f"图像不存在: {path}")
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def _shrink(img, max_side):
    """长边超限时等比缩小，省内存。"""
    h, w = img.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return img
    s = max_side / float(max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def read_gray(path, max_side=None):
    return _shrink(imread(path, cv2.IMREAD_GRAYSCALE), max_side)


def read_color(path, max_side=None):
    return _shrink(imread(path, cv2.IMREAD_COLOR), max_side)


def crop_roi(img, roi, pad=0):
    """按 (x1, y1, x2, y2) 裁剪，左上原点，越界自动收进图像。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in roi)
    x1 = max(0, min(x1 - pad, w - 1))
    y1 = max(0, min(y1 - pad, h - 1))
    x2 = max(x1 + 1, min(x2 + pad, w))
    y2 = max(y1 + 1, min(y2 + pad, h))
    return img[y1:y2, x1:x2]


# JSON / CSV / 控制台
def save_json(obj, path, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(rows, path, fields=None):
    """utf-8-sig 让 Excel 直接打开不乱码。"""
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in fields} for r in rows)


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# 标注结构
@dataclass
class Query:
    """一个查询：查询图上的 ROI + good/ok/junk 标注。"""

    query_id: str
    image_id: str
    roi: tuple
    building: str
    good: list = field(default_factory=list)
    ok: list = field(default_factory=list)
    junk: list = field(default_factory=list)

    @property
    def positives(self):
        """正样本 = good ∪ ok，保序去重。"""
        return list(dict.fromkeys(self.good + self.ok))

    def to_dict(self):
        return {"query_id": self.query_id, "image_id": self.image_id,
                "roi": [round(float(v), 1) for v in self.roi], "building": self.building,
                "good": self.good, "ok": self.ok, "junk": self.junk,
                "positives": self.positives}


class ImageIndex:
    """图像库索引：image_id -> images.csv 里的相对路径。"""

    def __init__(self, rows):
        self.rows = list(rows)
        self.ids = [r["image_id"] for r in self.rows]
        self._paths = {r["image_id"]: r["path"] for r in self.rows}

    def abs_path(self, image_id):
        p = Path(self._paths[image_id])
        return str(p if p.is_absolute() else config.ROOT / p)

    @classmethod
    def load(cls, csv_path=config.IMAGES_CSV):
        return cls(sorted(read_csv(csv_path), key=lambda r: r["image_id"]))


def _read_list(path):
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                out.append(line.split()[0])
    return out


def parse_query_file(query_txt, gt_dir):
    """解析 `<building>_<i>_query.txt`：首行 `oxc1_<image_id> x1 y1 x2 y2`。"""
    query_txt, gt_dir = Path(query_txt), Path(gt_dir)
    stem = query_txt.name[: -len("_query.txt")]
    tokens = query_txt.read_text(encoding="utf-8", errors="ignore").split()
    if len(tokens) < 5:
        raise ValueError(f"query 文件格式不正确: {query_txt} -> {tokens}")
    return Query(query_id=stem,
                 image_id=tokens[0].replace("oxc1_", "").strip(),
                 roi=tuple(float(v) for v in tokens[1:5]),
                 building=stem.rsplit("_", 1)[0],
                 good=_read_list(gt_dir / f"{stem}_good.txt"),
                 ok=_read_list(gt_dir / f"{stem}_ok.txt"),
                 junk=_read_list(gt_dir / f"{stem}_junk.txt"))


def load_queries(gt_dir=config.GT_DIR):
    files = sorted(glob.glob(os.path.join(str(gt_dir), "*_query.txt")))
    if not files:
        raise FileNotFoundError(f"在 {gt_dir} 下没有找到 *_query.txt")
    return sorted((parse_query_file(f, gt_dir) for f in files), key=lambda q: q.query_id)


def scan_images(images_dir=config.IMAGES_DIR):
    files = sorted(glob.glob(os.path.join(str(images_dir), "*.jpg")))
    return [os.path.splitext(os.path.basename(p))[0] for p in files]


# 索引构建
def build_index(images_dir=config.IMAGES_DIR, gt_dir=config.GT_DIR,
                out_dir=config.INDEX_DIR, verbose=True):
    """写 images.csv / queries.csv / gt.json / dataset_stats.json。"""
    images_dir, gt_dir, out_dir = Path(images_dir), Path(gt_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_ids = scan_images(images_dir)
    if not image_ids:
        raise FileNotFoundError(f"{images_dir} 下没有图像")
    queries = load_queries(gt_dir)
    id_set = set(image_ids)
    query_image_ids = {q.image_id for q in queries}
    missing = sorted(query_image_ids - id_set)
    if missing:
        raise FileNotFoundError(f"查询图像不在图像库中: {missing[:5]}")

    image_root = images_dir.resolve()
    if image_root.is_relative_to(config.ROOT):
        image_root = image_root.relative_to(config.ROOT)
    write_csv([{"image_id": iid,
                "path": str(image_root / f"{iid}.jpg"),
                "building": config.building_of(iid),
                "is_query_image": int(iid in query_image_ids)} for iid in image_ids],
              out_dir / "images.csv", ["image_id", "path", "building", "is_query_image"])

    query_rows, gt = [], {}
    for q in queries:
        positives, junk = q.positives, set(q.junk)
        unknown = sorted((set(positives) | junk) - id_set)
        if unknown:
            raise ValueError(f"{q.query_id} 的标注图像不在库中: {unknown[:5]}")
        overlap = set(positives) & junk
        if overlap:
            raise ValueError(f"{q.query_id} 的正样本与 junk 重叠: {sorted(overlap)[:5]}")
        x1, y1, x2, y2 = (round(float(v), 1) for v in q.roi)
        query_rows.append({"query_id": q.query_id, "image_id": q.image_id,
                           "x1": x1, "y1": y1, "x2": x2, "y2": y2, "building": q.building,
                           "n_good": len(q.good), "n_ok": len(q.ok),
                           "n_junk": len(q.junk), "n_positives": len(positives)})
        gt[q.query_id] = q.to_dict()
    write_csv(query_rows, out_dir / "queries.csv",
              ["query_id", "image_id", "x1", "y1", "x2", "y2", "building",
               "n_good", "n_ok", "n_junk", "n_positives"])
    save_json(gt, out_dir / "gt.json")

    counts = Counter(config.building_of(iid) for iid in image_ids)
    qcounts = Counter(q.building for q in queries)
    pos_counts = Counter()
    for q in queries:
        pos_counts[q.building] += len(q.positives)
    per_building = {b: {"n_images": counts.get(b, 0), "n_queries": qcounts.get(b, 0),
                        "n_positives": pos_counts.get(b, 0),
                        "is_query_building": b in config.QUERY_BUILDINGS}
                    for b in sorted(set(counts) | set(qcounts))}

    n_pos = sum(len(q.positives) for q in queries)
    stats = {
        "n_images": len(image_ids),
        "n_query_images": len(query_image_ids),
        "n_queries": len(queries),
        "n_query_buildings": len({q.building for q in queries}),
        "n_positives_total": n_pos,
        "n_positives_per_query_mean": round(n_pos / max(len(queries), 1), 3),
        "n_junk_total": sum(len(q.junk) for q in queries),
        "n_good_total": sum(len(q.good) for q in queries),
        "n_ok_total": sum(len(q.ok) for q in queries),
        "per_building": per_building,
        "protocol": {"positives": "good ∪ ok", "ignored": "junk（排序时剔除）",
                     "self_excluded": True, "metric": "AP / mAP（Oxford5k 标准）"},
    }
    save_json(stats, out_dir / "dataset_stats.json")
    if verbose:
        print(f"[index] 图像 {len(image_ids)} 张，查询 {len(queries)} 个，"
              f"正样本 {n_pos} 个（平均 {n_pos / max(len(queries), 1):.1f}/查询）", flush=True)
    return stats


def vocab_train_ids(image_index, n_images=config.VOCAB_TRAIN_IMAGES, seed=config.VOCAB_SEED):
    """抽样训练词典的图像，排除 55 张查询图，避免词典提前见过查询目标。"""
    rng = np.random.default_rng(seed)
    query_ids = {r["image_id"] for r in image_index.rows if int(r.get("is_query_image", 0)) == 1}
    pool = [iid for iid in image_index.ids if iid not in query_ids]
    n = min(n_images, len(pool))
    return sorted(pool[i] for i in rng.choice(len(pool), size=n, replace=False))


def verify_dataset(image_index, queries, verbose=True):
    """一致性检查：ROI 是否越界、标注图像是否存在。只读 55 张查询图。"""
    problems, roi_sizes = [], []
    known = set(image_index.ids)
    for q in queries:
        if q.image_id not in known:
            problems.append(f"{q.query_id}: 查询图像 {q.image_id} 不在库中")
            continue
        h, w = read_gray(image_index.abs_path(q.image_id)).shape[:2]
        x1, y1, x2, y2 = q.roi
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            problems.append(f"{q.query_id}: ROI {q.roi} 越界 (图像 {w}x{h})")
        roi_sizes.append(((x2 - x1) * (y2 - y1)) / float(w * h))
        for name, ids in (("good", q.good), ("ok", q.ok), ("junk", q.junk)):
            miss = [i for i in ids if i not in known]
            if miss:
                problems.append(f"{q.query_id}: {name} 中 {len(miss)} 张图不在库中，如 {miss[:3]}")
    if verbose:
        if problems:
            print(f"[verify] 发现 {len(problems)} 个问题：", flush=True)
            for p in problems[:20]:
                print("   -", p, flush=True)
        else:
            print("[verify] 通过：ROI 合法，标注图像存在，正样本与 junk 无冲突", flush=True)
    return {"ok": not problems, "problems": problems,
            "roi_area_ratio_mean": round(sum(roi_sizes) / max(len(roi_sizes), 1), 3),
            "roi_area_ratio_min": round(min(roi_sizes), 3) if roi_sizes else None,
            "roi_area_ratio_max": round(max(roi_sizes), 3) if roi_sizes else None}
