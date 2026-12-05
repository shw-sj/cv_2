# -*- coding: utf-8 -*-
"""特征提取（B 的模块，A 已铺好接口与可运行的兜底实现）。"""


from __future__ import annotations

import numpy as np

from core.utils import BadImageError, imread_rgb, l2_normalize, resize_long_side, to_gray_float

MAX_SIDE = 720          # 长边超过这个就缩放，控制单图耗时（仅兜底实现用）
PYRAMID = (1.0, 0.7, 0.5)
MAX_KP_PER_LEVEL = 220
MAX_KP_TOTAL = 600

_HAS_CV2: bool | None = None


def root_sift(desc: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """rootSIFT：L1 归一化 → 开方 → L2 归一化。与 B 的编码保持一致。"""
    if len(desc) == 0:
        return desc.astype(np.float32)
    d = np.abs(desc).astype(np.float32)
    d /= np.maximum(d.sum(axis=1, keepdims=True), eps)
    return l2_normalize(np.sqrt(d))


def _cv2():
    """惰性导入 OpenCV；没有就返回 None（不抛异常）。"""
    global _HAS_CV2
    if _HAS_CV2 is None:
        try:
            import cv2  # noqa: F401
            _HAS_CV2 = True
        except Exception:
            _HAS_CV2 = False
    if not _HAS_CV2:
        return None
    import cv2
    return cv2


def has_opencv() -> bool:
    return _cv2() is not None


# ================================================================ 公开接口
def extract(img_path, method: str = "auto"):
    """提取特征。

    Args:
        img_path: 图片路径（支持中文）。
        method: "auto" 有 cv2 用 SIFT，否则兜底；"sift" 强制 cv2；"fallback" 强制内置。

    Returns:
        kp: float32[N,4]，列 = (x, y, scale, angle_deg)
        desc: float32[N,128]，已 L2 归一化
    """
    rgb = imread_rgb(img_path)
    return extract_from_array(rgb, method=method)


def extract_from_array(rgb: np.ndarray, method: str = "auto"):
    """从 RGB uint8 数组提取，便于脚本批量处理时复用解码结果。"""
    if method == "auto":
        method = "sift" if has_opencv() else "fallback"
    if method == "sift" and has_opencv():
        return _extract_with_cv2(rgb)
    return _extract_fallback(rgb)


def save_features(path, kp: np.ndarray, desc: np.ndarray) -> None:
    np.savez_compressed(path, kp=kp.astype(np.float32), desc=desc.astype(np.float32))


def load_features(path):
    with np.load(path) as f:
        return f["kp"].astype(np.float32), f["desc"].astype(np.float32)


# ================================================================ OpenCV SIFT
def _extract_with_cv2(rgb: np.ndarray):
    from config import CFG

    cv2 = _cv2()
    bgr = rgb[..., ::-1].copy()
    detector = cv2.SIFT_create(nfeatures=CFG.sift_nfeatures, contrastThreshold=0.04,
                               edgeThreshold=10, sigma=1.6, nOctaveLayers=3)
    kps, desc = detector.detectAndCompute(bgr, None)
    if desc is None or len(kps) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32))

    kp = np.array([[k.pt[0], k.pt[1], k.size, k.angle if k.angle >= 0 else 0.0]
                   for k in kps], dtype=np.float32)
    desc = np.asarray(desc, dtype=np.float32)
    if desc.shape[1] != 128:
        raise BadImageError(f"cv2 描述子维度为 {desc.shape[1]}，本项目要求 128")
    desc = root_sift(desc) if CFG.root_sift else l2_normalize(desc)
    return kp, desc


# ================================================================ 兜底：迷你 SIFT
def _extract_fallback(rgb: np.ndarray):
    work = resize_long_side(rgb, MAX_SIDE)
    base_w = work.shape[1]
    gray = to_gray_float(work)

    all_kp = []
    all_desc = []
    for f in PYRAMID:
        if f == 1.0:
            level = gray
        else:
            level = _resize_gray(gray, f)
        kps = _detect_harris(level, f, MAX_KP_PER_LEVEL)
        if len(kps) == 0:
            continue
        kps = _assign_orientation(level, kps)
        desc = _describe(level, kps)
        all_kp.append(kps)
        all_desc.append(desc)

    if not all_kp:
        return (np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32))

    kp = np.vstack(all_kp)
    desc = np.vstack(all_desc)

    # 统一映射回"工作分辨率"坐标；调用方若需要原图坐标，按比例换算（本项目中
    # 特征只用于匹配，坐标在同一坐标系内自洽即可，故保留工作分辨率坐标）。
    if len(kp) > MAX_KP_TOTAL:
        order = np.argsort(-kp[:, 2])[:MAX_KP_TOTAL]   # 尺度大的（更稳定）优先
        kp, desc = kp[order], desc[order]
    from config import CFG
    desc = root_sift(desc) if CFG.root_sift else l2_normalize(desc)
    return kp.astype(np.float32), desc.astype(np.float32)


def _resize_gray(gray: np.ndarray, factor: float) -> np.ndarray:
    from PIL import Image

    h, w = gray.shape
    size = (max(8, int(round(w * factor))), max(8, int(round(h * factor))))
    im = Image.fromarray((gray * 255).clip(0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """积分图实现 O(1) 均值滤波。"""
    h, w = a.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h)
    y1 = np.clip(ys + r + 1, 0, h)
    x0 = np.clip(xs - r, 0, w)
    x1 = np.clip(xs + r + 1, 0, w)
    s = ii[np.ix_(y1, x1)] - ii[np.ix_(y0, x1)] - ii[np.ix_(y1, x0)] + ii[np.ix_(y0, x0)]
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return (s / np.maximum(area, 1)).astype(np.float32)


def _detect_harris(level: np.ndarray, factor: float, max_n: int) -> np.ndarray:
    """Harris 角点检测 + 3x3 非极大抑制。返回 [N,4]：(x, y, scale, 0)。"""
    gy, gx = np.gradient(level)
    r_box = 2
    sxx = _box_mean(gx * gx, r_box)
    syy = _box_mean(gy * gy, r_box)
    sxy = _box_mean(gx * gy, r_box)
    k = 0.04
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    resp = det - k * trace * trace

    border = 10
    resp[:border, :] = 0
    resp[-border:, :] = 0
    resp[:, :border] = 0
    resp[:, -border:] = 0

    # 非极大抑制（3x3）
    m = resp.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            m = np.maximum(m, np.roll(np.roll(resp, dy, 0), dx, 1))
    peaks = (resp >= m) & (resp > 0)
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return np.zeros((0, 4), np.float32)

    vals = resp[ys, xs]
    thr = np.percentile(vals, 70)          # 去掉最弱的一批，控制数量
    keep = vals >= max(thr, 1e-6)
    xs, ys, vals = xs[keep], ys[keep], vals[keep]

    if len(xs) > max_n:
        order = np.argsort(-vals)[:max_n]
        xs, ys = xs[order], ys[order]

    return np.stack([xs.astype(np.float32), ys.astype(np.float32),
                     np.full(len(xs), factor, np.float32),
                     np.zeros(len(xs), np.float32)], axis=1)


def _assign_orientation(level: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """梯度方向直方图定主方向（36 bin，抛物线插值）。"""
    gy, gx = np.gradient(level)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    nbins = 36
    out = kps.copy()
    h, w = level.shape

    for i, (x, y, f, _) in enumerate(kps):
        r = max(4.0, 6.0 * f)
        x0, x1 = int(max(0, x - r)), int(min(w, x + r + 2))
        y0, y1 = int(max(0, y - r)), int(min(h, y + r + 2))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        sub_m = mag[y0:y1, x0:x1]
        sub_a = ang[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sigma = r / 2.0
        wgt = sub_m * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma))
        bins = np.floor(sub_a / (2 * np.pi) * nbins).astype(np.int32) % nbins
        hist = np.bincount(bins.ravel(), weights=wgt.ravel(), minlength=nbins)
        hist = _smooth_circ(hist)
        peak = int(np.argmax(hist))
        left, center, right = hist[(peak - 1) % nbins], hist[peak], hist[(peak + 1) % nbins]
        denom = (left - 2 * center + right)
        offset = 0.5 * (left - right) / denom if abs(denom) > 1e-9 else 0.0
        out[i, 3] = float(np.degrees((peak + np.clip(offset, -0.5, 0.5)) * 2 * np.pi / nbins))
    return out


def _smooth_circ(hist: np.ndarray) -> np.ndarray:
    k = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    out = np.zeros_like(hist)
    n = len(hist)
    for i in range(n):
        s = 0.0
        for j, kv in enumerate(k):
            s += kv * hist[(i + j - 2) % n]
        out[i] = s
    return out


def _bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """双线性采样，越界处为 0。"""
    h, w = img.shape
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1, y1 = x0 + 1, y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    xf = np.where(valid, xs - x0, 0.0).astype(np.float32)
    yf = np.where(valid, ys - y0, 0.0).astype(np.float32)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    x1c = np.clip(x1, 0, w - 1)
    y1c = np.clip(y1, 0, h - 1)
    v = (img[y0c, x0c] * (1 - xf) * (1 - yf) + img[y0c, x1c] * xf * (1 - yf) +
         img[y1c, x0c] * (1 - xf) * yf + img[y1c, x1c] * xf * yf)
    return v.astype(np.float32), valid


def _describe(level: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """SIFT 风格描述子：4x4 子区 × 8 方向 = 128 维，按主方向旋转、按尺度定窗。"""
    gy, gx = np.gradient(level)
    mag = np.hypot(gx, gy)
    n = len(kps)
    desc = np.zeros((n, 128), np.float32)
    if n == 0:
        return desc

    sub, per = 4, 4                     # 4x4 子区，每子区 4x4 采样点
    samples = sub * per                 # 16x16 = 256 个采样点
    # 采样点覆盖 [-R, R] 的窗口，R 随尺度变化
    for i in range(n):
        x, y, f, theta = kps[i]
        R = 14.0 * f
        t = np.linspace(-R + R / (2 * per), R - R / (2 * per), samples, dtype=np.float32)
        gx_off, gy_off = np.meshgrid(t, t)       # [16,16]
        cos, sin = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        # 反向旋转采样坐标，使描述子对旋转不变
        xr = (gx_off * cos + gy_off * sin) + x
        yr = (-gx_off * sin + gy_off * cos) + y
        m, valid = _bilinear(mag, xr, yr)
        ax, _ = _bilinear(gx, xr, yr)
        ay, _ = _bilinear(gy, xr, yr)
        angle = np.mod(np.arctan2(ay, ax) - np.radians(theta), 2 * np.pi)
        m = np.where(valid, m, 0.0)

        bin_idx = np.minimum((angle / (2 * np.pi) * 8).astype(np.int32), 7)
        # 子区索引：网格第 i 行属于第 i//4 个子区，列同理
        cell = np.arange(samples) // per          # 0..3
        sub_r = np.repeat(cell, samples).reshape(samples, samples)
        sub_c = np.tile(cell, samples).reshape(samples, samples)
        flat = (sub_r * sub + sub_c) * 8 + bin_idx
        hist = np.bincount(flat.ravel(), weights=m.ravel(), minlength=128)
        desc[i] = hist

    desc = l2_normalize(desc)
    # SIFT 标准：截断 0.2 再归一化，抑制孤立的强梯度
    desc = np.minimum(desc, 0.2)
    desc = l2_normalize(desc)
    return desc.astype(np.float32)


# ================================================================ 自检
if __name__ == "__main__":
    import sys
    from core.utils import timer

    if len(sys.argv) < 2:
        print("用法: python -m core.features <图片路径>")
        sys.exit(0)
    t = {}
    with timer(t):
        kp, desc = extract(sys.argv[1])
    print(f"method={'sift(cv2)' if has_opencv() else 'fallback'}  "
          f"kp={kp.shape} desc={desc.shape}  {t['ms']:.0f} ms")
