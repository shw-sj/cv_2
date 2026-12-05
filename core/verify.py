# -*- coding: utf-8 -*-
"""几何验证与重排：同词匹配 → ratio test → WGC → RANSAC 仿射估计。"""


from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import CFG

_IDENTITY = np.eye(2, 3, dtype=np.float32)


@dataclass
class VerifyResult:
    inliers: int = 0
    n_matches: int = 0
    H: np.ndarray = field(default_factory=lambda: _IDENTITY.copy())
    wgc_support: int = 0
    ok: bool = False


# ================================================================ 匹配
def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """欧氏距离矩阵，a:[n,128] b:[m,128] → [n,m]。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    d2 = aa + bb - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(d2, 0.0)).astype(np.float32)


def _group_by_word(ids: np.ndarray) -> dict[int, np.ndarray]:
    """词 id → 该词下的描述子下标数组。"""
    ids = np.asarray(ids, dtype=np.int32).ravel()
    if ids.size == 0:
        return {}
    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=len(uniq))
    bounds = np.concatenate([[0], np.cumsum(counts)])
    return {int(u): order[bounds[i]:bounds[i + 1]] for i, u in enumerate(uniq)}


def match_descriptors(q_desc, d_desc, q_ids=None, d_ids=None,
                      ratio: float = 0.75, mutual: bool = True,
                      max_matches: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """返回 (matches[M,2], dists[M])。

    有词 id 时只在同一视觉词内比较（论文做法）；没有则退化为全量匹配。
    """
    q_desc = np.asarray(q_desc, dtype=np.float32)
    d_desc = np.asarray(d_desc, dtype=np.float32)
    if len(q_desc) == 0 or len(d_desc) == 0:
        return np.zeros((0, 2), np.int32), np.zeros(0, np.float32)

    groups: list[tuple[np.ndarray, np.ndarray]]
    if q_ids is not None and d_ids is not None and len(q_ids) == len(q_desc) \
            and len(d_ids) == len(d_desc):
        qg = _group_by_word(q_ids)
        dg = _group_by_word(d_ids)
        common = sorted(set(qg) & set(dg))
        groups = [(qg[w], dg[w]) for w in common]
    else:
        groups = [(np.arange(len(q_desc)), np.arange(len(d_desc)))]

    ms, ds = [], []
    for qi, di in groups:
        D = _pairwise(q_desc[qi], d_desc[di])
        if D.shape[1] == 1:
            best = np.zeros(len(qi), np.int64)
            d1 = D[:, 0]
            d2 = np.full(len(qi), np.inf)
        else:
            order = np.argsort(D, axis=1)
            best = order[:, 0]
            d1 = D[np.arange(len(qi)), best]
            d2 = D[np.arange(len(qi)), order[:, 1]]

        ok = d1 < ratio * d2                       # 只有一个邻居时 d2=inf，自动通过
        if mutual and ok.any():
            nearest_q = np.argmin(D, axis=0)       # 每个库描述子最近的查询描述子
            ok &= nearest_q[best] == np.arange(len(qi))
        if ok.any():
            ms.append(np.stack([qi[ok], di[best[ok]]], axis=1))
            ds.append(d1[ok])

    if not ms:
        return np.zeros((0, 2), np.int32), np.zeros(0, np.float32)

    matches = np.vstack(ms).astype(np.int32)
    dists = np.concatenate(ds).astype(np.float32)
    if len(matches) > max_matches:                 # 距离最小的优先保留
        keep = np.argsort(dists)[:max_matches]
        matches, dists = matches[keep], dists[keep]
    return matches, dists


# ================================================================ 弱几何一致性
def wgc_filter(q_kp, d_kp, matches, scale_bins: int = 10, angle_bins: int = 10,
               min_support: int = 3) -> tuple[np.ndarray, int]:
    """按尺度比 + 角度差的二维直方图过滤离群匹配，返回 (保留的匹配, 峰值支持度)。"""
    if len(matches) < min_support * 2:
        return matches, len(matches)

    s = np.log(np.maximum(d_kp[matches[:, 1], 2], 1e-6)
               / np.maximum(q_kp[matches[:, 0], 2], 1e-6))
    a = np.mod(d_kp[matches[:, 1], 3] - q_kp[matches[:, 0], 3], 360.0)

    s_lo, s_hi = -1.5, 1.5
    if s.max() > s_lo and s.min() < s_hi:
        pass
    s_idx = np.clip(((s - s_lo) / (s_hi - s_lo) * scale_bins).astype(int), 0, scale_bins - 1)
    a_idx = np.clip((a / 360.0 * angle_bins).astype(int), 0, angle_bins - 1)

    hist = np.zeros((scale_bins, angle_bins), np.int32)
    np.add.at(hist, (s_idx, a_idx), 1)
    peak = np.unravel_index(int(np.argmax(hist)), hist.shape)
    support = int(hist[peak])

    # 峰值 bin 的 ±1 邻域（角度方向循环）
    ds = np.abs(s_idx - peak[0])
    da = np.minimum(np.abs(a_idx - peak[1]), angle_bins - np.abs(a_idx - peak[1]))
    keep = (ds <= 1) & (da <= 1)

    if keep.sum() < max(min_support, 3):
        return matches, support
    return matches[keep], support


# ================================================================ RANSAC
def estimate_affine(p1: np.ndarray, p2: np.ndarray, thresh: float = 6.0,
                    iters: int = 200, seed: int = 0) -> tuple[int, np.ndarray, np.ndarray]:
    """RANSAC 估计 p1→p2 的仿射变换。

    Returns:
        (inliers, H[2,3], inlier_mask)
    """
    n = len(p1)
    if n < 3:
        return 0, _IDENTITY.copy(), np.zeros(n, bool)

    rng = np.random.default_rng(seed)
    # 一次性抽 iters 组 3 点，避免 Python 层循环
    sample = np.argsort(rng.random((iters, n)), axis=1)[:, :3]

    A = np.zeros((iters, 6, 6), np.float64)
    b = np.zeros((iters, 6), np.float64)
    for j in range(3):
        x = p1[sample[:, j], 0].astype(np.float64)
        y = p1[sample[:, j], 1].astype(np.float64)
        A[:, 2 * j, 0], A[:, 2 * j, 1], A[:, 2 * j, 2] = x, y, 1.0
        A[:, 2 * j + 1, 3], A[:, 2 * j + 1, 4], A[:, 2 * j + 1, 5] = x, y, 1.0
        b[:, 2 * j] = p2[sample[:, j], 0]
        b[:, 2 * j + 1] = p2[sample[:, j], 1]

    # 伪逆批量求解，退化（共线）样本自动得到最小二乘解
    theta = np.einsum("tij,tj->ti", np.linalg.pinv(A), b)      # [iters,6] = [a,b,c,d,e,f]
    M = np.stack([theta[:, 0:2], theta[:, 3:5]], axis=1)       # [[a,b],[d,e]]
    t = np.stack([theta[:, 2], theta[:, 5]], axis=1)           # [c,f]

    proj = np.einsum("nk,tjk->tnj", p1.astype(np.float64), M) + t[:, None, :]
    err = np.linalg.norm(proj - p2[None, :, :].astype(np.float64), axis=2)
    counts = (err < thresh).sum(axis=1)

    best = int(np.argmax(counts))
    mask = err[best] < thresh
    inliers = int(mask.sum())
    if inliers < 3:
        return 0, _IDENTITY.copy(), np.zeros(n, bool)

    H = _fit_affine(p1[mask], p2[mask])
    if H is None:
        return 0, _IDENTITY.copy(), np.zeros(n, bool)

    proj2 = p1 @ H[:, :2].T + H[:, 2]
    mask = np.linalg.norm(proj2 - p2, axis=1) < thresh
    inliers = int(mask.sum())
    return inliers, H.astype(np.float32), mask


def _fit_affine(p1: np.ndarray, p2: np.ndarray) -> np.ndarray | None:
    """最小二乘拟合 2×3 仿射矩阵。"""
    if len(p1) < 3:
        return None
    X = np.column_stack([p1[:, 0], p1[:, 1], np.ones(len(p1))]).astype(np.float64)
    sol, _, rank, _ = np.linalg.lstsq(X, p2.astype(np.float64), rcond=None)
    if rank < 3 or not np.all(np.isfinite(sol)):
        return None
    return sol.T.astype(np.float32)      # [2,3]


# ================================================================ 对外入口
def verify_pair(q_kp, q_desc, q_ids, d_kp, d_desc, d_ids, cfg=CFG,
                db_long_side: float = 720.0) -> VerifyResult:
    """单对（查询图, 库图）的几何验证。

    db_long_side 用于把内点阈值换算到库图分辨率，避免大小图混用时阈值失真。
    """
    q_kp = np.asarray(q_kp, dtype=np.float32)
    d_kp = np.asarray(d_kp, dtype=np.float32)
    matches, dists = match_descriptors(q_desc, d_desc, q_ids, d_ids,
                                       ratio=cfg.ratio, mutual=True)
    res = VerifyResult(n_matches=len(matches))
    if len(matches) < 3:
        return res

    if cfg.wgc_enabled:
        matches, support = wgc_filter(q_kp, d_kp, matches,
                                      cfg.wgc_scale_bins, cfg.wgc_angle_bins,
                                      cfg.wgc_min_support)
        res.wgc_support = support
        if len(matches) < 3:
            res.n_matches = len(matches)
            return res

    scale = max(float(db_long_side), 1.0) / 720.0
    thresh = float(cfg.ransac_thresh) * scale
    inliers, H, _ = estimate_affine(q_kp[matches[:, 0], :2], d_kp[matches[:, 1], :2],
                                    thresh=thresh, iters=cfg.ransac_iters,
                                    seed=cfg.seed)
    res.inliers = inliers
    res.H = H
    res.ok = inliers >= cfg.min_inliers
    return res


def fusion_score(bow: float, inliers: int, max_bow: float, max_inliers: int,
                 cfg=CFG) -> float:
    """融合分：词袋分与内点数各自相对归一化后加权。"""
    b = bow / max_bow if max_bow > 0 else 0.0
    i = inliers / max_inliers if max_inliers > 0 else 0.0
    w = cfg.score_bow_weight
    return float(w * b + (1.0 - w) * i)


# ================================================================ 自检
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 600, (120, 2)).astype(np.float32)
    truth = np.array([[0.98, -0.17, 40.0], [0.17, 0.98, -25.0]], np.float32)
    q = p @ truth[:, :2].T + truth[:, 2] + rng.normal(0, 1.5, (120, 2))
    q[90:] = rng.uniform(0, 600, (30, 2))          # 30 个外点

    inliers, H, mask = estimate_affine(p, q, thresh=6.0)
    print("inliers:", inliers, "(期望约 90)")
    print("H 误差:", float(np.abs(H - truth).max()), "(期望 < 0.05)")

    empty = verify_pair(np.zeros((0, 4)), np.zeros((0, 128)), None,
                        np.zeros((0, 4)), np.zeros((0, 128)), None)
    print("空输入:", empty.inliers, empty.ok, "(期望 0 False)")
