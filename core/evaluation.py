"""检索评估指标。"""

from collections.abc import Iterable, Set


def average_precision(
    ranked: Iterable[str], relevant: Set[str], mode: str = "standard"
) -> float:
    """计算标准 AP、历史 hits 口径或 Oxford 梯形积分 AP。"""
    if not relevant:
        return 0.0

    total = 0.0
    hits = 0
    previous_precision = 1.0
    for rank, image_id in enumerate(ranked, start=1):
        matched = image_id in relevant
        if matched:
            hits += 1
        precision = hits / rank
        if matched:
            total += (previous_precision + precision) / 2 if mode == "oxford" else precision
        previous_precision = precision
    denominator = hits if mode == "hits" else len(relevant)
    return total / denominator if denominator else 0.0
