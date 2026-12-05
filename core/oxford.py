"""Oxford5k 官方查询和相关性标注。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OxfordQuery:
    query_id: str
    image_id: str
    landmark: str
    roi: tuple[float, float, float, float]
    relevant: frozenset[str]
    junk: frozenset[str]


def _image_id(token: str) -> str:
    return Path(token).stem.removeprefix("oxc1_")


def _read_ids(path: Path) -> list[str]:
    return [
        _image_id(line.split()[0])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_queries(gt_dir: Path) -> list[OxfordQuery]:
    files = sorted(gt_dir.glob("*_query.txt"))
    if not files:
        raise FileNotFoundError(f"在 {gt_dir} 下找不到 *_query.txt 官方标注")

    queries = []
    for path in files:
        query_id = path.stem.removesuffix("_query")
        tokens = path.read_text(encoding="utf-8").split()
        try:
            name, x1, y1, x2, y2 = tokens
            roi = (float(x1), float(y1), float(x2), float(y2))
        except ValueError as exc:
            raise ValueError(f"查询标注格式错误：{path}") from exc
        image_id = _image_id(name)
        good = _read_ids(gt_dir / f"{query_id}_good.txt")
        ok = _read_ids(gt_dir / f"{query_id}_ok.txt")
        junk = frozenset(_read_ids(gt_dir / f"{query_id}_junk.txt"))
        queries.append(OxfordQuery(
            query_id=query_id,
            image_id=image_id,
            landmark=query_id.rsplit("_", 1)[0],
            roi=roi,
            relevant=frozenset(good + ok) - junk - {image_id},
            junk=junk,
        ))
    return queries
