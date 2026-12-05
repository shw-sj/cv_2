"""将官方查询接到检索器和评估指标。"""

from functools import cached_property
from pathlib import Path

from core.evaluation import average_precision
from core.oxford import OxfordQuery
from core.pipeline import Retriever


class RetrievalSession:
    def __init__(self, image_dir: Path):
        self.image_dir = image_dir

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever.from_dir(auto_mock=False)

    def image_path(self, query: OxfordQuery) -> Path:
        return self.result_path(query.image_id)

    def result_path(self, image_id: str) -> Path:
        return self.image_dir / f"{image_id}.jpg"

    def search(self, query: OxfordQuery) -> dict:
        retriever = self.retriever
        result = retriever.retrieve(
            self.image_path(query), topk=retriever.info()["images"], roi=query.roi
        )
        result["results"] = [
            entry for entry in result["results"]
            if entry["img_id"] != query.image_id and entry["img_id"] not in query.junk
        ]
        result["ap"] = (
            average_precision(
                (entry["img_id"] for entry in result["results"]), query.relevant, mode="oxford"
            )
            if result["data_source"] == "real" else None
        )
        return result
