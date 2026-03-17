from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class FaceRecord:
    person_id: str
    embedding: list[float]
    source: str


class FaceDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[FaceRecord] = []

    def load(self) -> None:
        if not self.path.exists():
            self.records = []
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.records = [FaceRecord(**entry) for entry in data]

    def save(self) -> None:
        payload = [asdict(record) for record in self.records]
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, person_id: str, embedding: np.ndarray, source: str) -> None:
        self.records.append(
            FaceRecord(person_id=person_id, embedding=embedding.astype(float).tolist(), source=source)
        )

    def get_embeddings(self) -> tuple[np.ndarray, list[str]]:
        if not self.records:
            return np.empty((0, 128), dtype=np.float32), []
        matrix = np.array([record.embedding for record in self.records], dtype=np.float32)
        labels = [record.person_id for record in self.records]
        return matrix, labels
