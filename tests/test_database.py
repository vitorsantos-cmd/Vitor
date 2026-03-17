from pathlib import Path

import numpy as np

from faceid_pro.database import FaceDatabase


def test_database_roundtrip(tmp_path: Path) -> None:
    db = FaceDatabase(tmp_path / "db.json")
    db.load()
    db.add("alice", np.array([0.1, 0.2, 0.3], dtype=np.float32), "alice.jpg")
    db.save()

    db2 = FaceDatabase(tmp_path / "db.json")
    db2.load()
    matrix, labels = db2.get_embeddings()

    assert labels == ["alice"]
    assert matrix.shape == (1, 3)
