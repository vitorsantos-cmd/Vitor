from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import EngineConfig
from .database import FaceDatabase
from .models import ModelManager


@dataclass(slots=True)
class MatchResult:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


class FaceEngine:
    """Pipeline principal: detecção YuNet + embeddings SFace + matching por cosseno."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.model_manager = ModelManager(self.config)
        detector_path, recognizer_path = self.model_manager.ensure_models()
        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            self.config.input_size,
            self.config.score_threshold,
            self.config.nms_threshold,
            self.config.top_k,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.db = FaceDatabase(self.config.database_path)
        self.db.load()

    def _set_input_size(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))

    def detect(self, image: np.ndarray) -> np.ndarray:
        self._set_input_size(image)
        _, faces = self.detector.detect(image)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(image, face)
        feat = self.recognizer.feature(aligned)
        norm = np.linalg.norm(feat)
        if norm == 0:
            return feat.astype(np.float32)
        return (feat / norm).astype(np.float32)

    def enroll_from_frame(self, person_id: str, frame: np.ndarray, source: str = "memory") -> int:
        faces = self.detect(frame)
        if len(faces) == 0:
            raise ValueError("Nenhum rosto detectado.")

        for face in faces:
            embedding = self.embed(frame, face)
            self.db.add(person_id=person_id, embedding=embedding.ravel(), source=source)

        self.db.save()
        return len(faces)

    def enroll_from_image(self, person_id: str, image_path: Path) -> int:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Não foi possível abrir imagem: {image_path}")
        return self.enroll_from_frame(person_id=person_id, frame=image, source=str(image_path))

    def identify(self, image: np.ndarray) -> list[MatchResult]:
        faces = self.detect(image)
        embeddings, labels = self.db.get_embeddings()
        results: list[MatchResult] = []

        for face in faces:
            x, y, w, h = map(int, face[:4])
            if len(labels) == 0:
                results.append(MatchResult("unknown", 0.0, (x, y, w, h)))
                continue

            query = self.embed(image, face).ravel()
            sims = embeddings @ query
            idx = int(np.argmax(sims))
            score = float(sims[idx])
            label = labels[idx] if score >= self.config.recognition_threshold else "unknown"
            results.append(MatchResult(label, score, (x, y, w, h)))

        return results

    def annotate_frame(self, frame: np.ndarray, matches: list[MatchResult]) -> np.ndarray:
        for match in matches:
            x, y, w, h = match.box
            color = (0, 180, 0) if match.label != "unknown" else (0, 0, 220)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{match.label} ({match.confidence:.2f})"
            cv2.putText(frame, text, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
