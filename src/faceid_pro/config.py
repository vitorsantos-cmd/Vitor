from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class EngineConfig:
    """Configuração central do motor de reconhecimento facial."""

    detector_model_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    )
    recognizer_model_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx"
    )
    model_dir: Path = Path("models")
    database_path: Path = Path("data/face_db.json")
    score_threshold: float = 0.9
    nms_threshold: float = 0.3
    top_k: int = 5000
    recognition_threshold: float = 0.45
    input_size: tuple[int, int] = (320, 320)
    camera_index: int = 0

