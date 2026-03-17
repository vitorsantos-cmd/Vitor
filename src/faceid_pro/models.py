from __future__ import annotations

import urllib.request
from pathlib import Path

from .config import EngineConfig


class ModelManager:
    """Garante que os modelos estejam disponíveis em disco."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.config.model_dir.mkdir(parents=True, exist_ok=True)

    @property
    def detector_path(self) -> Path:
        return self.config.model_dir / Path(self.config.detector_model_url).name

    @property
    def recognizer_path(self) -> Path:
        return self.config.model_dir / Path(self.config.recognizer_model_url).name

    def ensure_models(self) -> tuple[Path, Path]:
        self._download_if_missing(self.config.detector_model_url, self.detector_path)
        self._download_if_missing(self.config.recognizer_model_url, self.recognizer_path)
        return self.detector_path, self.recognizer_path

    @staticmethod
    def _download_if_missing(url: str, destination: Path) -> None:
        if destination.exists():
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, destination)
