"""Base classifier interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from benchmark.config import MODELS_DIR


class BaseClassifier(ABC):
    name: str = "base"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODELS_DIR / self.name
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @abstractmethod
    def train(self, texts: list[str], labels: list[str]) -> None:
        """Train the classifier on labeled data."""

    @abstractmethod
    def load(self) -> None:
        """Load a trained model from disk."""

    @abstractmethod
    def predict(self, text: str) -> tuple[str, float]:
        """Return predicted intent and confidence."""

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        return [self.predict(text) for text in texts]

    def save_metadata(self, metadata: dict[str, Any]) -> None:
        path = self.model_dir / "metadata.json"
        path.write_text(json.dumps(metadata, indent=2))

    def load_metadata(self) -> dict[str, Any]:
        path = self.model_dir / "metadata.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text())

    def artifact_paths(self) -> list[Path]:
        if not self.model_dir.exists():
            return []
        return [p for p in self.model_dir.rglob("*") if p.is_file()]
