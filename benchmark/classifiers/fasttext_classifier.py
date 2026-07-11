"""fastText supervised classifier."""

from __future__ import annotations

import json
from pathlib import Path

import fasttext

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import FASTTEXT_EPOCH, INTENTS


class FastTextClassifier(BaseClassifier):
    name = "fasttext"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.model: fasttext.FastText._FastText | None = None
        self.labels = INTENTS

    def _to_fasttext_lines(self, texts: list[str], labels: list[str]) -> list[str]:
        lines = []
        for text, label in zip(texts, labels):
            clean = text.replace("\n", " ").strip()
            lines.append(f"__label__{label} {clean}")
        return lines

    def train(self, texts: list[str], labels: list[str]) -> None:
        train_path = self.model_dir / "train.txt"
        train_path.write_text("\n".join(self._to_fasttext_lines(texts, labels)))
        self.model = fasttext.train_supervised(
            input=str(train_path),
            epoch=FASTTEXT_EPOCH,
            lr=0.5,
            wordNgrams=2,
            minCount=1,
        )
        model_path = self.model_dir / "model.bin"
        self.model.save_model(str(model_path))
        self._is_loaded = True
        self.save_metadata({"type": "fasttext", "labels": self.labels})

    def load(self) -> None:
        model_path = self.model_dir / "model.bin"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = fasttext.load_model(str(model_path))
        metadata = self.load_metadata()
        self.labels = metadata.get("labels", INTENTS)
        self._is_loaded = True

    def _parse_label(self, label: str) -> str:
        return label.replace("__label__", "")

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.model is None:
            self.load()
        assert self.model is not None
        labels, probs = self.model.predict(text.replace("\n", " "), k=1)
        return self._parse_label(labels[0]), float(probs[0])

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        return [self.predict(text) for text in texts]
