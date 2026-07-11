"""SetFit few-shot classifier."""

from __future__ import annotations

from pathlib import Path

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, SETFIT_EPOCHS, SETFIT_MODEL


class SetFitClassifier(BaseClassifier):
    name = "setfit"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.model = None
        self.labels = INTENTS

    def train(self, texts: list[str], labels: list[str]) -> None:
        from setfit import SetFitModel

        self.model = SetFitModel.from_pretrained(SETFIT_MODEL, labels=self.labels)
        self.model.train(
            texts,
            labels,
            num_epochs=SETFIT_EPOCHS,
            batch_size=16,
        )
        self.model.save_pretrained(str(self.model_dir))
        self._is_loaded = True
        self.save_metadata({"type": "setfit", "labels": self.labels, "model": SETFIT_MODEL})

    def load(self) -> None:
        from setfit import SetFitModel

        self.model = SetFitModel.from_pretrained(str(self.model_dir))
        metadata = self.load_metadata()
        self.labels = metadata.get("labels", INTENTS)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.model is None:
            self.load()
        assert self.model is not None
        proba = self.model.predict_proba([text])[0]
        idx = int(proba.argmax())
        label = self.model.labels[idx]
        return label, float(proba[idx])

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.model is None:
            self.load()
        assert self.model is not None
        probas = self.model.predict_proba(texts)
        results = []
        for row in probas:
            idx = int(row.argmax())
            label = self.model.labels[idx]
            results.append((label, float(row[idx])))
        return results
