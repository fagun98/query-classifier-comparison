"""TF-IDF + Logistic Regression classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, TFIDF_MAX_FEATURES


class LogisticRegressionClassifier(BaseClassifier):
    name = "logistic_regression"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.pipeline: Pipeline | None = None
        self.labels = INTENTS

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(texts, labels)
        self._is_loaded = True
        self._save()

    def _save(self) -> None:
        if self.pipeline is None:
            return
        joblib.dump(self.pipeline, self.model_dir / "model.joblib")
        self.save_metadata({"type": "logistic_regression", "labels": self.labels})

    def load(self) -> None:
        model_path = self.model_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.pipeline = joblib.load(model_path)
        metadata = self.load_metadata()
        self.labels = metadata.get("labels", INTENTS)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        proba = self.pipeline.predict_proba([text])[0]
        idx = proba.argmax()
        classes = list(self.pipeline.classes_)
        return classes[idx], float(proba[idx])

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        probas = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.classes_)
        return [(classes[row.argmax()], float(row[row.argmax()])) for row in probas]
