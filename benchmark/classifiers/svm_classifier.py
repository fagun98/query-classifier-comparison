"""TF-IDF + Linear SVM classifier."""

from __future__ import annotations

import joblib
from collections import Counter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, TFIDF_MAX_FEATURES


class SVMClassifier(BaseClassifier):
    name = "svm"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.pipeline: Pipeline | None = None
        self.labels = INTENTS

    def _build_pipeline(self, labels: list[str]) -> Pipeline:
        min_class_count = min(Counter(labels).values())
        cv = min(3, min_class_count)
        if cv < 2:
            from sklearn.svm import LinearSVC as PlainSVC
            return Pipeline(
                [
                    ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2))),
                    ("clf", PlainSVC(random_state=42, probability=True)),
                ]
            )
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2))),
                ("clf", CalibratedClassifierCV(LinearSVC(random_state=42), cv=cv)),
            ]
        )

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.pipeline = self._build_pipeline(labels)
        self.pipeline.fit(texts, labels)
        self._is_loaded = True
        joblib.dump(self.pipeline, self.model_dir / "model.joblib")
        self.save_metadata({"type": "svm", "labels": self.labels})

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
