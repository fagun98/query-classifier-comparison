"""Sentence Transformer with logistic regression classification head."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, SENTENCE_TRANSFORMER_MODEL


class SentenceTransformerHeadClassifier(BaseClassifier):
    name = "sentence_transformer_head"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.encoder: SentenceTransformer | None = None
        self.classifier: LogisticRegression | None = None
        self.labels = INTENTS

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        embeddings = self.encoder.encode(texts, convert_to_numpy=True)
        self.classifier = LogisticRegression(max_iter=1000, random_state=42)
        self.classifier.fit(embeddings, labels)
        self._is_loaded = True
        joblib.dump(self.classifier, self.model_dir / "head.joblib")
        self.save_metadata({"type": "sentence_transformer_head", "labels": self.labels})

    def load(self) -> None:
        head_path = self.model_dir / "head.joblib"
        if not head_path.exists():
            raise FileNotFoundError(f"Head model not found: {head_path}")
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        self.classifier = joblib.load(head_path)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.encoder is None or self.classifier is None:
            self.load()
        assert self.encoder is not None and self.classifier is not None
        emb = self.encoder.encode([text], convert_to_numpy=True)
        proba = self.classifier.predict_proba(emb)[0]
        idx = int(proba.argmax())
        classes = list(self.classifier.classes_)
        return classes[idx], float(proba[idx])

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.encoder is None or self.classifier is None:
            self.load()
        assert self.encoder is not None and self.classifier is not None
        embs = self.encoder.encode(texts, convert_to_numpy=True)
        probas = self.classifier.predict_proba(embs)
        classes = list(self.classifier.classes_)
        return [(classes[row.argmax()], float(row[row.argmax()])) for row in probas]
