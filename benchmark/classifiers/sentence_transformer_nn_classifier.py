"""Sentence Transformer nearest-neighbor classifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, SENTENCE_TRANSFORMER_MODEL


class SentenceTransformerNNClassifier(BaseClassifier):
    name = "sentence_transformer_nn"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.encoder: SentenceTransformer | None = None
        self.embeddings: np.ndarray | None = None
        self.example_labels: list[str] = []
        self.labels = INTENTS

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        self.embeddings = self.encoder.encode(texts, convert_to_numpy=True)
        self.example_labels = labels
        self._is_loaded = True
        np.save(self.model_dir / "embeddings.npy", self.embeddings)
        (self.model_dir / "labels.json").write_text(json.dumps(self.example_labels))
        self.save_metadata({"type": "sentence_transformer_nn", "labels": self.labels})

    def load(self) -> None:
        emb_path = self.model_dir / "embeddings.npy"
        labels_path = self.model_dir / "labels.json"
        if not emb_path.exists() or not labels_path.exists():
            raise FileNotFoundError("SentenceTransformer NN artifacts not found")
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        self.embeddings = np.load(emb_path)
        self.example_labels = json.loads(labels_path.read_text())
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.encoder is None or self.embeddings is None:
            self.load()
        assert self.encoder is not None and self.embeddings is not None
        query_emb = self.encoder.encode([text], convert_to_numpy=True)[0]
        sims = self._cosine_similarities(query_emb, self.embeddings)
        best_idx = int(np.argmax(sims))
        confidence = max(0.0, min(1.0, (float(sims[best_idx]) + 1) / 2))
        return self.example_labels[best_idx], confidence

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.encoder is None or self.embeddings is None:
            self.load()
        assert self.encoder is not None and self.embeddings is not None
        query_embs = self.encoder.encode(texts, convert_to_numpy=True)
        results = []
        for query_emb in query_embs:
            sims = self._cosine_similarities(query_emb, self.embeddings)
            best_idx = int(np.argmax(sims))
            confidence = max(0.0, min(1.0, (float(sims[best_idx]) + 1) / 2))
            results.append((self.example_labels[best_idx], confidence))
        return results

    @staticmethod
    def _cosine_similarities(query_emb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = np.linalg.norm(query_emb)
        matrix_norms = np.linalg.norm(matrix, axis=1)
        denom = query_norm * matrix_norms
        denom[denom == 0] = 1.0
        return np.dot(matrix, query_emb) / denom
