"""Semantic Router classifier using embeddings."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, SENTENCE_TRANSFORMER_MODEL


class SemanticRouterClassifier(BaseClassifier):
    name = "semantic_router"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.encoder: SentenceTransformer | None = None
        self.route_embeddings: dict[str, np.ndarray] = {}
        self.labels = INTENTS

    def _build_routes(self, texts: list[str], labels: list[str]) -> dict[str, list[str]]:
        routes: dict[str, list[str]] = defaultdict(list)
        for text, label in zip(texts, labels):
            routes[label].append(text)
        return routes

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        routes = self._build_routes(texts, labels)
        self.route_embeddings = {}
        for intent, examples in routes.items():
            embeddings = self.encoder.encode(examples, convert_to_numpy=True)
            self.route_embeddings[intent] = embeddings.mean(axis=0)
        self._is_loaded = True
        self._save(routes)

    def _save(self, routes: dict[str, list[str]]) -> None:
        np.savez(
            self.model_dir / "routes.npz",
            **{intent: emb for intent, emb in self.route_embeddings.items()},
        )
        (self.model_dir / "routes.json").write_text(json.dumps(routes, indent=2))
        self.save_metadata(
            {
                "type": "semantic_router",
                "labels": self.labels,
                "model": SENTENCE_TRANSFORMER_MODEL,
            }
        )

    def load(self) -> None:
        routes_path = self.model_dir / "routes.npz"
        if not routes_path.exists():
            raise FileNotFoundError(f"Routes not found: {routes_path}")
        self.encoder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        data = np.load(routes_path)
        self.route_embeddings = {key: data[key] for key in data.files}
        metadata = self.load_metadata()
        self.labels = metadata.get("labels", INTENTS)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.encoder is None:
            self.load()
        assert self.encoder is not None
        query_emb = self.encoder.encode([text], convert_to_numpy=True)[0]
        scores: dict[str, float] = {}
        for intent, route_emb in self.route_embeddings.items():
            denom = np.linalg.norm(query_emb) * np.linalg.norm(route_emb)
            if denom == 0:
                scores[intent] = 0.0
            else:
                scores[intent] = float(np.dot(query_emb, route_emb) / denom)
        best_intent = max(scores, key=scores.get)
        raw = scores[best_intent]
        confidence = max(0.0, min(1.0, (raw + 1) / 2))
        return best_intent, confidence

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.encoder is None:
            self.load()
        assert self.encoder is not None
        query_embs = self.encoder.encode(texts, convert_to_numpy=True)
        results = []
        for query_emb in query_embs:
            scores: dict[str, float] = {}
            for intent, route_emb in self.route_embeddings.items():
                denom = np.linalg.norm(query_emb) * np.linalg.norm(route_emb)
                scores[intent] = float(np.dot(query_emb, route_emb) / denom) if denom else 0.0
            best_intent = max(scores, key=scores.get)
            raw = scores[best_intent]
            confidence = max(0.0, min(1.0, (raw + 1) / 2))
            results.append((best_intent, confidence))
        return results
