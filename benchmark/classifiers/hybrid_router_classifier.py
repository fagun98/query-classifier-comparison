"""Hybrid confidence-based routing classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from benchmark.classifiers.base import BaseClassifier
from benchmark.classifiers.distilbert_classifier import DistilBERTClassifier
from benchmark.classifiers.llm_classifier import LLMClassifier
from benchmark.classifiers.regex_classifier import RegexClassifier
from benchmark.classifiers.svm_classifier import SVMClassifier
from benchmark.config import (
    FAST_CONFIDENCE_THRESHOLD,
    MODELS_DIR,
    OOD_LABEL,
    REGEX_CONFIDENCE_THRESHOLD,
    STRONG_CONFIDENCE_THRESHOLD,
)


@dataclass
class RoutingStats:
    total_queries: int = 0
    stage_counts: dict[str, int] = field(default_factory=dict)
    stage_latencies_ms: dict[str, list[float]] = field(default_factory=dict)
    high_confidence_errors: int = 0

    def record(self, stage: str, latency_ms: float) -> None:
        self.total_queries += 1
        self.stage_counts[stage] = self.stage_counts.get(stage, 0) + 1
        self.stage_latencies_ms.setdefault(stage, []).append(latency_ms)

    def record_error(self) -> None:
        self.high_confidence_errors += 1

    def to_dict(self) -> dict:
        avg_latency = {
            stage: (sum(values) / len(values) if values else 0.0)
            for stage, values in self.stage_latencies_ms.items()
        }
        pct_handled = {
            stage: (count / self.total_queries * 100 if self.total_queries else 0.0)
            for stage, count in self.stage_counts.items()
        }
        return {
            "total_queries": self.total_queries,
            "stage_counts": self.stage_counts,
            "stage_percentages": pct_handled,
            "avg_stage_latency_ms": avg_latency,
            "high_confidence_errors": self.high_confidence_errors,
        }


class HybridRouterClassifier(BaseClassifier):
    name = "hybrid"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        base = model_dir or MODELS_DIR
        self.regex = RegexClassifier(base / "regex")
        self.fast = SVMClassifier(base / "svm")
        self.strong = DistilBERTClassifier(base / "distilbert")
        self.fallback = LLMClassifier(base / "llm")
        self.stats = RoutingStats()
        self._track_stats = False

    def enable_stats(self, enabled: bool = True) -> None:
        self._track_stats = enabled

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.regex.train(texts, labels)
        self.fast.train(texts, labels)
        self.strong.train(texts, labels)
        self.fallback.train(texts, labels)
        self._is_loaded = True
        self.save_metadata({"type": "hybrid"})

    def load(self) -> None:
        self.regex.load()
        self.fast.load()
        self.strong.load()
        self.fallback.load()
        self._is_loaded = True

    def predict(self, text: str, true_label: str | None = None) -> tuple[str, float]:
        import time

        if not self._is_loaded:
            self.load()

        start = time.perf_counter()
        regex_pred, regex_conf = self.regex.predict(text)
        if regex_conf >= REGEX_CONFIDENCE_THRESHOLD:
            latency = (time.perf_counter() - start) * 1000
            if self._track_stats:
                self.stats.record("regex", latency)
                if true_label and regex_pred != true_label and regex_conf >= REGEX_CONFIDENCE_THRESHOLD:
                    self.stats.record_error()
            return regex_pred, regex_conf

        start = time.perf_counter()
        fast_pred, fast_conf = self.fast.predict(text)
        if fast_conf >= FAST_CONFIDENCE_THRESHOLD:
            latency = (time.perf_counter() - start) * 1000
            if self._track_stats:
                self.stats.record("fast", latency)
                if true_label and fast_pred != true_label and fast_conf >= FAST_CONFIDENCE_THRESHOLD:
                    self.stats.record_error()
            return fast_pred, fast_conf

        start = time.perf_counter()
        strong_pred, strong_conf = self.strong.predict(text)
        if strong_conf >= STRONG_CONFIDENCE_THRESHOLD:
            latency = (time.perf_counter() - start) * 1000
            if self._track_stats:
                self.stats.record("strong", latency)
                if true_label and strong_pred != true_label and strong_conf >= STRONG_CONFIDENCE_THRESHOLD:
                    self.stats.record_error()
            return strong_pred, strong_conf

        start = time.perf_counter()
        fallback_pred, fallback_conf = self.fallback.predict(text)
        latency = (time.perf_counter() - start) * 1000
        if self._track_stats:
            self.stats.record("fallback", latency)
            if true_label and fallback_pred != true_label and fallback_conf >= 0.5:
                self.stats.record_error()
        if fallback_conf == 0.0:
            return OOD_LABEL, 0.0
        return fallback_pred, fallback_conf

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        return [self.predict(text) for text in texts]

    def save_stats(self) -> None:
        (self.model_dir / "routing_stats.json").write_text(json.dumps(self.stats.to_dict(), indent=2))

    def reset_stats(self) -> None:
        self.stats = RoutingStats()
