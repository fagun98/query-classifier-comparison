"""Regex and keyword classifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, REGEX_KEYWORDS, REGEX_PATTERNS


class RegexClassifier(BaseClassifier):
    name = "regex"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.patterns = {intent: [re.compile(p, re.I) for p in pats] for intent, pats in REGEX_PATTERNS.items()}
        self.keywords = REGEX_KEYWORDS

    def train(self, texts: list[str], labels: list[str]) -> None:
        self._is_loaded = True
        self.save_metadata({"type": "regex", "intents": INTENTS})

    def load(self) -> None:
        metadata_path = self.model_dir / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            self.keywords = metadata.get("keywords", REGEX_KEYWORDS)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded:
            self.load()

        scores: dict[str, float] = {intent: 0.0 for intent in INTENTS}
        lower = text.lower()

        for intent, patterns in self.patterns.items():
            for pattern in patterns:
                if pattern.search(lower):
                    scores[intent] += 1.0

        for intent, words in self.keywords.items():
            for word in words:
                if word.lower() in lower:
                    scores[intent] += 0.5

        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        total = sum(scores.values())

        if total == 0:
            return best_intent, 0.1

        confidence = min(0.99, 0.5 + (best_score / max(total, 1)) * 0.49)
        return best_intent, confidence
