"""Optional LLM reference classifier."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import INTENTS, OOD_LABEL

load_dotenv()


class LLMClassifier(BaseClassifier):
    name = "llm"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.provider = os.getenv("LLM_PROVIDER", "openai")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.labels = INTENTS + [OOD_LABEL]

    def _has_api_key(self) -> bool:
        if self.provider == "anthropic":
            return bool(os.getenv("ANTHROPIC_API_KEY"))
        return bool(os.getenv("OPENAI_API_KEY"))

    def train(self, texts: list[str], labels: list[str]) -> None:
        self._is_loaded = True
        self.save_metadata(
            {
                "type": "llm",
                "provider": self.provider,
                "model": self.model,
                "labels": self.labels,
            }
        )

    def load(self) -> None:
        metadata = self.load_metadata()
        if metadata:
            self.provider = metadata.get("provider", self.provider)
            self.model = metadata.get("model", self.model)
        self._is_loaded = True

    def _build_prompt(self, text: str) -> str:
        intents = ", ".join(INTENTS)
        return (
            "Classify the user query into exactly one intent label.\n"
            f"Valid intents: {intents}, {OOD_LABEL}\n"
            "Respond with JSON only: {\"intent\": \"LABEL\", \"confidence\": 0.0}\n"
            f"Query: {text}"
        )

    def _parse_response(self, content: str) -> tuple[str, float]:
        try:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                data = json.loads(match.group())
                intent = str(data.get("intent", OOD_LABEL)).upper()
                confidence = float(data.get("confidence", 0.5))
                if intent not in self.labels:
                    return OOD_LABEL, confidence
                return intent, max(0.0, min(1.0, confidence))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        upper = content.upper()
        for label in self.labels:
            if label in upper:
                return label, 0.7
        return OOD_LABEL, 0.3

    def _call_openai(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""

    def _call_anthropic(self, prompt: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=self.model,
            max_tokens=128,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded:
            self.load()
        if not self._has_api_key():
            return OOD_LABEL, 0.0

        prompt = self._build_prompt(text)
        if self.provider == "anthropic":
            content = self._call_anthropic(prompt)
        else:
            content = self._call_openai(prompt)
        return self._parse_response(content)

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        return [self.predict(text) for text in texts]
