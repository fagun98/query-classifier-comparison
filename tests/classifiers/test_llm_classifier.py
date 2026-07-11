"""Tests for LLM classifier."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from benchmark.classifiers.llm_classifier import LLMClassifier
from benchmark.config import OOD_LABEL


def test_llm_no_api_key_returns_unknown(tmp_model_dir):
    clf = LLMClassifier(tmp_model_dir / "llm")
    clf.train([], [])
    with patch.dict("os.environ", {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
        pred, conf = clf.predict("When is homework due?")
    assert pred == OOD_LABEL
    assert conf == 0.0


def test_llm_parse_response():
    clf = LLMClassifier()
    content = json.dumps({"intent": "ASSIGNMENT", "confidence": 0.92})
    pred, conf = clf._parse_response(content)
    assert pred == "ASSIGNMENT"
    assert conf == 0.92


@patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "LLM_PROVIDER": "openai"})
def test_llm_predict_with_mock_api(tmp_model_dir):
    clf = LLMClassifier(tmp_model_dir / "llm")
    clf.train([], [])
    mock_response = json.dumps({"intent": "GRADING", "confidence": 0.88})

    with patch.object(LLMClassifier, "_call_openai", return_value=mock_response):
        pred, conf = clf.predict("What grade did I get?")
    assert pred == "GRADING"
    assert conf == 0.88
