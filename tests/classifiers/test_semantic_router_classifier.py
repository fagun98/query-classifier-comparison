"""Tests for semantic router classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.semantic_router_classifier import SemanticRouterClassifier


@pytest.mark.slow
def test_semantic_router_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SemanticRouterClassifier(tmp_model_dir / "sr")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("Explain chapter 4")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
