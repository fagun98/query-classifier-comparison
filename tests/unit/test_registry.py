"""Tests for classifier registry."""

from __future__ import annotations

import pytest

from benchmark.classifiers.registry import CLASSIFIER_REGISTRY, get_classifier, list_classifiers


def test_registry_has_all_classifiers():
    expected = {
        "regex",
        "logistic_regression",
        "svm",
        "fasttext",
        "semantic_router",
        "sentence_transformer_nn",
        "sentence_transformer_head",
        "setfit",
        "distilbert",
        "modernbert",
        "llm",
        "hybrid",
    }
    assert set(CLASSIFIER_REGISTRY.keys()) == expected


def test_get_classifier(tmp_model_dir):
    clf = get_classifier("regex", tmp_model_dir / "regex")
    assert clf.name == "regex"


def test_get_unknown_classifier():
    with pytest.raises(ValueError):
        get_classifier("nonexistent")


def test_list_classifiers_skip_slow():
    fast = list_classifiers(skip_slow=True)
    slow = list_classifiers(skip_slow=False)
    assert len(fast) < len(slow)
    assert "regex" in fast
    assert "distilbert" not in fast
