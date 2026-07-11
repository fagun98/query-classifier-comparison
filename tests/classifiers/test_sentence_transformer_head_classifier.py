"""Tests for sentence transformer head classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.sentence_transformer_head_classifier import SentenceTransformerHeadClassifier


@pytest.mark.slow
def test_st_head_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SentenceTransformerHeadClassifier(tmp_model_dir / "st_head")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("What grade did I get?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
