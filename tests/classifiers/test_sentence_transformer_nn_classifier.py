"""Tests for sentence transformer NN classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.sentence_transformer_nn_classifier import SentenceTransformerNNClassifier


@pytest.mark.slow
def test_st_nn_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SentenceTransformerNNClassifier(tmp_model_dir / "st_nn")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("How many gems do I have?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
