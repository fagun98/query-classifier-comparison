"""Tests for fastText classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.fasttext_classifier import FastTextClassifier


def test_fasttext_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = FastTextClassifier(tmp_model_dir / "fasttext")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("When is homework due?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0


def test_fasttext_save_load_roundtrip(tmp_model_dir, tiny_texts, tiny_labels):
    clf = FastTextClassifier(tmp_model_dir / "fasttext")
    clf.train(tiny_texts, tiny_labels)
    clf2 = FastTextClassifier(tmp_model_dir / "fasttext")
    clf2.load()
    results = clf2.predict_batch(tiny_texts[:2])
    assert len(results) == 2
