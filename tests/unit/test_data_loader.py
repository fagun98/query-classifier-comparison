"""Tests for data loader."""

from __future__ import annotations

import pandas as pd
import pytest

from benchmark.data.loader import encode_labels, get_texts_labels, is_out_of_domain, load_csv


def test_get_texts_labels(tiny_df):
    texts, labels = get_texts_labels(tiny_df)
    assert len(texts) == len(labels) == len(tiny_df)
    assert "assignment" in texts[0].lower()


def test_encode_labels(tiny_labels):
    encoded, mapping = encode_labels(tiny_labels[:3], intents=["ASSIGNMENT", "GRADING", "COURSE_CONTENT"])
    assert encoded == [0, 1, 2]
    assert mapping["ASSIGNMENT"] == 0


def test_is_out_of_domain():
    assert is_out_of_domain("UNKNOWN")
    assert not is_out_of_domain("ASSIGNMENT")


def test_load_csv_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("query\nhello\n")
    with pytest.raises(ValueError):
        load_csv(path)
