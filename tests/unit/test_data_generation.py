"""Tests for data generation."""

from __future__ import annotations

import pandas as pd

from benchmark.config import INTENTS, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from benchmark.data.generate_dataset import (
    build_difficult_dataset,
    build_main_dataset,
    generate_all_datasets,
    split_dataset,
)
from benchmark.data.templates import DIFFICULT_TEST_QUERIES


def test_build_main_dataset_has_all_intents():
    df = build_main_dataset()
    assert set(df["intent"].unique()) == set(INTENTS)
    assert len(df) == len(INTENTS) * 75


def test_split_ratios(tmp_path):
    df = build_main_dataset()
    train, val, test = split_dataset(df)
    total = len(df)
    assert abs(len(train) / total - TRAIN_RATIO) < 0.02
    assert abs(len(val) / total - VAL_RATIO) < 0.02
    assert abs(len(test) / total - TEST_RATIO) < 0.02


def test_no_leakage_between_splits():
    df = build_main_dataset()
    train, val, test = split_dataset(df)
    train_queries = set(train["query"])
    val_queries = set(val["query"])
    test_queries = set(test["query"])
    assert not train_queries & val_queries
    assert not train_queries & test_queries
    assert not val_queries & test_queries


def test_difficult_dataset_categories():
    df = build_difficult_dataset()
    categories = set(df["category"].unique())
    expected = {"typo", "short", "vague", "multi_intent", "follow_up", "unseen_wording", "out_of_domain", "adversarial"}
    assert expected.issubset(categories)
    assert len(df) == len(DIFFICULT_TEST_QUERIES)


def test_generate_all_datasets_writes_files(tmp_path):
    paths = generate_all_datasets(tmp_path)
    for name in ["train", "validation", "test", "difficult_test"]:
        assert paths[name].exists()
        pd.read_csv(paths[name])
