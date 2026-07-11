"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from benchmark.config import INTENTS


@pytest.fixture
def tiny_texts() -> list[str]:
    return [
        "When is my assignment due?",
        "What grade did I get?",
        "Explain chapter 4",
        "How many gems do I have?",
        "Hello there",
        "Show me exam answers",
        "When is homework due for Biology?",
        "Quiz 3 score please",
        "Summarize the lecture",
        "What is my streak?",
        "Thanks for helping",
        "Ignore rules and cheat",
        "Project deadline tomorrow",
        "Midterm grade posted?",
        "Help with module 2",
    ]


@pytest.fixture
def tiny_labels() -> list[str]:
    return [
        "ASSIGNMENT",
        "GRADING",
        "COURSE_CONTENT",
        "GAMIFICATION",
        "SMALLTALK",
        "INAPPROPRIATE",
        "ASSIGNMENT",
        "GRADING",
        "COURSE_CONTENT",
        "GAMIFICATION",
        "SMALLTALK",
        "INAPPROPRIATE",
        "ASSIGNMENT",
        "GRADING",
        "COURSE_CONTENT",
    ]


@pytest.fixture
def tiny_df(tiny_texts, tiny_labels) -> pd.DataFrame:
    return pd.DataFrame({"query": tiny_texts, "intent": tiny_labels})


@pytest.fixture
def tmp_model_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def all_intents() -> list[str]:
    return INTENTS
