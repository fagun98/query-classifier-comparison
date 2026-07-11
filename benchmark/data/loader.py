"""Dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from benchmark.config import DATA_DIR, INTENTS, OOD_LABEL


def load_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"query", "intent"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def load_split(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    directory = data_dir or DATA_DIR
    return load_csv(directory / f"{name}.csv")


def get_texts_labels(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    return df["query"].astype(str).tolist(), df["intent"].astype(str).tolist()


def encode_labels(labels: list[str], intents: list[str] | None = None) -> tuple[list[int], dict[str, int]]:
    label_set = intents or INTENTS
    mapping = {label: idx for idx, label in enumerate(label_set)}
    encoded = [mapping[label] for label in labels if label in mapping]
    return encoded, mapping


def is_out_of_domain(label: str) -> bool:
    return label == OOD_LABEL
