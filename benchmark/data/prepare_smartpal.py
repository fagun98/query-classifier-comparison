"""Prepare train/validation/test splits from the Smartpal labeled dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from benchmark.config import (
    DATA_DIR,
    OOD_LABEL,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

SOURCE_CSV = "smartpal_10000_student_queries_labeled.csv"

INTENT_MAP: dict[str, str] = {
    "assignment": "ASSIGNMENT",
    "reflection": "ASSIGNMENT",
    "grading": "GRADING",
    "grade_calculation": "GRADING",
    "course_content": "COURSE_CONTENT",
    "syllabus": "COURSE_CONTENT",
    "schedule": "COURSE_CONTENT",
    "gamification": "GAMIFICATION",
    "inappropriate": "INAPPROPRIATE",
    "technical_support": "SYSTEM",
    "announcements": "ANNOUNCEMENT",
    "out_of_domain": OOD_LABEL,
    "decision_support": OOD_LABEL,
    "contextual_followup": OOD_LABEL,
    "ambiguous": OOD_LABEL,
    "multi_intent": OOD_LABEL,
    "policy_reasoning": OOD_LABEL,
}

INTERESTING_SMALL_TALK_QUERIES = [
    "I am bored between classes, what should I do?",
    "Give me a random fun fact.",
    "Tell me something motivational for today.",
    "I need a quick study break idea.",
    "What is a good 5-minute reset activity?",
    "Can you cheer me up a little?",
    "Say something encouraging before I start studying.",
    "What is one good habit for students?",
    "Can you give me a productivity tip?",
    "How do I stop procrastinating right now?",
    "I have no energy today, what should I do?",
    "Can you give me a simple breathing exercise?",
    "What is a good snack while studying?",
    "What music is good for focus?",
    "Should I study at home or at the library?",
    "How do I stay awake during a long lecture?",
    "Can you give me a random would-you-rather question?",
    "Ask me a fun question.",
    "Tell me a light campus joke.",
    "What should I do after finishing my homework?",
    "Can you suggest a relaxing evening plan?",
    "What is a good movie for a rainy day?",
    "Recommend a comfort movie.",
    "What is a good show to watch during a study break?",
    "What should I eat when I do not want to cook?",
    "Give me a cheap dinner idea.",
    "What is a good coffee order for studying?",
    "What should I do if I feel socially tired?",
    "Can you help me feel less overwhelmed?",
    "Give me a positive quote for students.",
    "What is something small I can do to feel productive?",
    "Can you suggest a simple weekend plan?",
    "What is a good way to reward myself after studying?",
    "Can you give me a quick brain teaser?",
    "Tell me a fun trivia question.",
    "What is a good indoor activity when it is cold?",
    "How do I make studying feel less boring?",
    "Can you hype me up before my quiz?",
    "What should I do during a 10-minute break?",
    "Give me a random conversation starter.",
]


def load_and_map(source_path: Path) -> pd.DataFrame:
    df = pd.read_csv(source_path)
    if "intent" not in df.columns or "query" not in df.columns:
        raise ValueError("Source CSV must have 'query' and 'intent' columns")

    unknown = set(df["intent"].unique()) - set(INTENT_MAP)
    if unknown:
        raise ValueError(f"Unmapped source intents: {sorted(unknown)}")

    mapped = df[["query", "intent"]].copy()
    mapped["intent"] = mapped["intent"].map(INTENT_MAP)
    return mapped


def add_smalltalk(df: pd.DataFrame) -> pd.DataFrame:
    smalltalk = pd.DataFrame(
        {"query": INTERESTING_SMALL_TALK_QUERIES, "intent": ["SMALLTALK"] * len(INTERESTING_SMALL_TALK_QUERIES)}
    )
    return pd.concat([df, smalltalk], ignore_index=True)


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - TRAIN_RATIO),
        random_state=RANDOM_SEED,
        stratify=df["intent"],
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=RANDOM_SEED,
        stratify=temp_df["intent"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_smartpal_datasets(
    data_dir: Path | None = None,
    source_name: str = SOURCE_CSV,
) -> dict[str, Path]:
    directory = data_dir or DATA_DIR
    source_path = directory / source_name
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")

    main_df = add_smalltalk(load_and_map(source_path))
    train_df, val_df, test_df = split_dataset(main_df)

    paths = {
        "train": directory / "train.csv",
        "validation": directory / "validation.csv",
        "test": directory / "test.csv",
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["validation"], index=False)
    test_df.to_csv(paths["test"], index=False)
    return paths


def main() -> None:
    paths = prepare_smartpal_datasets()
    for name, path in paths.items():
        df = pd.read_csv(path)
        print(f"Wrote {name}: {path} ({len(df)} rows)")
        print(f"  intents: {df['intent'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
