"""Dataset generation and splitting."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from benchmark.config import (
    DATA_DIR,
    EXAMPLES_PER_INTENT,
    INTENTS,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from benchmark.data.templates import (
    COURSE_NAMES,
    DATES,
    DIFFICULT_TEST_QUERIES,
    INTENT_TEMPLATES,
    TOPICS,
)


def _fill_template(template: str, index: int) -> str:
    course = COURSE_NAMES[index % len(COURSE_NAMES)]
    topic = TOPICS[index % len(TOPICS)]
    date = DATES[index % len(DATES)]
    num = (index % 9) + 1
    return template.format(course=course, topic=topic, date=date, num=num)


def generate_intent_examples(intent: str, count: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    templates = INTENT_TEMPLATES[intent]
    examples: list[tuple[str, str]] = []
    seen: set[str] = set()

    idx = 0
    while len(examples) < count:
        template = templates[idx % len(templates)]
        query = _fill_template(template, idx)
        variant = f"{query} (ref {idx})" if query in seen else query
        if variant not in seen:
            seen.add(variant)
            examples.append((variant, intent))
        idx += 1
        if idx > count * 30:
            suffix = f" #{len(examples)}"
            extra = _fill_template(templates[rng.randint(0, len(templates) - 1)], idx) + suffix
            if extra not in seen:
                seen.add(extra)
                examples.append((extra, intent))

    rng.shuffle(examples)
    return examples[:count]


def build_main_dataset() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for intent in INTENTS:
        for query, label in generate_intent_examples(intent, EXAMPLES_PER_INTENT, RANDOM_SEED + hash(intent)):
            rows.append({"query": query, "intent": label})
    return pd.DataFrame(rows)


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


def build_difficult_dataset() -> pd.DataFrame:
    rows = [
        {"query": query, "intent": intent, "category": category}
        for query, intent, category in DIFFICULT_TEST_QUERIES
    ]
    return pd.DataFrame(rows)


def generate_all_datasets(output_dir: Path | None = None) -> dict[str, Path]:
    output = output_dir or DATA_DIR
    output.mkdir(parents=True, exist_ok=True)

    main_df = build_main_dataset()
    train_df, val_df, test_df = split_dataset(main_df)
    difficult_df = build_difficult_dataset()

    paths = {
        "train": output / "train.csv",
        "validation": output / "validation.csv",
        "test": output / "test.csv",
        "difficult_test": output / "difficult_test.csv",
    }

    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["validation"], index=False)
    test_df.to_csv(paths["test"], index=False)
    difficult_df.to_csv(paths["difficult_test"], index=False)

    return paths


def main() -> None:
    paths = generate_all_datasets()
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
