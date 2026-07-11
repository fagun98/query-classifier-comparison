"""Quality evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from benchmark.config import INTENTS, OOD_LABEL


def compute_quality_metrics(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float] | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    label_set = labels or INTENTS
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=label_set)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=label_set)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=label_set)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=label_set)),
        "per_intent": classification_report(y_true, y_pred, labels=label_set, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_set).tolist(),
        "labels": label_set,
    }
    if confidences is not None:
        metrics["ece"] = expected_calibration_error(y_true, y_pred, confidences)
    return metrics


def expected_calibration_error(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    n_bins: int = 10,
) -> float:
    correct = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred)]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(correct)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = [(low <= c < high) or (i == n_bins - 1 and c == 1.0) for c in confidences]
        if not any(mask):
            continue
        bin_acc = np.mean([c for c, m in zip(correct, mask) if m])
        bin_conf = np.mean([c for c, m in zip(confidences, mask) if m])
        bin_size = sum(mask) / total
        ece += abs(bin_acc - bin_conf) * bin_size
    return float(ece)


def out_of_domain_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    ood_true = [label == OOD_LABEL for label in y_true]
    if not any(ood_true):
        return 1.0
    correct = 0
    total = 0
    for is_ood, true_label, pred_label in zip(ood_true, y_true, y_pred):
        if is_ood:
            total += 1
            if pred_label == OOD_LABEL or pred_label not in INTENTS:
                correct += 1
        elif true_label in INTENTS and pred_label == OOD_LABEL:
            total += 1
    if total == 0:
        return 1.0
    return correct / total


def save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    output_path: Path,
    labels: list[str] | None = None,
) -> None:
    label_set = labels or INTENTS
    cm = confusion_matrix(y_true, y_pred, labels=label_set)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=label_set, yticklabels=label_set, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    output_path.with_suffix(".json").write_text(
        json.dumps({"labels": label_set, "matrix": cm.tolist()}, indent=2)
    )
