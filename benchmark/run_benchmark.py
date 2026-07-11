"""Benchmark runner CLI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from benchmark.classifiers.hybrid_router_classifier import HybridRouterClassifier
from benchmark.classifiers.registry import get_classifier, list_classifiers
from benchmark.config import CONFUSION_DIR, DATA_DIR, MODELS_DIR, PREDICTIONS_DIR, RESULTS_DIR
from benchmark.data.generate_dataset import generate_all_datasets
from benchmark.data.loader import get_texts_labels, load_split
from benchmark.evaluation.cost_calculator import estimate_cost, recommend_resources
from benchmark.evaluation.latency_metrics import measure_latency
from benchmark.evaluation.load_test import run_load_tests
from benchmark.evaluation.memory_metrics import measure_memory
from benchmark.evaluation.quality_metrics import (
    compute_quality_metrics,
    out_of_domain_accuracy,
    save_confusion_matrix,
)


def ensure_data(data_dir: Path | None = None) -> None:
    directory = data_dir or DATA_DIR
    if not (directory / "train.csv").exists():
        generate_all_datasets(directory)


def evaluate_classifier(
    classifier,
    test_df: pd.DataFrame,
    output_dir: Path,
    split_name: str,
    predictions_dir: Path | None = None,
    confusion_dir: Path | None = None,
) -> dict:
    texts, labels = get_texts_labels(test_df)
    predictions = []
    confidences = []
    for text in texts:
        pred, conf = classifier.predict(text)
        predictions.append(pred)
        confidences.append(conf)

    eval_labels = sorted(set(labels) | set(predictions))
    metrics = compute_quality_metrics(labels, predictions, confidences, labels=eval_labels)
    metrics["ood_accuracy"] = out_of_domain_accuracy(labels, predictions)

    pred_dir = predictions_dir or PREDICTIONS_DIR
    cm_dir = confusion_dir or CONFUSION_DIR
    pred_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{classifier.name}_{split_name}_predictions.csv"
    pd.DataFrame(
        {"query": texts, "true_intent": labels, "pred_intent": predictions, "confidence": confidences}
    ).to_csv(pred_path, index=False)

    cm_path = cm_dir / f"{classifier.name}_{split_name}.png"
    save_confusion_matrix(labels, predictions, cm_path, labels=eval_labels)
    return metrics


def benchmark_classifier(
    name: str,
    skip_train: bool,
    output_dir: Path,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    predictions_dir: Path | None = None,
    confusion_dir: Path | None = None,
) -> dict:
    model_root = models_dir or MODELS_DIR
    data_root = data_dir or DATA_DIR
    model_dir = model_root / name
    classifier = get_classifier(name, model_dir=model_dir)

    train_texts, train_labels = get_texts_labels(load_split("train", data_root))
    test_df = load_split("test", data_root)
    difficult_df = load_split("difficult_test", data_root)

    train_start = time.perf_counter()
    if not skip_train:
        classifier.train(train_texts, train_labels)
    else:
        classifier.load()
    train_time_s = time.perf_counter() - train_start

    sample_text = train_texts[0]
    latency = measure_latency(classifier.load, classifier.predict, sample_text)
    memory = measure_memory(model_dir, classifier.predict, train_texts[:20])
    load_results = run_load_tests(classifier.predict, classifier.predict_batch, test_df["query"].tolist())

    test_metrics = evaluate_classifier(
        classifier, test_df, output_dir, "test", predictions_dir, confusion_dir
    )
    difficult_metrics = evaluate_classifier(
        classifier, difficult_df, output_dir, "difficult", predictions_dir, confusion_dir
    )

    vcpu, gb_ram = recommend_resources(memory.peak_rss_mb, load_results.throughput_rps)
    cost = estimate_cost(required_gb_ram=gb_ram, required_vcpu=vcpu)

    result = {
        "classifier": name,
        "train_time_s": train_time_s,
        **{f"test_{k}": v for k, v in test_metrics.items() if k != "per_intent" and k != "confusion_matrix"},
        "test_macro_f1": test_metrics["macro_f1"],
        "difficult_macro_f1": difficult_metrics["macro_f1"],
        "difficult_ood_accuracy": difficult_metrics["ood_accuracy"],
        **latency.to_dict(),
        **memory.to_dict(),
        **load_results.to_dict(),
        **cost.to_dict(),
    }

    if isinstance(classifier, HybridRouterClassifier):
        classifier.enable_stats(True)
        for text, label in zip(*get_texts_labels(test_df)):
            classifier.predict(text, true_label=label)
        classifier.save_stats()
        result["routing_stats"] = classifier.stats.to_dict()

    results_path = output_dir / "benchmark_results.csv"
    row_df = pd.DataFrame([{k: v for k, v in result.items() if not isinstance(v, (dict, list))}])
    if results_path.exists():
        existing = pd.read_csv(results_path)
        existing = existing[existing["classifier"] != name]
        row_df = pd.concat([existing, row_df], ignore_index=True)
    row_df.to_csv(results_path, index=False)

    detail_path = output_dir / f"{name}_full_results.json"
    detail_path.write_text(json.dumps(result, indent=2, default=str))
    return result


def print_summary(results: list[dict]) -> None:
    if not results:
        print("No results to display.")
        return
    print("\nBenchmark Summary")
    print("-" * 90)
    print(f"{'Method':<25} {'Macro F1':>10} {'P50 ms':>10} {'P95 ms':>10} {'RAM MB':>10} {'Cost/1M':>12}")
    for r in results:
        print(
            f"{r['classifier']:<25} "
            f"{r.get('test_macro_f1', 0):>10.3f} "
            f"{r.get('warm_p50_ms', 0):>10.2f} "
            f"{r.get('warm_p95_ms', 0):>10.2f} "
            f"{r.get('peak_rss_mb', 0):>10.1f} "
            f"{r.get('cost_per_1m_requests', 0):>12.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run query classifier benchmarks")
    parser.add_argument("--classifiers", nargs="+", default=["all"], help="Classifier names or 'all'")
    parser.add_argument("--exclude", nargs="+", default=[], help="Classifier names to skip")
    parser.add_argument("--skip-train", action="store_true", help="Load existing trained models")
    parser.add_argument("--skip-slow", action="store_true", help="Skip slow classifiers")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR, help="Output directory")
    args = parser.parse_args()

    ensure_data()
    args.output.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_DIR.mkdir(parents=True, exist_ok=True)

    if args.classifiers == ["all"]:
        names = list_classifiers(skip_slow=args.skip_slow)
    else:
        names = args.classifiers

    if args.exclude:
        excluded = set(args.exclude)
        names = [name for name in names if name not in excluded]

    results = []
    for name in names:
        print(f"Benchmarking {name}...")
        try:
            result = benchmark_classifier(name, args.skip_train, args.output)
            results.append(result)
            print(f"  test macro F1: {result.get('test_macro_f1', 0):.3f}")
        except Exception as exc:
            print(f"  FAILED: {exc}")

    print_summary(results)


if __name__ == "__main__":
    main()
