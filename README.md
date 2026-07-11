# Query Classifier Benchmarking Framework

A benchmarking framework that compares query intent classifiers under identical conditions for SmartPAL-style chatbot routing.

## Features

- **10 classifier families** plus LLM reference baseline and hybrid confidence router
- **Synthetic dataset** with 6 intents, 70/15/15 train/val/test split, and a difficult test set
- **Quality metrics**: accuracy, macro/weighted F1, per-intent reports, confusion matrices, OOD detection, ECE calibration
- **Latency metrics**: load time, first request, warm P50/P95/P99
- **Load testing**: single-query, concurrent (1/10/50/100), and batch inference
- **Cost estimation**: Fargate monthly cost, cost per 1K/1M requests
- **Comprehensive pytest suite** with fast default runs

## Setup

```bash
chmod +x scripts/setup_venv.sh scripts/generate_data.sh
./scripts/setup_venv.sh
source .venv/bin/activate
cp .env.example .env   # optional, for LLM baseline
```

## Generate Dataset

```bash
./scripts/generate_data.sh
# or
python -m benchmark.data.generate_dataset
```

## Run Benchmarks

Fast classifiers only:

```bash
python -m benchmark.run_benchmark --classifiers regex logistic_regression svm fasttext --skip-slow
```

All classifiers (slow — downloads models, trains transformers):

```bash
python -m benchmark.run_benchmark --classifiers all
```

Skip re-training if artifacts exist:

```bash
python -m benchmark.run_benchmark --classifiers all --skip-train
```

## Run Tests

Fast tests (default):

```bash
pytest
```

Full suite including slow model training:

```bash
pytest -m ""
```

## Classifiers

| Name | Description |
|------|-------------|
| `regex` | Regex + keyword rules |
| `logistic_regression` | TF-IDF + Logistic Regression |
| `svm` | TF-IDF + Linear SVM (calibrated) |
| `fasttext` | fastText supervised |
| `semantic_router` | Embedding centroid routing |
| `sentence_transformer_nn` | ST embeddings + nearest neighbor |
| `sentence_transformer_head` | ST embeddings + logistic head |
| `setfit` | SetFit few-shot classifier |
| `distilbert` | Fine-tuned DistilBERT |
| `modernbert` | Fine-tuned ModernBERT (DeBERTa fallback) |
| `llm` | Optional OpenAI/Anthropic reference |
| `hybrid` | Regex → SVM → DistilBERT → LLM cascade |

## Hybrid Router

The hybrid classifier routes queries by confidence:

1. Regex for obvious matches (≥ 0.95)
2. Fast SVM for normal queries (≥ 0.85)
3. DistilBERT for uncertain queries (≥ 0.75)
4. LLM fallback when all else is uncertain

## Results

Outputs are written to `benchmark/results/`:

- `benchmark_results.csv` — summary comparison table
- `predictions/` — per-classifier prediction CSVs
- `confusion_matrices/` — PNG + JSON confusion matrices
- `{classifier}_full_results.json` — detailed metrics per classifier

## Interpreting Results

The winner is not simply the highest F1 score. Compare the trade-off across:

- **Quality** (especially macro F1 on `difficult_test.csv`)
- **Latency** (warm P50/P95 for chatbot traffic)
- **Cost** (Fargate cost per 1M requests)
- **Maintainability** (ease of adding new intents)
- **Hybrid routing** (% handled at each stage, high-confidence errors)

## Project Structure

```
benchmark/
├── data/           # Dataset generation and loading
├── classifiers/    # All classifier implementations
├── evaluation/     # Metrics, load tests, cost calculator
├── results/        # Benchmark outputs (gitignored)
└── run_benchmark.py
```
