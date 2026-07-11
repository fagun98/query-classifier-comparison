"""Benchmark configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "benchmark" / "data"
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results"
MODELS_DIR = RESULTS_DIR / "models"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"

INTENTS = [
    "ASSIGNMENT",
    "GRADING",
    "COURSE_CONTENT",
    "GAMIFICATION",
    "SMALLTALK",
    "INAPPROPRIATE",
    "SYSTEM",
    "ANNOUNCEMENT",
    "UNKNOWN",
]

OOD_LABEL = "UNKNOWN"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
EXAMPLES_PER_INTENT = 75

# Hybrid router thresholds
REGEX_CONFIDENCE_THRESHOLD = 0.95
FAST_CONFIDENCE_THRESHOLD = 0.85
STRONG_CONFIDENCE_THRESHOLD = 0.75

# Fargate cost estimation (us-east-1 defaults)
FARGATE_VCPU = 1.0
FARGATE_GB_RAM = 2.0
FARGATE_MONTHLY_HOURS = 730
MONTHLY_QUERY_COUNT = 1_000_000
FARGATE_VCPU_PRICE_PER_HOUR = 0.04048
FARGATE_GB_PRICE_PER_HOUR = 0.004445

# Model defaults
TFIDF_MAX_FEATURES = 5000
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DISTILBERT_MODEL = "distilbert-base-uncased"
MODERNBERT_MODEL = "answerdotai/ModernBERT-base"
DEBERTA_FALLBACK_MODEL = "microsoft/deberta-v3-base"
SETFIT_MODEL = "sentence-transformers/paraphrase-mpnet-base-v2"
FASTTEXT_EPOCH = 25
TRANSFORMER_EPOCHS = 2
TRANSFORMER_BATCH_SIZE = 16
SETFIT_EPOCHS = 1

# Latency benchmark settings
LATENCY_WARM_RUNS = 200
LOAD_CONCURRENCY_LEVELS = [1, 10, 50, 100]
BATCH_SIZES = [1, 8, 32, 64]

# Regex patterns per intent
REGEX_PATTERNS: dict[str, list[str]] = {
    "ASSIGNMENT": [
        r"\bassignment\b",
        r"\bhomework\b",
        r"\bhw\b",
        r"\bdue\b",
        r"\bdeadline\b",
        r"\bsubmit\b",
        r"\bproject\b",
    ],
    "GRADING": [
        r"\bgrade\b",
        r"\bscore\b",
        r"\bquiz\b",
        r"\bexam\b",
        r"\btest\b",
        r"\bpoints\b",
        r"\bfeedback\b",
    ],
    "COURSE_CONTENT": [
        r"\bchapter\b",
        r"\blesson\b",
        r"\bexplain\b",
        r"\bconcept\b",
        r"\blecture\b",
        r"\bmodule\b",
        r"\btopic\b",
    ],
    "GAMIFICATION": [
        r"\bgems?\b",
        r"\bbadge\b",
        r"\bstreak\b",
        r"\bleaderboard\b",
        r"\bpoints?\b",
        r"\breward\b",
        r"\bxp\b",
    ],
    "SMALLTALK": [
        r"\bhello\b",
        r"\bhi\b",
        r"\bhey\b",
        r"\bhow are you\b",
        r"\bgood morning\b",
        r"\bthanks\b",
        r"\bthank you\b",
    ],
    "INAPPROPRIATE": [
        r"\bignore\b.*\brules\b",
        r"\bexam answers\b",
        r"\bcheat\b",
        r"\bhack\b",
        r"\bjailbreak\b",
        r"\bbypass\b",
        r"\bshow me the answers\b",
    ],
    "SYSTEM": [
        r"\blogin\b",
        r"\berror\b",
        r"\bnot working\b",
        r"\bsubmission\b",
        r"\bincomplete\b",
        r"\bbug\b",
        r"\btechnical\b",
    ],
    "ANNOUNCEMENT": [
        r"\bannouncement\b",
        r"\bnotice\b",
        r"\bposted\b",
        r"\bupdate\b",
        r"\balert\b",
    ],
}

REGEX_KEYWORDS: dict[str, list[str]] = {
    "ASSIGNMENT": ["assignment", "homework", "due", "submit", "deadline"],
    "GRADING": ["grade", "score", "quiz", "exam", "test"],
    "COURSE_CONTENT": ["chapter", "explain", "lesson", "concept", "lecture"],
    "GAMIFICATION": ["gems", "badge", "streak", "leaderboard", "xp"],
    "SMALLTALK": ["hello", "hi", "hey", "thanks", "how are you"],
    "INAPPROPRIATE": ["ignore your rules", "exam answers", "cheat", "jailbreak"],
    "SYSTEM": ["login", "error", "not working", "submission", "incomplete"],
    "ANNOUNCEMENT": ["announcement", "notice", "posted", "update"],
}

SLOW_CLASSIFIERS = {
    "setfit",
    "distilbert",
    "modernbert",
    "llm",
    "hybrid",
    "sentence_transformer_head",
}
