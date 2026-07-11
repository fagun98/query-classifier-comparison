"""ModernBERT / DeBERTa fine-tuned classifier."""

from __future__ import annotations

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import (
    DEBERTA_FALLBACK_MODEL,
    INTENTS,
    MODERNBERT_MODEL,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_EPOCHS,
)


class ModernBERTClassifier(BaseClassifier):
    name = "modernbert"

    def __init__(self, model_dir: Path | str | None = None) -> None:
        super().__init__(model_dir)
        self.base_model = self._resolve_model_name()
        self.tokenizer = None
        self.model = None
        self.label2id = {label: idx for idx, label in enumerate(INTENTS)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        self.labels = INTENTS

    def _resolve_model_name(self) -> str:
        metadata = self.load_metadata()
        if metadata.get("model"):
            return metadata["model"]
        try:
            AutoTokenizer.from_pretrained(MODERNBERT_MODEL)
            return MODERNBERT_MODEL
        except Exception:
            return DEBERTA_FALLBACK_MODEL

    def _tokenize(self, examples):
        return self.tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

    def train(self, texts: list[str], labels: list[str]) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model,
            num_labels=len(self.labels),
            id2label=self.id2label,
            label2id=self.label2id,
        )
        encoded_labels = [self.label2id[label] for label in labels]
        dataset = Dataset.from_dict({"text": texts, "label": encoded_labels})
        tokenized = dataset.map(self._tokenize, batched=True)
        args = TrainingArguments(
            output_dir=str(self.model_dir / "checkpoints"),
            num_train_epochs=TRANSFORMER_EPOCHS,
            per_device_train_batch_size=TRANSFORMER_BATCH_SIZE,
            logging_steps=50,
            save_strategy="no",
            report_to=[],
        )
        trainer = Trainer(model=self.model, args=args, train_dataset=tokenized)
        trainer.train()
        self._save()
        self._is_loaded = True

    def _save(self) -> None:
        assert self.model is not None and self.tokenizer is not None
        self.model.save_pretrained(str(self.model_dir))
        self.tokenizer.save_pretrained(str(self.model_dir))
        self.save_metadata({"type": "modernbert", "labels": self.labels, "model": self.base_model})

    def load(self) -> None:
        self.base_model = self._resolve_model_name()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.eval()
        metadata = self.load_metadata()
        self.labels = metadata.get("labels", INTENTS)
        self._is_loaded = True

    def predict(self, text: str) -> tuple[str, float]:
        if not self._is_loaded or self.model is None or self.tokenizer is None:
            self.load()
        assert self.model is not None and self.tokenizer is not None
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].numpy()
        idx = int(np.argmax(probs))
        return self.id2label[idx], float(probs[idx])

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not self._is_loaded or self.model is None or self.tokenizer is None:
            self.load()
        assert self.model is not None and self.tokenizer is not None
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).numpy()
        return [(self.id2label[int(row.argmax())], float(row[row.argmax()])) for row in probs]
