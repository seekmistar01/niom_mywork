#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from niome_subnet.genomics.dnabert_xgb import DNABERTXGBoostPipeline
from niome_subnet.genomics.logging_utils import setup_trace_logger


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def maybe_sample(records: list[dict], max_samples: int | None, seed: int) -> list[dict]:
    if max_samples is None or len(records) <= max_samples:
        return records
    rng = random.Random(seed)
    sampled = rng.sample(records, max_samples)
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DNABERT-2 + XGBoost model")
    parser.add_argument("--train", type=str, default="data/mock/train.jsonl")
    parser.add_argument("--valid", type=str, default="data/mock/valid.jsonl")
    parser.add_argument("--model-out", type=str, default="artifacts/xgb_model.json")
    parser.add_argument("--label-map-out", type=str, default="artifacts/label_map.json")
    parser.add_argument("--metrics-out", type=str, default="artifacts/train_metrics.json")
    parser.add_argument("--log-file", type=str, default="logs/train_dnabert_xgb.log")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = setup_trace_logger("train_dnabert_xgb", args.log_file)
    logger.info("Starting training with args=%s", vars(args))

    train_records = load_jsonl(args.train)
    valid_records = load_jsonl(args.valid)
    train_records = maybe_sample(train_records, args.max_train_samples, args.seed)
    valid_records = maybe_sample(valid_records, args.max_valid_samples, args.seed + 1)
    logger.info("Loaded records train=%d valid=%d", len(train_records), len(valid_records))

    train_sequences = [rec["sequence"] for rec in train_records]
    train_labels = [int(rec["label"]) for rec in train_records]
    train_pos = sum(train_labels)
    train_neg = len(train_labels) - train_pos
    logger.info(
        "Training class balance: positive=%d negative=%d ratio=%.4f",
        train_pos,
        train_neg,
        (train_pos / max(len(train_labels), 1)),
    )

    pipeline = DNABERTXGBoostPipeline(
        xgb_model_path=args.model_out,
        label_map_path=args.label_map_out,
        log_file=args.log_file.replace(".log", "_pipeline.log"),
    )
    train_metrics = pipeline.fit(
        sequences=train_sequences,
        labels=train_labels,
        model_out=args.model_out,
        label_map_out=args.label_map_out,
    )

    valid_labels = [int(rec["label"]) for rec in valid_records]
    valid_prob = [pipeline.predict(rec["sequence"]).probability for rec in valid_records]
    valid_pred = [1 if p >= 0.5 else 0 for p in valid_prob]

    eval_metrics = {
        "valid_accuracy": float(accuracy_score(valid_labels, valid_pred)),
        "valid_precision": float(precision_score(valid_labels, valid_pred, zero_division=0)),
        "valid_recall": float(recall_score(valid_labels, valid_pred, zero_division=0)),
        "valid_f1": float(f1_score(valid_labels, valid_pred, zero_division=0)),
        "valid_roc_auc": float(roc_auc_score(valid_labels, valid_prob)) if len(set(valid_labels)) > 1 else 0.0,
    }
    metrics = {**train_metrics, **eval_metrics}
    logger.info("Training metrics: %s", metrics)

    os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    logger.info("Saved metrics to %s", args.metrics_out)


if __name__ == "__main__":
    main()
