#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from niome_subnet.genomics.logging_utils import setup_trace_logger


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Prediction file not found at '{path}'. Run scripts/test_miner_pipeline.py first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score miner prediction outputs")
    parser.add_argument("--pred", type=str, default="outputs/test_predictions.jsonl")
    parser.add_argument("--out", type=str, default="outputs/final_score.json")
    parser.add_argument("--log-file", type=str, default="logs/score_predictions.log")
    args = parser.parse_args()

    logger = setup_trace_logger("score_predictions", args.log_file)
    logger.info("Scoring predictions args=%s", vars(args))
    rows = load_jsonl(args.pred)
    if not rows:
        raise RuntimeError(f"No prediction rows in {args.pred}")

    y_true = [int(r["label"]) for r in rows]
    y_pred = [int(r["prediction"]) for r in rows]
    y_prob = [float(r.get("probability", 0.0)) for r in rows]
    latencies = [float(r.get("latency_ms", 0.0)) for r in rows]

    quality = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0,
    }
    mean_latency = sum(latencies) / len(latencies)
    latency_penalty = min(mean_latency / 2000.0, 1.0)
    latency_score = max(0.0, 1.0 - math.sqrt(latency_penalty))
    final_score = 0.7 * quality["f1"] + 0.3 * latency_score

    result = {
        "samples": len(rows),
        "quality": quality,
        "latency_ms_mean": mean_latency,
        "latency_score": latency_score,
        "final_score": final_score,
        "formula": "final_score = 0.7 * f1 + 0.3 * latency_score",
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    logger.info("Scoring complete: %s", result)
    logger.info("Saved final score to %s", args.out)


if __name__ == "__main__":
    main()
