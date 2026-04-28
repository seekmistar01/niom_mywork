#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from niome_subnet.genomics.dnabert_xgb import DNABERTXGBoostPipeline
from niome_subnet.genomics.logging_utils import setup_trace_logger


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = int((len(sorted_values) - 1) * pct)
    return float(sorted_values[idx])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local miner inference test")
    parser.add_argument("--test", type=str, default="data/mock/test.jsonl")
    parser.add_argument("--model-path", type=str, default="artifacts/xgb_model.json")
    parser.add_argument("--label-map-path", type=str, default="artifacts/label_map.json")
    parser.add_argument("--pred-out", type=str, default="outputs/test_predictions.jsonl")
    parser.add_argument("--metrics-out", type=str, default="outputs/test_metrics.json")
    parser.add_argument("--log-file", type=str, default="logs/test_miner_pipeline.log")
    args = parser.parse_args()

    logger = setup_trace_logger("test_miner_pipeline", args.log_file)
    logger.info("Starting miner pipeline test with args=%s", vars(args))

    test_records = load_jsonl(args.test)
    logger.info("Loaded %d test records", len(test_records))
    pipeline = DNABERTXGBoostPipeline(
        xgb_model_path=args.model_path,
        label_map_path=args.label_map_path,
        log_file=args.log_file.replace(".log", "_pipeline.log"),
    )

    latencies_ms: list[float] = []
    predictions: list[dict] = []

    for idx, rec in enumerate(test_records):
        try:
            start = time.perf_counter()
            result = pipeline.predict(rec["sequence"])
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)
            predictions.append(
                {
                    "task_id": rec["task"]["task_id"],
                    "label": int(rec["label"]),
                    "prediction": int(result.prediction),
                    "probability": float(result.probability),
                    "confidence": float(result.confidence),
                    "latency_ms": float(elapsed_ms),
                }
            )
        except Exception as exc:
            logger.error(
                "Failed inference for task_id=%s idx=%d reason=%s",
                rec.get("task", {}).get("task_id"),
                idx,
                str(exc),
            )
        if idx % 100 == 0:
            logger.debug("Processed %d/%d test samples", idx, len(test_records))

    os.makedirs(os.path.dirname(args.pred_out), exist_ok=True)
    with open(args.pred_out, "w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row) + "\n")

    metrics = {
        "num_samples": len(predictions),
        "latency_ms_mean": float(statistics.mean(latencies_ms) if latencies_ms else 0.0),
        "latency_ms_p50": percentile(latencies_ms, 0.50),
        "latency_ms_p95": percentile(latencies_ms, 0.95),
        "latency_ms_p99": percentile(latencies_ms, 0.99),
        "predictions_path": args.pred_out,
    }
    os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    logger.info("Saved test metrics to %s", args.metrics_out)
    logger.info("Test metrics: %s", metrics)


if __name__ == "__main__":
    main()
