#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
import uuid
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from niome_subnet.genomics.dnabert_xgb import build_dna_sequence_from_task
from niome_subnet.genomics.logging_utils import setup_trace_logger


POSITIVE_MOTIFS = ["GATTACA", "CAGTGG", "TATAAA", "GGGCCC"]
NEGATIVE_MOTIFS = ["TTTTTT", "CCCCCC", "AAAAAA", "CGCGCG"]


def random_task(rng: random.Random, idx: int) -> dict:
    chromosomes = ["1", "2", "3", "7", "11", "17", "X"]
    genes = ["BRCA1", "BRCA2", "TP53", "EGFR", "CFTR", "APOE", "KRAS"]
    chromosome = rng.choice(chromosomes)
    start = rng.randint(10_000, 999_999)
    length = rng.randint(200, 3000)
    task_id = f"task-{idx}-{uuid.uuid4().hex[:10]}"
    return {
        "task_id": task_id,
        "version": "1.0",
        "type": "genomics-variant-sim",
        "input": {
            "read1_fastq": f"https://mock.local/{task_id}/read_1.fq",
            "read2_fastq": f"https://mock.local/{task_id}/read_2.fq",
        },
        "output_spec": {"format": "vcf", "required_fields": ["CHROM", "POS", "REF", "ALT"]},
        "genome_context": {
            "chromosome": chromosome,
            "region": f"{chromosome}:{start}-{start + length}",
            "gene": rng.choice(genes),
        },
        "expected_variant_count": rng.randint(1, 10),
    }


def _inject_motif(
    sequence: str, motif: str, rng: random.Random, copies: int = 1
) -> str:
    mutable = list(sequence)
    for _ in range(copies):
        if len(motif) >= len(mutable):
            break
        start = rng.randint(0, len(mutable) - len(motif))
        mutable[start : start + len(motif)] = list(motif)
    return "".join(mutable)


def task_to_record(task: dict, seq_len: int, rng: random.Random) -> dict:
    base_sequence = build_dna_sequence_from_task(task, seq_len=seq_len)

    # Balanced classes for better training stability.
    label = 1 if rng.random() < 0.5 else 0
    if label == 1:
        motif = rng.choice(POSITIVE_MOTIFS)
        sequence = _inject_motif(base_sequence, motif, rng, copies=rng.randint(2, 4))
        task["expected_variant_count"] = rng.randint(6, 10)
    else:
        motif = rng.choice(NEGATIVE_MOTIFS)
        sequence = _inject_motif(base_sequence, motif, rng, copies=rng.randint(1, 2))
        task["expected_variant_count"] = rng.randint(1, 5)

    # Small controlled label noise to avoid overfitting unrealistically.
    if rng.random() < 0.02:
        label = 1 - label

    return {
        "task": task,
        "sequence": sequence,
        "label": label,
        "metadata": {
            "created_at": datetime.now(tz=timezone.utc).isoformat(),
            "source": "generate_mock_input_data.py",
        },
    }


def write_jsonl(path: str, records: list[dict], logger) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger.info("Writing %d records to %s", len(records), path)
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mock miner input data")
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-valid", type=int, default=600)
    parser.add_argument("--n-test", type=int, default=600)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="data/mock")
    parser.add_argument("--log-file", type=str, default="logs/generate_mock_input_data.log")
    args = parser.parse_args()

    logger = setup_trace_logger("generate_mock_input_data", args.log_file)
    logger.info("Starting mock data generation with args=%s", vars(args))

    rng = random.Random(args.seed)
    train_records: list[dict] = []
    valid_records: list[dict] = []
    test_records: list[dict] = []

    for idx in range(args.n_train):
        train_records.append(task_to_record(random_task(rng, idx), args.seq_len, rng))
        if idx % 250 == 0 and idx > 0:
            logger.debug("Generated train samples: %d/%d", idx, args.n_train)

    for idx in range(args.n_valid):
        valid_records.append(
            task_to_record(random_task(rng, 100_000 + idx), args.seq_len, rng)
        )

    for idx in range(args.n_test):
        test_records.append(
            task_to_record(random_task(rng, 200_000 + idx), args.seq_len, rng)
        )

    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train_records, logger)
    write_jsonl(os.path.join(args.out_dir, "valid.jsonl"), valid_records, logger)
    write_jsonl(os.path.join(args.out_dir, "test.jsonl"), test_records, logger)

    logger.info(
        "Mock generation complete: train=%d valid=%d test=%d",
        len(train_records),
        len(valid_records),
        len(test_records),
    )


if __name__ == "__main__":
    main()
