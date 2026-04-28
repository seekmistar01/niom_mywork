import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from niome_subnet.genomics.logging_utils import setup_trace_logger


def _normalize_sequence(sequence: str) -> str:
    allowed = {"A", "C", "G", "T", "N"}
    sequence = (sequence or "").upper()
    return "".join(base if base in allowed else "N" for base in sequence)


def build_dna_sequence_from_task(task: dict[str, Any], seq_len: int = 512) -> str:
    """
    Build a deterministic synthetic DNA sequence from task metadata.
    This is used for local training/testing and as a fallback if FASTQ extraction is unavailable.
    """
    seed_basis = json.dumps(task, sort_keys=True)
    seed = int(hashlib.sha256(seed_basis.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    alphabet = ["A", "C", "G", "T"]
    return "".join(rng.choice(alphabet) for _ in range(seq_len))


@dataclass
class PredictorOutput:
    prediction: int
    probability: float
    confidence: float


class DNABERTXGBoostPipeline:
    """
    DNABERT-2 embedding + XGBoost predictor with robust fallback embedding mode.
    """

    def __init__(
        self,
        model_name: str = "zhihan1996/DNABERT-2-117M",
        xgb_model_path: str = "artifacts/xgb_model.json",
        label_map_path: str = "artifacts/label_map.json",
        log_file: str = "logs/dnabert_xgb_pipeline.log",
    ) -> None:
        self.logger = setup_trace_logger("dnabert_xgb_pipeline", log_file)
        self.model_name = model_name
        self.xgb_model_path = xgb_model_path
        self.label_map_path = label_map_path
        self.embedding_dim = 256
        self._tokenizer = None
        self._encoder = None
        self._use_transformers = False
        self._xgb_model: Any | None = None
        self._model_feature_dim: int | None = None
        self.label_map: dict[str, int] = {"negative": 0, "positive": 1}
        self.inverse_label_map: dict[int, str] = {0: "negative", 1: "positive"}
        self._load_assets()

    def _load_assets(self) -> None:
        start = time.perf_counter()
        self.logger.info("Loading DNABERT+XGBoost assets")
        self._try_load_transformers()
        self._try_load_label_map()
        self._try_load_xgb_model()
        self.logger.info(
            "Assets ready (transformers_enabled=%s, model_loaded=%s) in %.3fs",
            self._use_transformers,
            self._xgb_model is not None,
            time.perf_counter() - start,
        )

    def _try_load_transformers(self) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer

            # DNABERT-2 currently requires remote code in HF model repo.
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._encoder = AutoModel.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._encoder.eval()
            hidden_size = int(getattr(self._encoder.config, "hidden_size", 768))
            self.embedding_dim = hidden_size
            self._use_transformers = True
            self.logger.info(
                "Loaded DNABERT model '%s' (hidden_size=%d)",
                self.model_name,
                self.embedding_dim,
            )
        except Exception as exc:
            self._use_transformers = False
            self._tokenizer = None
            self._encoder = None
            self.embedding_dim = 256
            self.logger.warning(
                "Falling back to hash embedding mode (reason=%s)", str(exc)
            )

    def _try_load_label_map(self) -> None:
        if not os.path.exists(self.label_map_path):
            self.logger.warning("Label map not found at %s", self.label_map_path)
            return
        with open(self.label_map_path, "r", encoding="utf-8") as handle:
            self.label_map = json.load(handle)
        self.inverse_label_map = {v: k for k, v in self.label_map.items()}
        self.logger.info("Loaded label map from %s", self.label_map_path)

    def _try_load_xgb_model(self) -> None:
        try:
            import xgboost as xgb
        except Exception as exc:
            self.logger.warning("xgboost unavailable; model load skipped (reason=%s)", str(exc))
            return
        if not os.path.exists(self.xgb_model_path):
            self.logger.warning("XGBoost model not found at %s", self.xgb_model_path)
            return
        self._xgb_model = xgb.XGBClassifier()
        self._xgb_model.load_model(self.xgb_model_path)
        self._model_feature_dim = int(self._xgb_model.get_booster().num_features())
        if self._model_feature_dim > 0:
            self.embedding_dim = self._model_feature_dim
        self.logger.info("Loaded XGBoost model from %s", self.xgb_model_path)
        self.logger.info(
            "Model expects feature dimension=%s", self._model_feature_dim
        )

    def _fallback_hash_embedding(self, sequence: str, dim: int = 256) -> np.ndarray:
        """
        Hashed k-mer embedding fallback.
        Unlike random hash vectors, this preserves sequence motif information and
        enables learning when DNABERT is unavailable.
        """
        vector = np.zeros((dim,), dtype=np.float32)
        if not sequence:
            return vector

        kmers = (3, 4, 5)
        for k in kmers:
            if len(sequence) < k:
                continue
            for i in range(len(sequence) - k + 1):
                kmer = sequence[i : i + k]
                idx = int(hashlib.md5(kmer.encode("utf-8")).hexdigest()[:8], 16) % dim
                vector[idx] += 1.0

        # Add global base composition features into first 4 bins for stability.
        denom = float(len(sequence))
        vector[0] += sequence.count("A") / denom
        vector[1] += sequence.count("C") / denom
        vector[2] += sequence.count("G") / denom
        vector[3] += sequence.count("T") / denom

        norm = np.linalg.norm(vector) + 1e-8
        return vector / norm

    def embed_sequence(self, sequence: str) -> np.ndarray:
        sequence = _normalize_sequence(sequence)
        start = time.perf_counter()

        target_dim = self._model_feature_dim or self.embedding_dim
        if not sequence:
            self.logger.warning("Received empty sequence; returning zero embedding")
            return np.zeros((target_dim,), dtype=np.float32)

        if not self._use_transformers:
            emb = self._fallback_hash_embedding(sequence, target_dim)
            self.logger.debug(
                "Embedded sequence in fallback mode (len=%d) in %.4fs",
                len(sequence),
                time.perf_counter() - start,
            )
            return emb

        try:
            import torch

            inputs = self._tokenizer(
                sequence, return_tensors="pt", truncation=True, max_length=512
            )
            with torch.no_grad():
                outputs = self._encoder(**inputs)
                pooled = outputs.last_hidden_state.mean(dim=1).squeeze(0)
                emb = pooled.detach().cpu().numpy().astype(np.float32)
            self.logger.debug(
                "Embedded sequence with DNABERT (len=%d) in %.4fs",
                len(sequence),
                time.perf_counter() - start,
            )
            return self._align_embedding_dim(emb, target_dim)
        except Exception as exc:
            self.logger.warning(
                "DNABERT embedding failed; using fallback hash embedding (reason=%s)",
                str(exc),
            )
            return self._fallback_hash_embedding(sequence, target_dim)

    def _align_embedding_dim(self, emb: np.ndarray, target_dim: int) -> np.ndarray:
        """Pad or truncate embedding so shape always matches trained model."""
        current_dim = int(emb.shape[0])
        if current_dim == target_dim:
            return emb
        if current_dim > target_dim:
            self.logger.warning(
                "Embedding dimension %d > target %d; truncating",
                current_dim,
                target_dim,
            )
            return emb[:target_dim]
        self.logger.warning(
            "Embedding dimension %d < target %d; zero-padding",
            current_dim,
            target_dim,
        )
        padded = np.zeros((target_dim,), dtype=np.float32)
        padded[:current_dim] = emb
        return padded

    def predict(self, sequence: str) -> PredictorOutput:
        start = time.perf_counter()
        target_dim = self._model_feature_dim or self.embedding_dim
        emb = self._align_embedding_dim(self.embed_sequence(sequence), target_dim).reshape(
            1, -1
        )

        if self._xgb_model is None:
            # deterministic fallback if model has not been trained yet
            score = float(np.clip(emb.mean() * 0.5 + 0.5, 0.0, 1.0))
            pred = int(score >= 0.5)
            self.logger.warning(
                "Using fallback predictor because XGBoost model is unavailable"
            )
            return PredictorOutput(
                prediction=pred, probability=score, confidence=abs(score - 0.5) * 2.0
            )

        try:
            proba = float(self._xgb_model.predict_proba(emb)[0][1])
        except ValueError as exc:
            msg = str(exc)
            if "Feature shape mismatch" in msg and self._model_feature_dim:
                self.logger.warning(
                    "Feature mismatch during predict; rebuilding fallback embedding with model dimension=%d",
                    self._model_feature_dim,
                )
                fallback = self._fallback_hash_embedding(
                    _normalize_sequence(sequence), self._model_feature_dim
                ).reshape(1, -1)
                proba = float(self._xgb_model.predict_proba(fallback)[0][1])
            else:
                raise
        pred = int(proba >= 0.5)
        conf = abs(proba - 0.5) * 2.0
        self.logger.debug(
            "Predicted class=%d prob=%.4f conf=%.4f in %.4fs",
            pred,
            proba,
            conf,
            time.perf_counter() - start,
        )
        return PredictorOutput(prediction=pred, probability=proba, confidence=conf)

    def fit(
        self,
        sequences: list[str],
        labels: list[int],
        model_out: str = "artifacts/xgb_model.json",
        label_map_out: str = "artifacts/label_map.json",
    ) -> dict[str, Any]:
        start = time.perf_counter()
        os.makedirs(os.path.dirname(model_out), exist_ok=True)
        os.makedirs(os.path.dirname(label_map_out), exist_ok=True)
        self.logger.info("Training XGBoost model on %d samples", len(sequences))
        try:
            import xgboost as xgb
        except Exception as exc:
            raise RuntimeError(f"xgboost is required for training but unavailable: {exc}") from exc

        X = np.stack([self.embed_sequence(seq) for seq in sequences], axis=0)
        y = np.asarray(labels, dtype=np.int32)
        self.logger.info("Training matrix shape: X=%s y=%s", X.shape, y.shape)

        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=4,
            min_child_weight=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            reg_alpha=0.2,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X, y)
        model.save_model(model_out)
        self._xgb_model = model
        self._model_feature_dim = int(X.shape[1])
        self.xgb_model_path = model_out
        self.label_map = {"negative": 0, "positive": 1}
        self.inverse_label_map = {0: "negative", 1: "positive"}
        with open(label_map_out, "w", encoding="utf-8") as handle:
            json.dump(self.label_map, handle, indent=2)

        train_proba = model.predict_proba(X)[:, 1]
        train_pred = (train_proba >= 0.5).astype(np.int32)
        accuracy = float((train_pred == y).mean())
        duration = time.perf_counter() - start
        metrics = {
            "train_accuracy": accuracy,
            "num_samples": int(len(sequences)),
            "embedding_dim": int(X.shape[1]),
            "training_seconds": duration,
            "model_path": model_out,
            "label_map_path": label_map_out,
        }
        self.logger.info("Training complete metrics=%s", metrics)
        return metrics
