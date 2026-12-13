"""Zero-dependency personal BCI calibration: linear probes & JSON profile persistence.

Collects labeled epochs during a short personal calibration session (Baseline / Calm,
High Cognitive Load, and ERN Error-Detection Oddball trials) and fits L2-regularized
logistic linear probes on pooled spatiotemporal neural token embeddings.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _sigmoid(z: float) -> float:
    z = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class LinearProbe:
    """L2-regularized binary logistic linear probe over normalized feature vectors."""

    weights: List[float]
    bias: float
    train_accuracy: float = 0.0
    n_pos: int = 0
    n_neg: int = 0

    def predict_proba(self, x_norm: Sequence[float]) -> float:
        z = self.bias + sum(w * x for w, x in zip(self.weights, x_norm))
        return _sigmoid(z)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": [round(w, 6) for w in self.weights],
            "bias": round(self.bias, 6),
            "train_accuracy": round(self.train_accuracy, 4),
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LinearProbe":
        return cls(
            weights=[float(w) for w in data["weights"]],
            bias=float(data["bias"]),
            train_accuracy=float(data.get("train_accuracy", 0.0)),
            n_pos=int(data.get("n_pos", 0)),
            n_neg=int(data.get("n_neg", 0)),
        )


def fit_logistic_probe(
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    lr: float = 0.25,
    l2: float = 0.05,
    epochs: int = 180,
) -> LinearProbe:
    """Fit a binary logistic regression probe using batch gradient descent (zero external deps)."""
    if not features or len(features) != len(labels):
        raise ValueError("features and labels must be non-empty and have the same length")
    dim = len(features[0])
    n = len(features)
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos

    weights = [0.0] * dim
    bias = 0.0

    # Balance class weights when positive/negative counts differ (common for ERN oddball trials)
    w_pos = (n / (2.0 * n_pos)) if n_pos > 0 else 1.0
    w_neg = (n / (2.0 * n_neg)) if n_neg > 0 else 1.0

    for _ in range(epochs):
        grad_w = [0.0] * dim
        grad_b = 0.0
        for x, y in zip(features, labels):
            p = _sigmoid(bias + sum(w * xi for w, xi in zip(weights, x)))
            cw = w_pos if y == 1 else w_neg
            err = (p - float(y)) * cw
            grad_b += err
            for d in range(dim):
                grad_w[d] += err * x[d]
        inv_n = 1.0 / n
        bias -= lr * (grad_b * inv_n)
        for d in range(dim):
            weights[d] -= lr * (grad_w[d] * inv_n + l2 * weights[d])

    correct = 0
    for x, y in zip(features, labels):
        pred = 1 if _sigmoid(bias + sum(w * xi for w, xi in zip(weights, x))) >= 0.5 else 0
        if pred == y:
            correct += 1
    acc = correct / n

    return LinearProbe(
        weights=weights,
        bias=bias,
        train_accuracy=acc,
        n_pos=n_pos,
        n_neg=n_neg,
    )


@dataclass
class PersonalCalibration:
    """Serializable per-user calibration profile plugged into `SpatiotemporalNeuralEncoder`."""

    subject_id: str
    source_name: str
    feature_mean: List[float]
    feature_std: List[float]
    probes: Dict[str, LinearProbe] = field(default_factory=dict)
    ern_latency_ms: float = 180.0
    encoder_type: str = "dsp"  # "dsp" (built-in 11D) or "ubm" (Meta Universal Brain embeddings)
    encoder_checkpoint: Optional[str] = None
    device_modality: str = "eeg"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def normalize(self, features: Sequence[float]) -> List[float]:
        out: List[float] = []
        for i, val in enumerate(features):
            m = self.feature_mean[i] if i < len(self.feature_mean) else 0.0
            s = self.feature_std[i] if i < len(self.feature_std) else 1.0
            out.append((val - m) / max(s, 1e-4))
        return out

    def predict(self, primitive_name: str, raw_features: Sequence[float]) -> Optional[float]:
        probe = self.probes.get(primitive_name.upper())
        if probe is None:
            return None
        return round(probe.predict_proba(self.normalize(raw_features)), 4)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "subject_id": self.subject_id,
            "source_name": self.source_name,
            "encoder_type": self.encoder_type,
            "encoder_checkpoint": self.encoder_checkpoint,
            "device_modality": self.device_modality,
            "ern_latency_ms": self.ern_latency_ms,
            "feature_mean": [round(x, 6) for x in self.feature_mean],
            "feature_std": [round(x, 6) for x in self.feature_std],
            "probes": {k: v.to_dict() for k, v in self.probes.items()},
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PersonalCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        probes = {k.upper(): LinearProbe.from_dict(v) for k, v in data.get("probes", {}).items()}
        return cls(
            subject_id=str(data.get("subject_id", "default")),
            source_name=str(data.get("source_name", "unknown")),
            feature_mean=[float(x) for x in data["feature_mean"]],
            feature_std=[float(x) for x in data["feature_std"]],
            probes=probes,
            ern_latency_ms=float(data.get("ern_latency_ms", 180.0)),
            encoder_type=str(data.get("encoder_type", "dsp")),
            encoder_checkpoint=data.get("encoder_checkpoint"),
            device_modality=str(data.get("device_modality", "eeg")),
            metadata=dict(data.get("metadata", {})),
        )


def compute_feature_stats(samples: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    if not samples:
        raise ValueError("Cannot compute feature stats from empty sample list")
    dim = len(samples[0])
    n = len(samples)
    means = [sum(row[d] for row in samples) / n for d in range(dim)]
    stds = [
        math.sqrt(sum((row[d] - means[d]) ** 2 for row in samples) / max(1, n)) or 1.0
        for d in range(dim)
    ]
    return means, stds
