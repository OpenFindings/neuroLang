"""Interactive 10-minute personal BCI calibration protocol (with --quick mode for testing).

Guides the user through 3 structured blocks:
  1. Calm Baseline (low load, neutral baseline)
  2. Focused Mental Math / High Cognitive Load (calibrates LOAD & ATTENTION)
  3. Rapid Correct vs. Deliberately Wrong Statements (calibrates ERN / error detection)

Records pooled spatiotemporal neural features from any `SignalSource` (LSL, OpenBCI,
Muse, Replay, or Organoid) and fits a `PersonalCalibration` profile saved to JSON.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from neurolang.calibration.model import (
    PersonalCalibration,
    compute_feature_stats,
    fit_logistic_probe,
)
from neurolang.encoder.spatiotemporal import NeuralState, SpatiotemporalNeuralEncoder


# Built-in oddball / error-detection trials: (prompt_text, is_error_trial)
ERN_CALIBRATION_TRIALS: Tuple[Tuple[str, bool], ...] = (
    ("7 + 8 = 15", False),
    ("Water boils at 100°C at sea level.", False),
    ("9 + 6 = 21", True),
    ("Python lists are zero-indexed.", False),
    ("3 * 9 = 27", False),
    ("The sun rises in the west.", True),
    ("12 - 5 = 7", False),
    ("HTTP 404 means Request Succeeded.", True),
    ("A triangle has 3 sides.", False),
    ("2 ^ 5 = 19", True),
    ("15 / 3 = 5", False),
    ("Earth has 4 natural moons.", True),
)

LOAD_CALIBRATION_PROMPTS: Tuple[str, ...] = (
    "Count backwards from 200 by 7s silently: 200, 193, 186...",
    "Multiply 17 x 14 in your head without writing it down.",
    "Hold these 6 digits in mind and reverse them: 4 - 9 - 2 - 7 - 1 - 6.",
    "Mentally compute: (23 + 19) * 3 - 14.",
)


@dataclass
class CalibrationConfig:
    subject_id: str = "me"
    source_name: str = "replay"
    # Full 10-minute defaults: ~2.5 min calm, ~2.5 min load, ~5 min ERN oddball
    calm_epochs: int = 20
    load_epochs: int = 20
    ern_trials: int = 12
    epoch_ms: float = 400.0
    realtime_sleep: bool = True
    ern_latency_ms: float = 180.0

    @classmethod
    def quick(cls, subject_id: str = "me", source_name: str = "replay") -> "CalibrationConfig":
        """Fast ~1 second non-blocking calibration preset for testing and dry-runs."""
        return cls(
            subject_id=subject_id,
            source_name=source_name,
            calm_epochs=6,
            load_epochs=6,
            ern_trials=8,
            epoch_ms=60.0,
            realtime_sleep=False,
        )


def extract_calibration_features(state: NeuralState) -> List[float]:
    """Extract a stable 11D feature vector from a `NeuralState` for personal linear probes."""
    if not state.tokens:
        return [0.0] * 11
    dim = len(state.tokens[0].embedding)
    n_tok = len(state.tokens)
    pooled = [sum(tok.embedding[d] for tok in state.tokens) / n_tok for d in range(dim)]
    global_sync = state.region_synchrony.get("all", 0.0)
    cortex_sync = state.region_synchrony.get("cortex", global_sync)
    return pooled + [global_sync, cortex_sync, state.prediction_error]


def _collect_epoch(
    signal_source: object,
    encoder: SpatiotemporalNeuralEncoder,
    epoch_ms: float,
    realtime_sleep: bool,
) -> List[float]:
    dt_ms = float(getattr(signal_source, "dt_ms", 4.0))
    steps = max(4, int(round(epoch_ms / dt_ms)))
    step_s = dt_ms / 1000.0
    last_state: Optional[NeuralState] = None

    for _ in range(steps):
        frame = signal_source.step()  # type: ignore[attr-defined]
        encoder.push(frame)
        last_state = encoder.encode_latest(signal_source.regions)  # type: ignore[attr-defined]
        if realtime_sleep:
            time.sleep(min(0.02, step_s))

    assert last_state is not None
    return extract_calibration_features(last_state)


def run_calibration_session(
    signal_source: object,
    config: CalibrationConfig,
    *,
    output_path: Optional[str | Path] = None,
    emit_text: Callable[[str], None] = print,
) -> PersonalCalibration:
    """Run the 3-block personal BCI calibration protocol and fit ERN / LOAD / ATTENTION probes."""
    dt_ms = float(getattr(signal_source, "dt_ms", 4.0))
    encoder = SpatiotemporalNeuralEncoder(window_ms=40.0, dt_ms=dt_ms)

    # Warm up sliding window
    for _ in range(encoder.max_frames):
        encoder.push(signal_source.step())  # type: ignore[attr-defined]

    all_features: List[List[float]] = []
    calm_feats: List[List[float]] = []
    load_feats: List[List[float]] = []
    ern_pos_feats: List[List[float]] = []
    ern_neg_feats: List[List[float]] = []

    emit_text(
        f"=== NeuroLang Personal Calibration (subject={config.subject_id}, source={config.source_name}) ==="
    )

    # Block 1: Calm Baseline
    emit_text("\n[Block 1/3] Calm Baseline — Relax your jaw, breathe steadily, look at the center dot (•).")
    for i in range(config.calm_epochs):
        feat = _collect_epoch(signal_source, encoder, config.epoch_ms, config.realtime_sleep)
        calm_feats.append(feat)
        all_features.append(feat)
        if config.realtime_sleep and (i + 1) % max(1, config.calm_epochs // 4) == 0:
            emit_text(f"  Calm progress: {i + 1}/{config.calm_epochs}")

    # Block 2: High Cognitive Load / Focused Mental Math
    emit_text("\n[Block 2/3] Cognitive Load — Focus intensely on the mental math prompts:")
    for i in range(config.load_epochs):
        if i % max(1, config.load_epochs // len(LOAD_CALIBRATION_PROMPTS)) == 0:
            prompt = LOAD_CALIBRATION_PROMPTS[(i // max(1, config.load_epochs // len(LOAD_CALIBRATION_PROMPTS))) % len(LOAD_CALIBRATION_PROMPTS)]
            emit_text(f"  > {prompt}")
        # If running on simulated organoid, inject mild cortex drive so quick/demo runs separate cleanly
        if hasattr(signal_source, "schedule_stimulation") and config.source_name == "organoid":
            signal_source.schedule_stimulation([4, 5, 6, 7], amplitude=18.0, duration_ms=10.0, pattern="biphasic")  # type: ignore[attr-defined]
        feat = _collect_epoch(signal_source, encoder, config.epoch_ms, config.realtime_sleep)
        load_feats.append(feat)
        all_features.append(feat)

    # Block 3: ERN Error-Detection Oddball Trials
    emit_text("\n[Block 3/3] Error-Detection (ERN) — Read each statement carefully; notice when one is WRONG:")
    for i in range(config.ern_trials):
        stmt, is_error = ERN_CALIBRATION_TRIALS[i % len(ERN_CALIBRATION_TRIALS)]
        tag = "[ERROR]" if is_error else "[OK]   "
        emit_text(f"  Trial {i + 1:2d}/{config.ern_trials}  {tag}  {stmt}")
        if is_error and hasattr(signal_source, "schedule_stimulation") and config.source_name == "organoid":
            signal_source.schedule_stimulation([0, 1, 4, 5], amplitude=30.0, duration_ms=10.0, pattern="burst")  # type: ignore[attr-defined]
        feat = _collect_epoch(signal_source, encoder, config.epoch_ms, config.realtime_sleep)
        all_features.append(feat)
        if is_error:
            ern_pos_feats.append(feat)
        else:
            ern_neg_feats.append(feat)

    # Normalize all collected features and train personal linear probes
    mean, std = compute_feature_stats(all_features)

    def _norm(rows: Sequence[Sequence[float]]) -> List[List[float]]:
        return [
            [(row[d] - mean[d]) / max(std[d], 1e-4) for d in range(len(mean))]
            for row in rows
        ]

    # 1. LOAD probe: load_feats (1) vs calm_feats (0)
    load_probe = fit_logistic_probe(
        _norm(load_feats) + _norm(calm_feats),
        [1] * len(load_feats) + [0] * len(calm_feats),
    )

    # 2. ERN probe: error trials (1) vs correct trials + calm (0)
    ern_probe = fit_logistic_probe(
        _norm(ern_pos_feats) + _norm(ern_neg_feats + calm_feats),
        [1] * len(ern_pos_feats) + [0] * (len(ern_neg_feats) + len(calm_feats)),
    )

    # 3. ATTENTION probe: engaged task epochs (correct ERN + load) vs calm baseline
    attn_pos = ern_neg_feats + load_feats
    attn_probe = fit_logistic_probe(
        _norm(attn_pos) + _norm(calm_feats),
        [1] * len(attn_pos) + [0] * len(calm_feats),
    )

    profile = PersonalCalibration(
        subject_id=config.subject_id,
        source_name=config.source_name,
        feature_mean=mean,
        feature_std=std,
        probes={
            "LOAD": load_probe,
            "ERN": ern_probe,
            "ATTENTION": attn_probe,
        },
        ern_latency_ms=config.ern_latency_ms,
        metadata={
            "total_epochs": len(all_features),
            "calm_epochs": len(calm_feats),
            "load_epochs": len(load_feats),
            "ern_error_trials": len(ern_pos_feats),
            "ern_correct_trials": len(ern_neg_feats),
        },
    )

    emit_text("\n=== Calibration Complete ===")
    for name, probe in profile.probes.items():
        emit_text(
            f"  Probe {name:<10s}: train_acc={probe.train_accuracy * 100:5.1f}% "
            f"(pos={probe.n_pos}, neg={probe.n_neg})"
        )

    if output_path is not None:
        saved = profile.save(output_path)
        emit_text(f"  Saved personal calibration profile to: {saved}")

    return profile
