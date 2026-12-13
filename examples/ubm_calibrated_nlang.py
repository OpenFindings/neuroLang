"""Train personal linear probes on frozen Meta Universal Brain embeddings and decode recording windows.

Run with real Meta Universal Brain weights + MNE recording:
    pip install universal-brain mne
    python3 -m examples.ubm_calibrated_nlang --recording path/to/eeg_raw.fif --checkpoint tiny

Run in zero-dependency dry-run mode (uses a deterministic 192D mock Universal Brain adapter):
    python3 -m examples.ubm_calibrated_nlang --mock
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path
from typing import List, Sequence

from neurolang.calibration import calibrate_from_labeled_recording
from neurolang.encoder import UniversalBrainAdapter


class _MockUBMAdapter(UniversalBrainAdapter):
    """Deterministic 192D Universal Brain Tiny stand-in for zero-dependency verification."""

    def embed_recording_windows(
        self,
        recording: str | Path,
        *,
        starts: Sequence[float],
        duration: float,
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for s in starts:
            # Generate distinct 192D representations by window index (calm / load / error / ok)
            if s < 16.0:
                base = [-1.2, -0.8, 0.1, 0.2]
            elif s < 32.0:
                base = [1.4, -0.2, 1.3, 0.4]
            elif s < 48.0:
                base = [0.2, 1.8, -0.5, 1.6]
            else:
                base = [0.6, -0.9, 0.7, -0.4]
            vec = [base[d % 4] + 0.05 * math.sin((d + 1) * (s + 1.0)) for d in range(192)]
            out.append(vec)
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=None, help="Path to MNE recording (.fif/.edf)")
    parser.add_argument("--checkpoint", choices=("tiny", "base"), default="tiny")
    parser.add_argument("--modality", choices=("eeg", "meg", "ieeg", "fmri", "fnirs"), default="eeg")
    parser.add_argument("--output", type=Path, default=Path("ubm_calibration.json"))
    parser.add_argument("--mock", action="store_true", help="Run zero-dependency 192D mock demo")
    args = parser.parse_args()

    if not args.mock and args.recording is None:
        parser.error("Provide --recording path/to/file.fif or pass --mock for a dry-run.")

    ckpt = f"facebook/universal-brain-{args.checkpoint}"
    adapter = (
        _MockUBMAdapter(checkpoint=ckpt, device_modality=args.modality)
        if args.mock
        else UniversalBrainAdapter(checkpoint=ckpt, device_modality=args.modality)
    )
    recording_path = args.recording or Path("mock_eeg_raw.fif")

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / args.output.name if args.mock else args.output
        profile = calibrate_from_labeled_recording(
            recording_path,
            calm_starts=[0.0, 8.0],
            load_starts=[16.0, 24.0],
            ern_error_starts=[32.0, 40.0],
            ern_correct_starts=[48.0, 56.0],
            duration=8.0,
            subject_id="demo_subject",
            checkpoint=ckpt,
            device_modality=args.modality,
            ubm_adapter=adapter,
            output_path=out_path,
        )
        print(f"Trained UBM Linear Probes ({profile.encoder_checkpoint}, {len(profile.feature_mean)}D):")
        for k, probe in profile.probes.items():
            print(f"  {k:<10s}: train_acc={probe.train_accuracy * 100:5.1f}%")

        states = adapter.decode_recording(
            recording_path,
            starts=[0.0, 20.0, 36.0, 52.0],
            duration=8.0,
            calibration=profile,
        )
        print("\nDecoded NeuralState sequence from frozen UBM embeddings:")
        for st in states:
            print(f"  t={st.time_ms:7.1f}ms -> {st.semantic_states}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
