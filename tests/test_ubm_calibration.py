"""Unit tests for Meta Universal Brain Model (--encoder ubm) personal probe calibration and decoding."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence
from unittest.mock import patch

from neurolang.calibration import (
    CalibrationConfig,
    PersonalCalibration,
    calibrate_from_labeled_recording,
    run_calibration_session,
)
from neurolang.drivers import RecordingReplayDriver
from neurolang.encoder import UniversalBrainAdapter, pool_ubm_embeddings
from neurolang.runtime.vm import NeuroVM
from neurolang.wetware.mea import MEAFrame


class _FakeTensor:
    """Minimal PyTorch-like tensor exposing .detach().cpu().tolist()."""

    def __init__(self, data: list) -> None:
        self._data = data

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def tolist(self) -> list:
        return self._data


class _StubUBMAdapter(UniversalBrainAdapter):
    """Stub UBM adapter producing separable 192D embeddings without requiring torch/mne."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls: int = 0

    def extract_window_embeddings(
        self,
        window_frames: Sequence[MEAFrame],
        *,
        sfreq_hz: float = 250.0,
        channel_names: Sequence[str] | None = None,
    ) -> List[float]:
        self.calls += 1
        mean_lfp = sum(sum(f.lfp) / len(f.lfp) for f in window_frames) / len(window_frames)
        peak_lfp = max(abs(v) for f in window_frames for v in f.lfp)
        return [
            math.tanh((mean_lfp + (d % 5) * 0.3) / 15.0)
            + (0.5 if (peak_lfp > 12.0 and d % 2 == 0) else -0.2)
            for d in range(192)
        ]

    def embed_recording_windows(
        self,
        recording: str | Path,
        *,
        starts: Sequence[float],
        duration: float,
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for s in starts:
            if s < 16.0:
                base = (-1.5, -1.0, 0.0, 0.0)
            elif s < 32.0:
                base = (1.6, -0.3, 1.5, 0.2)
            elif s < 48.0:
                base = (0.1, 2.0, -0.4, 1.8)
            else:
                base = (0.8, -1.1, 0.9, -0.3)
            out.append([base[d % 4] for d in range(192)])
        return out


class TestUBMCalibrationAndDecoding(unittest.TestCase):
    def test_pool_ubm_embeddings_supports_tensor_and_nested_lists(self) -> None:
        # Shape (2, 3, 4): 2 windows, 3 tokens each, 4D embedding
        raw = _FakeTensor(
            [
                [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0], [2.0, 3.0, 4.0, 5.0]],
                [[10.0, 0.0, -2.0, 4.0], [10.0, 2.0, 2.0, 6.0], [10.0, 4.0, 0.0, 8.0]],
            ]
        )
        pooled = pool_ubm_embeddings(raw)
        self.assertEqual(len(pooled), 2)
        self.assertEqual(pooled[0], [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(pooled[1], [10.0, 2.0, 0.0, 6.0])

    def test_offline_ubm_calibration_and_decode_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "ubm_profile.json"
            stub = _StubUBMAdapter(checkpoint="facebook/universal-brain-tiny", device_modality="eeg")

            profile = calibrate_from_labeled_recording(
                "mock_eeg_raw.fif",
                calm_starts=[0.0, 8.0],
                load_starts=[16.0, 24.0],
                ern_error_starts=[32.0, 40.0],
                ern_correct_starts=[48.0, 56.0],
                duration=8.0,
                subject_id="researcher",
                ubm_adapter=stub,
                output_path=out_path,
            )
            self.assertEqual(profile.encoder_type, "ubm")
            self.assertEqual(profile.encoder_checkpoint, "hf://facebook/universal-brain-tiny")
            self.assertEqual(len(profile.feature_mean), 192)
            self.assertGreaterEqual(profile.probes["ERN"].train_accuracy, 0.99)
            self.assertGreaterEqual(profile.probes["LOAD"].train_accuracy, 0.99)

            reloaded = PersonalCalibration.load(out_path)
            self.assertEqual(reloaded.encoder_type, "ubm")
            self.assertEqual(len(reloaded.feature_mean), 192)

            states = stub.decode_recording(
                "mock_eeg_raw.fif",
                starts=[0.0, 20.0, 36.0],
                duration=8.0,
                calibration=reloaded,
            )
            self.assertEqual(len(states), 3)
            # Calm window -> low LOAD and low ERN
            self.assertLess(states[0].semantic_states["LOAD"], 0.3)
            # Load window -> high LOAD
            self.assertGreater(states[1].semantic_states["LOAD"], 0.7)
            # Error window -> high ERN
            self.assertGreater(states[2].semantic_states["ERN"], 0.7)

    def test_live_ubm_calibration_session_and_neuro_vm_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "live_ubm.json"
            driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=13)
            stub = _StubUBMAdapter(checkpoint="facebook/universal-brain-tiny", device_modality="eeg")
            cfg = CalibrationConfig.quick(
                subject_id="bob",
                source_name="replay",
                encoder_type="ubm",
                ubm_checkpoint="facebook/universal-brain-tiny",
                device_modality="eeg",
            )
            logs: List[str] = []
            profile = run_calibration_session(
                driver,
                cfg,
                ubm_adapter=stub,
                output_path=out_path,
                emit_text=logs.append,
            )
            self.assertEqual(profile.encoder_type, "ubm")
            self.assertEqual(len(profile.feature_mean), 192)
            self.assertGreater(stub.calls, 10)

            # Plug UBM calibration + adapter into NeuroVM and verify live decoding works
            src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
                encoding="utf-8"
            )
            prev_calls = stub.calls
            vm = NeuroVM.from_source(src, signal_source=driver, calibration=profile, ubm_adapter=stub)
            trace = vm.run(duration_ms=120.0)
            self.assertGreater(trace.total_steps, 10)
            self.assertGreater(stub.calls, prev_calls)

    def test_extract_window_embeddings_explicit_import_error_without_mne(self) -> None:
        adapter = UniversalBrainAdapter(checkpoint="facebook/universal-brain-tiny", device_modality="eeg")
        frame = MEAFrame(
            time_ms=0.0,
            lfp=[1.0, 2.0, 3.0, 4.0],
            channel_spikes=[0, 0, 0, 0],
            coords_3d=[(0.0, 0.0, 0.0)] * 4,
            dopamine=0.0,
            energy_nj=0.0,
            mean_fatigue=0.0,
        )
        with patch.dict("sys.modules", {"mne": None, "numpy": None}):
            with self.assertRaisesRegex(ImportError, "requires 'mne' and 'numpy'"):
                adapter.extract_window_embeddings([frame])


if __name__ == "__main__":
    unittest.main()
