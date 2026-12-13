"""Unit tests for personal BCI calibration and timestamp-aligned local LLM chat terminal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurolang.__main__ import main as cli_main
from neurolang.calibration import (
    CalibrationConfig,
    PersonalCalibration,
    fit_logistic_probe,
    run_calibration_session,
)
from neurolang.chat import (
    BrainAlignedChatSession,
    MockStreamingLLM,
    TimestampAlignedTimeline,
)
from neurolang.drivers import RecordingReplayDriver
from neurolang.runtime.vm import NeuroVM


class TestPersonalCalibration(unittest.TestCase):
    def test_logistic_probe_separates_linearly_separable_classes(self) -> None:
        pos = [[2.0, 1.5], [2.5, 2.0], [1.8, 1.2], [2.2, 1.9]]
        neg = [[-2.0, -1.5], [-2.5, -2.0], [-1.8, -1.2], [-2.2, -1.9]]
        probe = fit_logistic_probe(pos + neg, [1] * 4 + [0] * 4)
        self.assertGreaterEqual(probe.train_accuracy, 0.99)
        self.assertGreater(probe.predict_proba([2.0, 2.0]), 0.85)
        self.assertLess(probe.predict_proba([-2.0, -2.0]), 0.15)

    def test_calibration_session_save_load_and_vm_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "profile.json"
            driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=17)
            cfg = CalibrationConfig.quick(subject_id="alice", source_name="replay")
            logs: list[str] = []
            profile = run_calibration_session(driver, cfg, output_path=out_path, emit_text=logs.append)

            self.assertTrue(out_path.exists())
            self.assertEqual(set(profile.probes.keys()), {"LOAD", "ERN", "ATTENTION"})

            reloaded = PersonalCalibration.load(out_path)
            self.assertEqual(reloaded.subject_id, "alice")
            self.assertEqual(len(reloaded.feature_mean), 11)

            # Plug loaded profile into NeuroVM and verify calibrated encoding runs cleanly
            src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
                encoding="utf-8"
            )
            vm = NeuroVM.from_source(src, signal_source=driver, calibration=reloaded)
            trace = vm.run(duration_ms=240.0)
            self.assertGreater(trace.total_steps, 40)

    def test_cli_calibrate_quick(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "cli_cal.json"
            rc = cli_main(["calibrate", "--quick", "--source", "replay", "--output", str(out_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())


class TestTimestampAlignedChat(unittest.TestCase):
    def test_timeline_pinpoints_token_with_ern_latency(self) -> None:
        tl = TimestampAlignedTimeline()
        # Manually populate deterministic timestamps
        from neurolang.chat.terminal import TokenTimestamp

        tl.tokens = [
            TokenTimestamp(0, "First, ", 20.0),
            TokenTimestamp(1, "assume ", 80.0),
            TokenTimestamp(2, "2 + 2 = 5 ", 160.0),
            TokenTimestamp(3, "and ", 240.0),
            TokenTimestamp(4, "multiply.", 320.0),
        ]
        # ERN detected at 360ms with 180ms biological lag -> target = 180ms -> token #2 ("2 + 2 = 5 ")
        aligned = tl.locate_flagged_token(ern_time_ms=360.0, ern_latency_ms=180.0, ern_score=0.91)
        self.assertIsNotNone(aligned)
        assert aligned is not None
        self.assertEqual(aligned.flagged_token_index, 2)
        self.assertEqual(aligned.flagged_text, "2 + 2 = 5 ")
        self.assertEqual(aligned.prefix_before_error, "First, assume ")

    def test_brain_aligned_chat_aborts_and_regenerates_on_ern(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
            encoding="utf-8"
        )
        driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=7)
        vm = NeuroVM.from_source(src, signal_source=driver)
        output_chunks: list[str] = []

        session = BrainAlignedChatSession(
            vm,
            mock_llm=MockStreamingLLM(token_delay_s=0.025),
            ern_latency_ms=100.0,
            emit_text=output_chunks.append,
        )
        result = session.ask(
            "Solve 2 + 2 step by step.",
            auto_regenerate=True,
            simulate_ern_at_ms=175.0,
        )
        self.assertTrue(result.aborted)
        self.assertIsNotNone(result.rollback)
        self.assertIn("corrected answer avoids the hallucinated step", result.final_output)
        self.assertNotIn("infinity.", result.initial_output)

    def test_cli_chat_single_turn_demo(self) -> None:
        rc = cli_main(
            [
                "chat",
                "--source",
                "replay",
                "--prompt",
                "Explain ERN pruning.",
                "--simulate-ern-at-ms",
                "160",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
