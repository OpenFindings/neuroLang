"""Unit tests for Keyboard Neural Trigger mode and hardware upgrade funnel."""

from __future__ import annotations

import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import List

from neurolang.__main__ import main as cli_main
from neurolang.chat import (
    BrainAlignedChatSession,
    KeyboardNeuralListener,
    LogprobERNFusion,
    MockStreamingLLM,
    key_to_neural_event,
)
from neurolang.drivers import RecordingReplayDriver
from neurolang.flow import FlowShieldManager
from neurolang.runtime.vm import NeuroVM


class TestKeyboardNeuralMode(unittest.TestCase):
    def test_key_to_neural_event_mappings(self) -> None:
        self.assertEqual(key_to_neural_event(" ", 10.0).name, "AGENT_ROLLBACK")  # type: ignore[union-attr]
        self.assertEqual(key_to_neural_event("e", 10.0).name, "AGENT_ROLLBACK")  # type: ignore[union-attr]
        blink = key_to_neural_event("b", 10.0)
        self.assertIsNotNone(blink)
        assert blink is not None
        self.assertEqual(blink.payload["source"], "keyboard_blink")
        self.assertEqual(key_to_neural_event("l", 10.0).name, "AUTO_EXPAND")  # type: ignore[union-attr]
        self.assertEqual(key_to_neural_event("f", 10.0).name, "THOUGHT_CHECKPOINT")  # type: ignore[union-attr]
        self.assertIsNone(key_to_neural_event("x", 10.0))

    def test_keyboard_blink_suppression_ern_prune_and_upgrade_nudge(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
            encoding="utf-8"
        )
        driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=3)
        vm = NeuroVM.from_source(src, signal_source=driver)

        kq: "queue.Queue[str]" = queue.Queue()
        listener = KeyboardNeuralListener(key_queue=kq)
        chunks: List[str] = []
        session = BrainAlignedChatSession(
            vm,
            mock_llm=MockStreamingLLM(token_delay_s=0.03),
            fusion_gate=LogprobERNFusion(threshold=0.42),
            keyboard_mode=True,
            key_listener=listener,
            ern_latency_ms=80.0,
            emit_text=chunks.append,
        )

        # Schedule 'b' (blink on confident opening token) at 50ms, then Space (ERN on '2 + 2 = 5 ') at 215ms
        def _tap_keys() -> None:
            time.sleep(0.05)
            listener.inject_key("b")
            time.sleep(0.165)
            listener.inject_key(" ")

        t = threading.Thread(target=_tap_keys, daemon=True)
        t.start()
        res = session.ask("Solve 2 + 2.", auto_regenerate=True)
        t.join(timeout=2.0)

        rendered = "".join(chunks)
        self.assertEqual(res.keyboard_triggers_used, 2)
        self.assertEqual(res.suppressed_false_positives, 1)
        self.assertTrue(res.aborted)
        self.assertIsNotNone(res.rollback)
        assert res.rollback is not None
        self.assertEqual(res.rollback.flagged_text, "2 + 2 = 5 ")
        # Hardware upgrade funnel nudge appears automatically once user experiences keyboard pruning
        self.assertIn("https://humannode.dev/#p-eeg", rendered)
        self.assertIn("--source neuronode", rendered)

    def test_keyboard_load_expand_and_flow_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = (Path(__file__).resolve().parent.parent / "examples" / "flow_shield.nlang").read_text(
                encoding="utf-8"
            )
            driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=4)
            vm = NeuroVM.from_source(src, signal_source=driver)
            flow = FlowShieldManager(checkpoint_dir=Path(tmp) / "cp")
            listener = KeyboardNeuralListener(key_queue=queue.Queue())
            chunks: List[str] = []

            session = BrainAlignedChatSession(
                vm,
                mock_llm=MockStreamingLLM(token_delay_s=0.02),
                flow_manager=flow,
                keyboard_mode=True,
                key_listener=listener,
                emit_text=chunks.append,
            )

            def _tap_lf() -> None:
                time.sleep(0.03)
                listener.inject_key("l")
                time.sleep(0.03)
                listener.inject_key("f")

            t = threading.Thread(target=_tap_lf, daemon=True)
            t.start()
            res = session.ask("Explain STDP.", auto_regenerate=False)
            t.join(timeout=2.0)

            self.assertEqual(res.keyboard_triggers_used, 2)
            self.assertIsNotNone(res.expanded_output)
            self.assertIn("[Deep Explain]", res.expanded_output or "")
            self.assertEqual(len(flow.saved_checkpoints), 1)

    def test_cli_source_keyboard_non_tty_safe(self) -> None:
        rc = cli_main(
            [
                "chat",
                "--source",
                "keyboard",
                "--fusion-gate",
                "--prompt",
                "Quick non-TTY check",
                "--simulate-ern-at-ms",
                "260",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
