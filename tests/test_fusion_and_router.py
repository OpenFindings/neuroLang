"""Unit tests for Logprob x ERN fusion gate, streaming logprob parsing, and DualModelRouter escalation."""

from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, List, Optional, Tuple

from neurolang.bridges import DualModelRouter, OllamaBridge, OpenAICompatBridge
from neurolang.chat import BrainAlignedChatSession, LogprobERNFusion, MockStreamingLLM
from neurolang.drivers import RecordingReplayDriver
from neurolang.runtime.vm import EmittedEvent, NeuroVM


class _EphemeralServer:
    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_EphemeralServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestLogprobERNFusion(unittest.TestCase):
    def test_suppresses_blink_on_confident_token_and_prunes_hallucination(self) -> None:
        gate = LogprobERNFusion(threshold=0.42, base_weight=0.25)

        # Blink artifact (ERN=0.72) on a 97%-confident token (logprob=-0.03) -> suppressed
        blink = gate.evaluate(ern_score=0.72, logprob=-0.03)
        self.assertFalse(blink.should_prune)
        self.assertEqual(blink.reason, "suppressed_high_confidence_artifact")
        self.assertLess(blink.fusion_score, 0.42)

        # Genuine hallucination (ERN=0.85) on a 12%-confident token (logprob=-2.10) -> pruned
        halluc = gate.evaluate(ern_score=0.85, logprob=-2.10)
        self.assertTrue(halluc.should_prune)
        self.assertEqual(halluc.reason, "fused_ern_low_confidence")
        self.assertGreater(halluc.fusion_score, 0.70)

        # Graceful fallback when backend omits logprob
        no_lp = gate.evaluate(ern_score=0.80, logprob=None)
        self.assertTrue(no_lp.should_prune)
        self.assertIsNone(no_lp.token_prob)

    def test_streaming_logprob_extraction_ollama_and_vllm(self) -> None:
        class OllamaLPHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for tok, lp in (("Ok ", -0.02), ("2+2=5 ", -2.2)):
                    line = json.dumps({"response": tok, "logprobs": [{"logprob": lp}], "done": False}) + "\n"
                    self.wfile.write(line.encode())
                    self.wfile.flush()
                self.wfile.write((json.dumps({"response": "", "done": True}) + "\n").encode())
                self.wfile.flush()

        class VLLMLPHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok, lp in (("Hi ", -0.05), ("wrong ", -1.9)):
                    chunk = {
                        "choices": [
                            {"delta": {"content": tok}, "logprobs": {"content": [{"logprob": lp}]}}
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        with _EphemeralServer(OllamaLPHandler) as o_srv, _EphemeralServer(VLLMLPHandler) as v_srv:
            o_meta: List[Tuple[str, Optional[float]]] = []
            ob = OllamaBridge(base_url=o_srv.url, on_token_meta=lambda t, lp: o_meta.append((t, lp)))
            ob.generate("test")
            self.assertEqual(o_meta, [("Ok ", -0.02), ("2+2=5 ", -2.2)])

            v_meta: List[Tuple[str, Optional[float]]] = []
            vb = OpenAICompatBridge(base_url=v_srv.url, on_token_meta=lambda t, lp: v_meta.append((t, lp)))
            vb.generate("test")
            self.assertEqual(v_meta, [("Hi ", -0.05), ("wrong ", -1.9)])


class TestDualModelRouterAndEndToEndChat(unittest.TestCase):
    def test_dual_model_router_stays_fast_and_escalates_on_ern_or_load(self) -> None:
        models_called: List[str] = []

        class RouterMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode())
                model = body.get("model", "")
                models_called.append(model)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                if "14b" in model:
                    toks = [("[Strong 14B] ", -0.02), ("2 + 2 = 4.", -0.01)]
                else:
                    toks = [
                        ("First, ", -0.03),
                        ("to ", -0.02),
                        ("solve: ", -0.03),
                        ("2 + 2 = 5 ", -2.10),
                        ("and ", -0.40),
                        ("more...", -0.50),
                    ]
                for tok, lp in toks:
                    try:
                        self.wfile.write(
                            (json.dumps({"response": tok, "logprobs": [{"logprob": lp}], "done": False}) + "\n").encode()
                        )
                        self.wfile.flush()
                    except BrokenPipeError:
                        return
                    time.sleep(0.035)
                try:
                    self.wfile.write((json.dumps({"response": "", "done": True}) + "\n").encode())
                    self.wfile.flush()
                except BrokenPipeError:
                    return

        with _EphemeralServer(RouterMockHandler) as srv:
            fast = OllamaBridge(base_url=srv.url, default_model="llama3.2:3b")
            strong = OllamaBridge(base_url=srv.url, default_model="qwen2.5:14b")
            escalations: List[Tuple[str, str]] = []
            router = DualModelRouter(
                fast,
                strong,
                escalate_after_prunes=1,
                on_escalate=lambda m, r: escalations.append((m, r)),
            )

            # Direct event routing: normal stays fast, high-LOAD escalates to strong
            r_fast = router(EmittedEvent(time_ms=10.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
            self.assertEqual(r_fast.metadata["router_tier"], "fast")
            router(EmittedEvent(time_ms=20.0, name="AUTO_EXPAND", payload={"load": 0.90}))
            r_strong = router(EmittedEvent(time_ms=30.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
            self.assertEqual(r_strong.metadata["router_tier"], "strong")
            self.assertEqual(r_strong.target, "qwen2.5:14b")

            # Full end-to-end chat: blink @ 55ms is SUPPRESSED, ERN @ 180ms PRUNES "2 + 2 = 5 " and escalates to 14B!
            src = (Path(__file__).resolve().parent.parent / "examples" / "adaptive_reasoning.nlang").read_text(
                encoding="utf-8"
            )
            driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=5)
            vm = NeuroVM.from_source(src, signal_source=driver)
            out: List[str] = []
            session = BrainAlignedChatSession(
                vm,
                router=router,
                fusion_gate=LogprobERNFusion(threshold=0.42),
                ern_latency_ms=80.0,
                max_branches=2,
                emit_text=out.append,
            )
            res = session.ask(
                "Solve 2 + 2.",
                auto_regenerate=True,
                simulate_blink_at_ms=55.0,
                simulate_ern_at_ms=175.0,
            )

            self.assertEqual(res.suppressed_false_positives, 1)
            self.assertTrue(res.aborted)
            self.assertTrue(res.escalated_to_strong)
            self.assertEqual(res.final_tier, "strong")
            self.assertIsNotNone(res.rollback)
            assert res.rollback is not None
            self.assertEqual(res.rollback.flagged_text, "2 + 2 = 5 ")
            self.assertIn("[Strong 14B]", res.final_output)
            self.assertGreaterEqual(router.stats.fast_calls, 2)
            self.assertGreaterEqual(router.stats.strong_calls, 2)
            self.assertGreaterEqual(len(escalations), 2)

    def test_mock_chat_with_fusion_gate_suppresses_blink_then_catches_hallucination(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
            encoding="utf-8"
        )
        driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=9)
        vm = NeuroVM.from_source(src, signal_source=driver)
        out: List[str] = []
        session = BrainAlignedChatSession(
            vm,
            mock_llm=MockStreamingLLM(token_delay_s=0.03),
            fusion_gate=LogprobERNFusion(threshold=0.42),
            ern_latency_ms=80.0,
            emit_text=out.append,
        )
        res = session.ask(
            "Solve 2 + 2.",
            auto_regenerate=True,
            simulate_blink_at_ms=50.0,
            simulate_ern_at_ms=215.0,
        )
        self.assertEqual(res.suppressed_false_positives, 1)
        self.assertTrue(res.aborted)
        assert res.rollback is not None
        self.assertEqual(res.rollback.flagged_text, "2 + 2 = 5 ")
        self.assertIn("[Strong 14B", res.final_output)


if __name__ == "__main__":
    unittest.main()
