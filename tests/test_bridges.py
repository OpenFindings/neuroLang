"""Unit tests for NeuroLang host bridges: Ollama, vLLM/OpenAI-compatible, MCP, and Composite."""

from __future__ import annotations

import io
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from neurolang.bridges import (
    CompositeBridge,
    MCPBridge,
    OllamaBridge,
    OpenAICompatBridge,
)
from neurolang.runtime.vm import EmittedEvent, NeuroVM


class _ServerFixture:
    """Context manager spinning up an ephemeral local ThreadingHTTPServer."""

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_ServerFixture":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestOllamaBridge(unittest.TestCase):
    def test_ollama_route_simplify_and_midstream_rollback(self) -> None:
        received_requests: List[Dict[str, Any]] = []
        first_token_sent = threading.Event()
        release_rest = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_requests.append(body)

                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()

                if body.get("prompt") == "SLOW_STREAM":
                    for idx, tok in enumerate(("tok0 ", "tok1 ", "tok2 ", "tok3 ")):
                        try:
                            self.wfile.write((json.dumps({"response": tok, "done": False}) + "\n").encode())
                            self.wfile.flush()
                        except BrokenPipeError:
                            return
                        if idx == 0:
                            first_token_sent.set()
                            release_rest.wait(timeout=2.0)
                    try:
                        self.wfile.write((json.dumps({"response": "", "done": True}) + "\n").encode())
                        self.wfile.flush()
                    except BrokenPipeError:
                        return
                else:
                    for tok in ("Hello ", "organoid!"):
                        self.wfile.write((json.dumps({"response": tok, "done": False}) + "\n").encode())
                        self.wfile.flush()
                    self.wfile.write((json.dumps({"response": "", "done": True}) + "\n").encode())
                    self.wfile.flush()

        with _ServerFixture(Handler) as srv:
            tokens_seen: List[str] = []
            rollbacks: List[str] = []
            bridge = OllamaBridge(
                base_url=srv.url,
                default_model="llama3.2:3b",
                target_map={"local_small_llm_4b": "qwen2.5:3b"},
                prompt="Default prompt",
                on_token=tokens_seen.append,
                on_rollback=lambda evt, partial: rollbacks.append(partial),
            )

            # 1. Normal LLM_ROUTE
            res = bridge(EmittedEvent(time_ms=10.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
            self.assertEqual(res.action, "routed")
            self.assertEqual(res.target, "qwen2.5:3b")
            self.assertEqual(res.output, "Hello organoid!")
            self.assertEqual("".join(tokens_seen), "Hello organoid!")

            # 2. SIMPLIFY_RESPONSE switches style to simplify for subsequent route
            simp = bridge(EmittedEvent(time_ms=20.0, name="SIMPLIFY_RESPONSE", payload={"load": 0.85}))
            self.assertEqual(simp.action, "simplified")
            bridge(EmittedEvent(time_ms=30.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
            self.assertIn("cognitive load", received_requests[-1]["system"].lower())

            # 3. Mid-stream cancellation on AGENT_ROLLBACK
            stream_result: Dict[str, Any] = {}

            def _run_slow() -> None:
                text, aborted = bridge.generate("SLOW_STREAM")
                stream_result["text"] = text
                stream_result["aborted"] = aborted

            worker = threading.Thread(target=_run_slow)
            worker.start()
            self.assertTrue(first_token_sent.wait(timeout=2.0))
            time.sleep(0.02)
            rb_res = bridge(EmittedEvent(time_ms=45.0, name="AGENT_ROLLBACK", payload={"ern": 0.92}))
            release_rest.set()
            worker.join(timeout=3.0)

            self.assertEqual(rb_res.action, "cancelled")
            self.assertTrue(rb_res.aborted)
            self.assertTrue(stream_result.get("aborted"))
            self.assertIn("tok0", stream_result.get("text", ""))
            self.assertNotIn("tok3", stream_result.get("text", ""))
            self.assertEqual(len(rollbacks), 1)


class TestOpenAICompatBridge(unittest.TestCase):
    def test_vllm_sse_streaming_and_auth_header(self) -> None:
        captured_headers: Dict[str, str] = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                captured_headers["Authorization"] = self.headers.get("Authorization", "")
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("Fast ", "local ", "inference."):
                    chunk = {"choices": [{"delta": {"content": piece}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        with _ServerFixture(Handler) as srv:
            bridge = OpenAICompatBridge(
                base_url=srv.url,
                default_model="Qwen/Qwen2.5-3B-Instruct",
                api_key="test-token-123",
            )
            res = bridge(EmittedEvent(time_ms=50.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
            self.assertEqual(res.action, "routed")
            self.assertEqual(res.output, "Fast local inference.")
            self.assertEqual(captured_headers["Authorization"], "Bearer test-token-123")


class TestMCPAndCompositeBridge(unittest.TestCase):
    def test_mcp_stdio_notifications_and_tool_calls(self) -> None:
        buf = io.StringIO()
        mcp = MCPBridge(
            transport="stdio",
            stream=buf,
            tool_map={"AGENT_ROLLBACK": "rollback_agent"},
        )

        r1 = mcp(EmittedEvent(time_ms=12.0, name="LLM_ROUTE", payload={"target": "local_small_llm_4b"}))
        r2 = mcp(EmittedEvent(time_ms=25.0, name="AGENT_ROLLBACK", payload={"ern": 0.88}))

        self.assertEqual(r1.action, "mcp_notified")
        self.assertEqual(r2.action, "mcp_tool_called")

        lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["method"], "notifications/neurolang/event")
        self.assertEqual(lines[0]["params"]["event"], "LLM_ROUTE")
        self.assertEqual(lines[1]["method"], "tools/call")
        self.assertEqual(lines[1]["params"]["name"], "rollback_agent")
        self.assertAlmostEqual(lines[1]["params"]["arguments"]["ern"], 0.88)

    def test_mcp_http_transport(self) -> None:
        received: List[Dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length).decode("utf-8")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode())

        with _ServerFixture(Handler) as srv:
            mcp = MCPBridge(
                transport="http",
                endpoint_url=f"{srv.url}/mcp",
                tool_map={"AGENT_ROLLBACK": "rollback_agent"},
            )
            res = mcp(EmittedEvent(time_ms=88.0, name="AGENT_ROLLBACK", payload={"ern": 0.91}))
            self.assertEqual(res.action, "mcp_tool_called")
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["method"], "tools/call")

    def test_composite_bridge_integrated_with_neuro_vm(self) -> None:
        class FastHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"response": "ok", "done": True}).encode())

        with _ServerFixture(FastHandler) as srv:
            buf = io.StringIO()
            ollama = OllamaBridge(base_url=srv.url, stream=False)
            mcp = MCPBridge(transport="stdio", stream=buf)
            composite = CompositeBridge([ollama, mcp])

            src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
                encoding="utf-8"
            )
            vm = NeuroVM.from_source(src, seed=42, on_event=composite)
            trace = vm.run(duration_ms=250.0)

            self.assertGreater(len(trace.events), 0)
            self.assertEqual(len(composite.history), len(trace.events))
            self.assertEqual(len(ollama.history), len(trace.events))
            self.assertEqual(len(mcp.history), len(trace.events))
            self.assertGreater(ollama.route_count, 0)


if __name__ == "__main__":
    unittest.main()
