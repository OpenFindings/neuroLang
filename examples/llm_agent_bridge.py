"""End-to-end demo: Neural ERN / Focus events driving a streaming local LLM + MCP bridge.

Run in zero-dependency mock mode (starts a local mock Ollama streaming server):
    python3 -m examples.llm_agent_bridge

Run against a real local Ollama server:
    python3 -m examples.llm_agent_bridge --backend ollama --model llama3.2:3b --prompt "Explain R-STDP in 2 sentences."

Run against a real vLLM / OpenAI-compatible server:
    python3 -m examples.llm_agent_bridge --backend vllm --url http://localhost:8000 --model Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from neurolang.bridges import CompositeBridge, MCPBridge, OllamaBridge, OpenAICompatBridge
from neurolang.runtime.vm import EmittedEvent, NeuroVM


class _MockOllamaHandler(BaseHTTPRequestHandler):
    """In-process streaming NDJSON server simulating a local 4B LLM."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        req_body = json.loads(self.rfile.read(length).decode("utf-8"))
        system = req_body.get("system", "")
        if "cognitive load" in system.lower():
            tokens = ["[Simple] ", "Neurons ", "fire ", "spikes ", "when ", "stimulated."]
        else:
            tokens = [
                "Step 1: ",
                "verify ",
                "synaptic ",
                "propagation ",
                "across ",
                "cortex ",
                "electrodes...",
            ]

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for tok in tokens:
            line = json.dumps({"response": tok, "done": False}) + "\n"
            try:
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            except BrokenPipeError:
                return
            time.sleep(0.015)
        try:
            self.wfile.write((json.dumps({"response": "", "done": True}) + "\n").encode("utf-8"))
            self.wfile.flush()
        except BrokenPipeError:
            return


def _run_mock_demo(program_path: Path, duration_ms: float) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    mcp_buf = io.StringIO()
    ollama = OllamaBridge(
        base_url=f"http://127.0.0.1:{port}",
        default_model="llama3.2:3b",
        target_map={"local_small_llm_4b": "llama3.2:3b"},
        prompt="Explain how biological ERN can prune LLM hallucinations.",
        on_rollback=lambda evt, partial: print(
            f"  [ROLLBACK @ {evt.time_ms:5.1f}ms] ERN={evt.payload.get('ern', 0):.2f} "
            f"aborted stream (partial={partial!r})"
        ),
    )
    mcp = MCPBridge(
        transport="stdio",
        stream=mcp_buf,
        tool_map={"AGENT_ROLLBACK": "rollback_agent_step"},
    )
    bridge = CompositeBridge([ollama, mcp])

    try:
        # 1. Demonstrate live mid-stream cancellation when an ERN rollback fires concurrently
        print("=== Part 1: Live Mid-Stream Cancellation on ERN AGENT_ROLLBACK ===")
        stream_out: dict[str, object] = {}

        def _worker() -> None:
            text, aborted = ollama.generate("Draft a long reasoning chain...")
            stream_out["text"] = text
            stream_out["aborted"] = aborted

        t = threading.Thread(target=_worker)
        t.start()
        time.sleep(0.04)  # Let 2-3 tokens stream out, then inject ERN rollback!
        bridge(EmittedEvent(time_ms=40.0, name="AGENT_ROLLBACK", payload={"ern": 0.94}))
        t.join(timeout=5.0)
        print(f"  Stream finished: aborted={stream_out.get('aborted')}, kept={stream_out.get('text')!r}\n")

        # 2. Run full NeuroLang program wired into OllamaBridge + MCPBridge
        print(f"=== Part 2: Running {program_path.name} ({duration_ms:.0f}ms) ===")
        source = program_path.read_text(encoding="utf-8")
        vm = NeuroVM.from_source(source, seed=42, on_event=bridge)
        trace = vm.run(duration_ms=duration_ms)

        routed = [r for r in ollama.history if r.action == "routed"]
        simplified = [r for r in ollama.history if r.action == "simplified"]
        mcp_lines = [line for line in mcp_buf.getvalue().splitlines() if line.strip()]
        print(
            f"  Completed {trace.total_steps} steps | "
            f"LLM_ROUTE calls={len(routed)} | "
            f"AGENT_ROLLBACKs={ollama.rollback_count} | "
            f"SIMPLIFY switches={len(simplified)} | "
            f"MCP JSON-RPC messages={len(mcp_lines)}"
        )
        if routed:
            print(f"  Sample LLM output ({routed[-1].target}, style={routed[-1].metadata.get('style')}): {routed[-1].output}")
        if mcp_lines:
            print(f"  Sample MCP payload: {mcp_lines[0]}")
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroLang -> Ollama / vLLM / MCP bridge demo")
    parser.add_argument(
        "--backend",
        choices=("mock", "ollama", "vllm"),
        default="mock",
        help="Backend to run against (default: self-contained mock streaming server)",
    )
    parser.add_argument("--url", type=str, default=None, help="Server URL for ollama/vllm")
    parser.add_argument("--model", type=str, default=None, help="Model name for ollama/vllm")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain how biological ERN can prune LLM hallucinations in one sentence.",
    )
    parser.add_argument(
        "--program",
        type=Path,
        default=Path(__file__).resolve().parent / "agent_copilot.nlang",
    )
    parser.add_argument("--duration", type=float, default=260.0)
    args = parser.parse_args()

    if args.backend == "mock":
        _run_mock_demo(args.program, args.duration)
        return 0

    if args.backend == "ollama":
        bridge = OllamaBridge(
            base_url=args.url or "http://localhost:11434",
            default_model=args.model or "llama3.2:3b",
            prompt=args.prompt,
            on_token=lambda tok: print(tok, end="", flush=True),
        )
    else:
        bridge = OpenAICompatBridge(
            base_url=args.url or "http://localhost:8000",
            default_model=args.model or "Qwen/Qwen2.5-3B-Instruct",
            prompt=args.prompt,
            on_token=lambda tok: print(tok, end="", flush=True),
        )

    source = args.program.read_text(encoding="utf-8")
    vm = NeuroVM.from_source(source, seed=42, on_event=bridge)
    trace = vm.run(duration_ms=args.duration)
    print(f"\nDone: {len(trace.events)} events, {len(bridge.history)} bridge actions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
