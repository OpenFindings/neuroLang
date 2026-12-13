"""Command-line interface for running NeuroLang (.nlang) programs on the simulated organoid chip."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neurolang.dsl.parser import parse_source
from neurolang.runtime.vm import ExecutionTrace, NeuroVM


def _spark_bar(value: float, width: int = 12) -> str:
    clamped = max(0.0, min(1.0, value))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


def _format_trace(trace: ExecutionTrace) -> str:
    lines: list[str] = []
    delta_w = trace.final_exc_weight - trace.initial_exc_weight
    power_uw = (trace.total_energy_nj / max(1e-3, trace.duration_ms)) * 1.0  # nJ / ms == uW
    # Comparison against a typical 300W silicon GPU running for the same duration
    gpu_energy_nj = 300.0 * (trace.duration_ms * 1e-3) * 1e9
    ratio = gpu_energy_nj / max(1e-9, trace.total_energy_nj)

    lines.append("=" * 74)
    lines.append(f"  NeuroLang Wetware Execution Report  |  Chip: {trace.chip_name}")
    lines.append("=" * 74)
    lines.append(
        f"  Duration: {trace.duration_ms:.1f} ms ({trace.total_steps} steps) | "
        f"Total Spikes: {trace.total_spikes}"
    )
    if trace.total_energy_nj > 0.0:
        lines.append(
            f"  R-STDP Synaptic Drift: {trace.initial_exc_weight:.4f} -> {trace.final_exc_weight:.4f} "
            f"({delta_w:+.4f})"
        )
        lines.append(
            f"  Organoid Energy: {trace.total_energy_nj:.2f} nJ (~{power_uw:.2f} uW)  "
            f"[vs 300W Silicon GPU: ~{ratio:,.0f}x lower cluster power]"
        )
    else:
        lines.append("  Mode: External BCI / Recording Signal Source (read-only scalp EEG)")
    lines.append("-" * 74)
    lines.append("  Emitted Host Events (Organoid -> Silicon Agent / Local LLM):")
    if not trace.events:
        lines.append("    (none)")
    else:
        for evt in trace.events[:20]:
            payload_str = ", ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in evt.payload.items()
            )
            lines.append(f"    [{evt.time_ms:6.1f}ms]  {evt.name:<24s}  {payload_str}")
        if len(trace.events) > 20:
            lines.append(f"    ... ({len(trace.events) - 20} more events omitted)")

    if trace.logs:
        lines.append("-" * 74)
        lines.append("  Program Logs:")
        for entry in trace.logs[:15]:
            lines.append(f"    {entry}")

    lines.append("-" * 74)
    lines.append("  Sampled Neural State Timeline (every 50ms):")
    lines.append("    Time    | ATTN         | ERN          | LOAD         | CONV         | DA")
    for pt in trace.timeline:
        if int(round(pt["time_ms"])) % 50 != 0:
            continue
        st = pt["states"]
        lines.append(
            f"    {pt['time_ms']:5.0f}ms | "
            f"{_spark_bar(st.get('ATTENTION', 0.0), 6)} {st.get('ATTENTION', 0.0):.2f} | "
            f"{_spark_bar(st.get('ERN', 0.0), 6)} {st.get('ERN', 0.0):.2f} | "
            f"{_spark_bar(st.get('LOAD', 0.0), 6)} {st.get('LOAD', 0.0):.2f} | "
            f"{_spark_bar(st.get('CONVERGED', 0.0), 6)} {st.get('CONVERGED', 0.0):.2f} | "
            f"{pt['dopamine']:+.2f}"
        )
    lines.append("=" * 74)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neurolang",
        description="NeuroLang: Brain-Signal Programming Language on a Simulated Organoid Chip",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a .nlang program on the simulated organoid chip")
    run_p.add_argument("file", type=Path, help="Path to .nlang program")
    run_p.add_argument("--duration", type=float, default=500.0, help="Simulation duration in ms")
    run_p.add_argument("--seed", type=int, default=42, help="Random seed for organoid initialization")
    run_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON execution trace")
    run_p.add_argument(
        "--bridge",
        choices=("none", "ollama", "vllm", "mcp-stdio", "mcp-http"),
        default="none",
        help="Optional host bridge to forward route()/emit() events to a local LLM or MCP server",
    )
    run_p.add_argument(
        "--bridge-url",
        type=str,
        default=None,
        help="Endpoint URL for ollama/vllm/mcp-http bridge",
    )
    run_p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Default model name for ollama/vllm bridge",
    )
    run_p.add_argument(
        "--prompt",
        type=str,
        default="Summarize the current reasoning step concisely.",
        help="Prompt sent when LLM_ROUTE fires",
    )
    run_p.add_argument(
        "--source",
        choices=("organoid", "replay", "lsl", "openbci", "muse"),
        default="organoid",
        help="Neural signal source: simulated organoid (default) or BCI/recording driver",
    )
    run_p.add_argument(
        "--recording",
        type=Path,
        default=None,
        help="Path to CSV, JSON, or MNE (.fif/.edf) recording when --source replay (omit for synthetic EEG)",
    )
    run_p.add_argument(
        "--stream-name",
        type=str,
        default=None,
        help="Optional LSL stream name filter for --source lsl or --source muse",
    )
    run_p.add_argument(
        "--board",
        type=str,
        default="synthetic",
        help="OpenBCI board type (synthetic, cyton, ganglion, cyton_daisy) for --source openbci",
    )
    run_p.add_argument(
        "--serial-port",
        type=str,
        default="",
        help="Serial port for physical OpenBCI dongle (e.g. /dev/ttyUSB0 or COM3)",
    )

    parse_p = sub.add_parser("check", help="Lex and parse a .nlang file without executing it")
    parse_p.add_argument("file", type=Path, help="Path to .nlang program")

    args = parser.parse_args(argv)
    source = args.file.read_text(encoding="utf-8")

    if args.command == "check":
        prog = parse_source(source)
        print(
            f"OK: chip={prog.chip.name if prog.chip else 'default'}, "
            f"regions={len(prog.regions)}, signals={len(prog.signals)}, "
            f"handlers={len(prog.handlers)}, injections={len(prog.injections)}, "
            f"modes={len(prog.modes)}"
        )
        return 0

    if args.command == "run":
        signal_source = None
        if args.source == "replay":
            from neurolang.drivers import RecordingReplayDriver

            if args.recording is not None:
                signal_source = RecordingReplayDriver.from_file(args.recording)
            else:
                signal_source = RecordingReplayDriver.from_synthetic_eeg(
                    duration_s=max(1.0, args.duration / 1000.0),
                    seed=args.seed,
                )
        elif args.source == "lsl":
            from neurolang.drivers import LSLDriver

            signal_source = LSLDriver(stream_name=args.stream_name)
        elif args.source == "openbci":
            from neurolang.drivers import OpenBCIDriver

            signal_source = OpenBCIDriver(board=args.board, serial_port=args.serial_port)
        elif args.source == "muse":
            from neurolang.drivers import MuseDriver

            signal_source = MuseDriver(stream_name=args.stream_name)

        bridge = None
        if args.bridge == "ollama":
            from neurolang.bridges import OllamaBridge

            bridge = OllamaBridge(
                base_url=args.bridge_url or "http://localhost:11434",
                default_model=args.model or "llama3.2:3b",
                prompt=args.prompt,
            )
        elif args.bridge == "vllm":
            from neurolang.bridges import OpenAICompatBridge

            bridge = OpenAICompatBridge(
                base_url=args.bridge_url or "http://localhost:8000",
                default_model=args.model or "Qwen/Qwen2.5-3B-Instruct",
                prompt=args.prompt,
            )
        elif args.bridge == "mcp-stdio":
            from neurolang.bridges import MCPBridge

            bridge = MCPBridge(transport="stdio")
        elif args.bridge == "mcp-http":
            from neurolang.bridges import MCPBridge

            if not args.bridge_url:
                parser.error("--bridge-url is required when using --bridge mcp-http")
            bridge = MCPBridge(transport="http", endpoint_url=args.bridge_url)

        try:
            vm = NeuroVM.from_source(
                source,
                seed=args.seed,
                on_event=bridge,
                signal_source=signal_source,
            )
            trace = vm.run(duration_ms=args.duration)
        finally:
            if signal_source is not None and hasattr(signal_source, "close"):
                signal_source.close()

        if args.as_json:
            payload = {
                "chip_name": trace.chip_name,
                "source": args.source,
                "duration_ms": trace.duration_ms,
                "total_spikes": trace.total_spikes,
                "initial_exc_weight": trace.initial_exc_weight,
                "final_exc_weight": trace.final_exc_weight,
                "total_energy_nj": trace.total_energy_nj,
                "events": [
                    {"time_ms": e.time_ms, "name": e.name, "payload": e.payload}
                    for e in trace.events
                ],
                "logs": trace.logs,
                "mode_states": trace.mode_states,
                "timeline": trace.timeline,
            }
            if bridge is not None:
                payload["bridge_results"] = [
                    {
                        "time_ms": r.time_ms,
                        "event_name": r.event_name,
                        "action": r.action,
                        "target": r.target,
                        "aborted": r.aborted,
                        "output": r.output,
                    }
                    for r in bridge.history
                ]
            print(json.dumps(payload, indent=2))
        else:
            print(_format_trace(trace))
            if args.source != "organoid":
                print(f"  Signal Source: {args.source} ({signal_source.num_channels} ch @ {signal_source.sfreq_hz:.1f} Hz)")
            if bridge is not None:
                print(f"  Bridge ({args.bridge}) processed {len(bridge.history)} events.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
