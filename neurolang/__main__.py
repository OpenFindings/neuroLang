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


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--source",
        choices=("organoid", "replay", "keyboard", "lsl", "openbci", "muse", "neuronode"),
        default="organoid",
        help="Neural signal source: simulated organoid (default), keyboard simulator, NeuroNode EEG, or BCI driver",
    )
    p.add_argument(
        "--recording",
        type=Path,
        default=None,
        help="Path to CSV, JSON, or MNE (.fif/.edf) recording when --source replay (omit for synthetic EEG)",
    )
    p.add_argument(
        "--stream-name",
        type=str,
        default=None,
        help="Optional LSL stream name filter for --source lsl, muse, or neuronode",
    )
    p.add_argument(
        "--board",
        type=str,
        default="synthetic",
        help="OpenBCI board type (synthetic, cyton, ganglion, cyton_daisy) for --source openbci",
    )
    p.add_argument(
        "--serial-port",
        type=str,
        default="",
        help="Serial port for physical OpenBCI / NeuroNode USB dongle (e.g. /dev/ttyUSB0 or COM3)",
    )


def _build_signal_source(args: argparse.Namespace, duration_ms: float = 1000.0):
    if args.source == "organoid":
        return None
    if args.source in ("replay", "keyboard"):
        from neurolang.drivers import RecordingReplayDriver

        if args.source == "replay" and args.recording is not None:
            return RecordingReplayDriver.from_file(args.recording)
        return RecordingReplayDriver.from_synthetic_eeg(
            duration_s=max(1.0, duration_ms / 1000.0),
            seed=getattr(args, "seed", 42),
        )
    if args.source == "neuronode":
        if args.serial_port:
            from neurolang.drivers import OpenBCIDriver

            board = "cyton" if args.board == "synthetic" else args.board
            return OpenBCIDriver(board=board, serial_port=args.serial_port)
        from neurolang.drivers import LSLDriver

        return LSLDriver(stream_name=args.stream_name)
    if args.source == "lsl":
        from neurolang.drivers import LSLDriver

        return LSLDriver(stream_name=args.stream_name)
    if args.source == "openbci":
        from neurolang.drivers import OpenBCIDriver

        return OpenBCIDriver(board=args.board, serial_port=args.serial_port)
    if args.source == "muse":
        from neurolang.drivers import MuseDriver

        return MuseDriver(stream_name=args.stream_name)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neurolang",
        description="NeuroLang: Brain-Signal Programming Language for Organoid Chips & BCI Coprocessors",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a .nlang program on the organoid chip or BCI source")
    run_p.add_argument("file", type=Path, help="Path to .nlang program")
    run_p.add_argument("--duration", type=float, default=500.0, help="Simulation duration in ms")
    run_p.add_argument("--seed", type=int, default=42, help="Random seed for organoid initialization")
    run_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON execution trace")
    run_p.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Optional personal calibration JSON profile generated by `neurolang calibrate`",
    )
    run_p.add_argument(
        "--bridge",
        choices=("none", "ollama", "vllm", "mcp-stdio", "mcp-http"),
        default="none",
        help="Optional host bridge to forward route()/emit() events to a local LLM or MCP server",
    )
    run_p.add_argument("--bridge-url", type=str, default=None, help="Endpoint URL for ollama/vllm/mcp-http bridge")
    run_p.add_argument("--model", type=str, default=None, help="Default model name for ollama/vllm bridge")
    run_p.add_argument(
        "--prompt",
        type=str,
        default="Summarize the current reasoning step concisely.",
        help="Prompt sent when LLM_ROUTE fires",
    )
    _add_source_args(run_p)

    parse_p = sub.add_parser("check", help="Lex and parse a .nlang file without executing it")
    parse_p.add_argument("file", type=Path, help="Path to .nlang program")

    cal_p = sub.add_parser("calibrate", help="Run the personal BCI calibration protocol and save linear probes")
    cal_p.add_argument("--subject", type=str, default="me", help="Subject identifier")
    cal_p.add_argument("--output", type=Path, default=Path("calibration_profile.json"), help="Output JSON path")
    cal_p.add_argument("--quick", action="store_true", help="Run fast ~1s dry-run preset (no real-time sleeps)")
    cal_p.add_argument(
        "--encoder",
        choices=("dsp", "ubm"),
        default="dsp",
        help="Feature extractor: built-in zero-dep DSP (dsp) or Meta Universal Brain Model (ubm)",
    )
    cal_p.add_argument(
        "--ubm-checkpoint",
        choices=("tiny", "base"),
        default="tiny",
        help="Meta Universal Brain checkpoint size when --encoder ubm (default: tiny)",
    )
    cal_p.add_argument(
        "--modality",
        choices=("eeg", "meg", "ieeg", "fmri", "fnirs"),
        default="eeg",
        help="Recording modality for Meta Universal Brain Model (default: eeg)",
    )
    cal_p.add_argument("--seed", type=int, default=42, help="Random seed when using organoid/synthetic replay")
    _add_source_args(cal_p)

    chat_p = sub.add_parser("chat", help="Launch timestamp-aligned brain-in-the-loop local LLM chat terminal")
    chat_p.add_argument(
        "--program",
        type=Path,
        default=None,
        help="Path to .nlang rule file (default: built-in agent_copilot rules)",
    )
    chat_p.add_argument("--calibration", type=Path, default=None, help="Optional personal calibration JSON profile")
    chat_p.add_argument(
        "--bridge",
        choices=("mock", "ollama", "vllm"),
        default="mock",
        help="Local LLM backend (default: mock streaming LLM)",
    )
    chat_p.add_argument("--bridge-url", type=str, default=None, help="Server URL for ollama/vllm")
    chat_p.add_argument("--model", type=str, default=None, help="Fast local model name for ollama/vllm")
    chat_p.add_argument(
        "--strong-bridge",
        choices=("none", "ollama", "vllm"),
        default="none",
        help="Optional strong fallback backend (e.g. local 14B/32B) escalated on ERN prunes or high LOAD",
    )
    chat_p.add_argument("--strong-url", type=str, default=None, help="Server URL for strong fallback backend")
    chat_p.add_argument("--strong-model", type=str, default=None, help="Strong fallback model name (e.g. qwen2.5:14b)")
    chat_p.add_argument(
        "--escalate-after-prunes",
        type=int,
        default=1,
        help="Escalate from fast model to strong model after this many ERN prunes (default: 1)",
    )
    chat_p.add_argument(
        "--fusion-gate",
        action="store_true",
        help="Enable Logprob x ERN joint fusion gate to suppress blinks on high-confidence tokens",
    )
    chat_p.add_argument(
        "--fusion-threshold",
        type=float,
        default=0.42,
        help="Fusion score threshold for Logprob x ERN pruning (default: 0.42)",
    )
    chat_p.add_argument("--ern-latency-ms", type=float, default=180.0, help="Visual-to-ERN alignment lag in ms")
    chat_p.add_argument("--max-branches", type=int, default=3, help="Max ERN-pruned tree-search branches per turn")
    chat_p.add_argument(
        "--kb",
        type=Path,
        default=None,
        help="Optional local notes/code directory to index for Brain-to-RAG retrieval",
    )
    chat_p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for Flow Shield automatic Markdown thought checkpoints",
    )
    chat_p.add_argument(
        "--keyboard",
        action="store_true",
        help="Enable real-time keyboard neural triggers (Space/e=ERN, b=Blink, l=Load, f=Checkpoint) without a headset",
    )
    chat_p.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive turn and exit")
    chat_p.add_argument(
        "--simulate-blink-at-ms",
        type=float,
        default=None,
        help="Demo flag: inject a simulated blink artifact (ERN=0.72) at this timestamp (ms) to test fusion suppression",
    )
    chat_p.add_argument(
        "--simulate-ern-at-ms",
        type=float,
        default=None,
        help="Demo flag: inject a simulated ERN rollback at this timestamp (ms) during streaming",
    )
    chat_p.add_argument("--seed", type=int, default=42, help="Random seed")
    _add_source_args(chat_p)

    args = parser.parse_args(argv)

    if args.command == "check":
        source = args.file.read_text(encoding="utf-8")
        prog = parse_source(source)
        print(
            f"OK: chip={prog.chip.name if prog.chip else 'default'}, "
            f"regions={len(prog.regions)}, signals={len(prog.signals)}, "
            f"handlers={len(prog.handlers)}, injections={len(prog.injections)}, "
            f"modes={len(prog.modes)}"
        )
        return 0

    if args.command == "calibrate":
        from neurolang.calibration import CalibrationConfig, run_calibration_session
        from neurolang.wetware import OrganoidChip, VirtualMEA

        sig_src = _build_signal_source(args, duration_ms=5000.0)
        if sig_src is None:
            sig_src = VirtualMEA(OrganoidChip(num_neurons=96, dt_ms=1.0, seed=args.seed), num_channels=16)

        ubm_ckpt = f"facebook/universal-brain-{args.ubm_checkpoint}"
        cfg = (
            CalibrationConfig.quick(
                subject_id=args.subject,
                source_name=args.source,
                encoder_type=args.encoder,
                ubm_checkpoint=ubm_ckpt,
                device_modality=args.modality,
            )
            if args.quick
            else CalibrationConfig(
                subject_id=args.subject,
                source_name=args.source,
                encoder_type=args.encoder,
                ubm_checkpoint=ubm_ckpt,
                device_modality=args.modality,
            )
        )
        try:
            run_calibration_session(sig_src, cfg, output_path=args.output)
        finally:
            if hasattr(sig_src, "close"):
                sig_src.close()
        return 0

    if args.command == "chat":
        from neurolang.calibration import PersonalCalibration
        from neurolang.chat import BrainAlignedChatSession, LogprobERNFusion

        cal = PersonalCalibration.load(args.calibration) if args.calibration else None
        sig_src = _build_signal_source(args, duration_ms=10000.0)
        if args.program is not None:
            prog_src = args.program.read_text(encoding="utf-8")
        else:
            default_example = Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang"
            if default_example.exists():
                prog_src = default_example.read_text(encoding="utf-8")
            else:
                prog_src = (
                    "chip default_copilot { neurons: 96; mea_channels: 16; dt: 1.0ms; }\n"
                    "region sensory [0..3]; region cortex [4..11]; region readout [12..15];\n"
                    'on state(ERN) > 0.58 cooldown 60ms { emit("AGENT_ROLLBACK", ern=state(ERN)); }\n'
                    'on state(LOAD) > 0.72 cooldown 80ms { emit("AUTO_EXPAND", load=state(LOAD)); }\n'
                )

        llm_bridge = None
        if args.bridge == "ollama":
            from neurolang.bridges import OllamaBridge

            llm_bridge = OllamaBridge(
                base_url=args.bridge_url or "http://localhost:11434",
                default_model=args.model or "llama3.2:3b",
            )
        elif args.bridge == "vllm":
            from neurolang.bridges import OpenAICompatBridge

            llm_bridge = OpenAICompatBridge(
                base_url=args.bridge_url or "http://localhost:8000",
                default_model=args.model or "Qwen/Qwen2.5-3B-Instruct",
            )

        router = None
        if args.strong_bridge != "none":
            if llm_bridge is None:
                parser.error("--strong-bridge requires --bridge ollama or --bridge vllm")
            from neurolang.bridges import DualModelRouter, OllamaBridge, OpenAICompatBridge

            if args.strong_bridge == "ollama":
                strong_bridge = OllamaBridge(
                    base_url=args.strong_url or args.bridge_url or "http://localhost:11434",
                    default_model=args.strong_model or "qwen2.5:14b",
                )
            else:
                strong_bridge = OpenAICompatBridge(
                    base_url=args.strong_url or args.bridge_url or "http://localhost:8000",
                    default_model=args.strong_model or "Qwen/Qwen2.5-14B-Instruct",
                )
            router = DualModelRouter(
                llm_bridge,
                strong_bridge,
                escalate_after_prunes=args.escalate_after_prunes,
            )

        fusion_gate = LogprobERNFusion(threshold=args.fusion_threshold) if args.fusion_gate else None

        brain_rag = None
        if args.kb is not None:
            from neurolang.rag import BrainRAG, LocalKnowledgeStore

            store = LocalKnowledgeStore()
            n_chunks = store.index_directory(args.kb)
            print(f"  Indexed {n_chunks} local knowledge chunks from {args.kb} for Brain-to-RAG.")
            brain_rag = BrainRAG(store)

        flow_manager = None
        if args.checkpoint_dir is not None:
            from neurolang.flow import FlowShieldManager

            flow_manager = FlowShieldManager(checkpoint_dir=args.checkpoint_dir)

        try:
            vm = NeuroVM.from_source(
                prog_src,
                seed=args.seed,
                signal_source=sig_src,
                calibration=cal,
            )
            use_keyboard = bool(args.keyboard or args.source == "keyboard")
            session = BrainAlignedChatSession(
                vm,
                llm_bridge=llm_bridge if router is None else None,
                router=router,
                fusion_gate=fusion_gate,
                brain_rag=brain_rag,
                flow_manager=flow_manager,
                keyboard_mode=use_keyboard,
                ern_latency_ms=args.ern_latency_ms,
                max_branches=args.max_branches,
                emit_text=lambda s: print(s, end="", flush=True),
            )
            if args.prompt is not None:
                if use_keyboard:
                    from neurolang.chat import KEYBOARD_HUD_BANNER

                    print(KEYBOARD_HUD_BANNER, end="", flush=True)
                print(f"You> {args.prompt}\nAI> ", end="", flush=True)
                session.ask(
                    args.prompt,
                    auto_regenerate=True,
                    simulate_blink_at_ms=args.simulate_blink_at_ms,
                    simulate_ern_at_ms=args.simulate_ern_at_ms,
                )
                return 0
            return session.run_repl()
        finally:
            if sig_src is not None and hasattr(sig_src, "close"):
                sig_src.close()

    if args.command == "run":
        from neurolang.calibration import PersonalCalibration

        source = args.file.read_text(encoding="utf-8")
        cal = PersonalCalibration.load(args.calibration) if args.calibration else None
        signal_source = _build_signal_source(args, duration_ms=args.duration)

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
                calibration=cal,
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
            if cal is not None:
                print(f"  Personal Calibration: subject={cal.subject_id} (probes={', '.join(cal.probes)})")
            if bridge is not None:
                print(f"  Bridge ({args.bridge}) processed {len(bridge.history)} events.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
