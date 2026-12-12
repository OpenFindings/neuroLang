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
    lines.append(
        f"  R-STDP Synaptic Drift: {trace.initial_exc_weight:.4f} -> {trace.final_exc_weight:.4f} "
        f"({delta_w:+.4f})"
    )
    lines.append(
        f"  Organoid Energy: {trace.total_energy_nj:.2f} nJ (~{power_uw:.2f} uW)  "
        f"[vs 300W Silicon GPU: ~{ratio:,.0f}x lower cluster power]"
    )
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
        vm = NeuroVM.from_source(source, seed=args.seed)
        trace = vm.run(duration_ms=args.duration)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "chip_name": trace.chip_name,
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
                    },
                    indent=2,
                )
            )
        else:
            print(_format_trace(trace))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
