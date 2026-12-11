"""Reactive closed-loop virtual machine executing NeuroLang programs on a simulated OrganoidChip."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from neurolang.dsl.ast_nodes import (
    ActionStmt,
    BinaryOp,
    BoolLiteral,
    CallExpr,
    Expr,
    Identifier,
    IfStmt,
    NumberLiteral,
    Program,
    Stmt,
    StringLiteral,
    UnaryOp,
)
from neurolang.dsl.parser import parse_source
from neurolang.encoder.spatiotemporal import NeuralState, SpatiotemporalNeuralEncoder
from neurolang.wetware.mea import MEAFrame, VirtualMEA
from neurolang.wetware.organoid import OrganoidChip


class NeuroRuntimeError(RuntimeError):
    """Raised when a NeuroLang program encounters an invalid runtime operation."""


@dataclass
class EmittedEvent:
    """Structured event emitted by a NeuroLang program toward a host Silicon Agent / Local LLM."""

    time_ms: float
    name: str
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionTrace:
    """Complete telemetry and event trace from running a NeuroLang program."""

    chip_name: str
    duration_ms: float
    total_steps: int
    initial_exc_weight: float
    final_exc_weight: float
    total_spikes: int
    total_energy_nj: float
    events: List[EmittedEvent] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    # Downsampled time series (every 10ms) for inspection & visualization
    timeline: List[Dict[str, Any]] = field(default_factory=list)


class NeuroVM:
    """Closed-loop reactive VM connecting NeuroLang programs to the simulated organoid chip."""

    def __init__(
        self,
        program: Program,
        seed: int = 42,
        on_event: Optional[Callable[[EmittedEvent], None]] = None,
    ) -> None:
        self.program = program
        self.on_event = on_event

        cfg = program.chip.settings if program.chip else {}
        self.chip_name = program.chip.name if program.chip else "default_organoid"
        num_neurons = int(cfg.get("neurons", 120))
        num_channels = int(cfg.get("mea_channels", 16))
        dt_ms = float(cfg.get("dt", 1.0))
        window_ms = float(cfg.get("window", 40.0))
        plasticity = str(cfg.get("plasticity", "r_stdp"))

        self.organoid = OrganoidChip(
            num_neurons=num_neurons,
            dt_ms=dt_ms,
            plasticity=plasticity,
            seed=seed,
        )
        self.mea = VirtualMEA(self.organoid, num_channels=num_channels)
        for reg in program.regions:
            self.mea.register_region(reg.name, reg.channels)

        self.encoder = SpatiotemporalNeuralEncoder(window_ms=window_ms, dt_ms=dt_ms)

        self._handler_last_fired: List[float] = [-1e9] * len(program.handlers)
        self._fired_injections: set[int] = set()
        self.events: List[EmittedEvent] = []
        self.logs: List[str] = []
        self.latest_state: Optional[NeuralState] = None

    @classmethod
    def from_source(
        cls,
        source: str,
        seed: int = 42,
        on_event: Optional[Callable[[EmittedEvent], None]] = None,
    ) -> "NeuroVM":
        return cls(parse_source(source), seed=seed, on_event=on_event)

    def _eval_expr(
        self,
        expr: Expr,
        state: NeuralState,
        signals: Dict[str, Any],
    ) -> Any:
        if isinstance(expr, NumberLiteral):
            if expr.unit == "s":
                return expr.value * 1000.0
            return expr.value
        if isinstance(expr, StringLiteral):
            return expr.value
        if isinstance(expr, BoolLiteral):
            return expr.value
        if isinstance(expr, Identifier):
            if expr.name in signals:
                return signals[expr.name]
            # Region or semantic state names passed as bare identifiers
            return expr.name
        if isinstance(expr, UnaryOp):
            v = self._eval_expr(expr.operand, state, signals)
            if expr.op == "not":
                return not bool(v)
            if expr.op == "-":
                return -float(v)
            if expr.op == "+":
                return +float(v)
            raise NeuroRuntimeError(f"Unknown unary op '{expr.op}'")
        if isinstance(expr, BinaryOp):
            if expr.op == "and":
                return bool(self._eval_expr(expr.left, state, signals)) and bool(
                    self._eval_expr(expr.right, state, signals)
                )
            if expr.op == "or":
                return bool(self._eval_expr(expr.left, state, signals)) or bool(
                    self._eval_expr(expr.right, state, signals)
                )
            lv = self._eval_expr(expr.left, state, signals)
            rv = self._eval_expr(expr.right, state, signals)
            if expr.op == "==":
                return lv == rv
            if expr.op == "!=":
                return lv != rv
            if expr.op == "<":
                return float(lv) < float(rv)
            if expr.op == "<=":
                return float(lv) <= float(rv)
            if expr.op == ">":
                return float(lv) > float(rv)
            if expr.op == ">=":
                return float(lv) >= float(rv)
            if expr.op == "+":
                return float(lv) + float(rv)
            if expr.op == "-":
                return float(lv) - float(rv)
            if expr.op == "*":
                return float(lv) * float(rv)
            if expr.op == "/":
                denom = float(rv)
                return float(lv) / denom if abs(denom) > 1e-9 else 0.0
            raise NeuroRuntimeError(f"Unknown binary op '{expr.op}'")
        if isinstance(expr, CallExpr):
            return self._eval_builtin_call(expr, state, signals)
        raise NeuroRuntimeError(f"Unsupported expression node: {type(expr).__name__}")

    def _eval_builtin_call(
        self,
        call: CallExpr,
        state: NeuralState,
        signals: Dict[str, Any],
    ) -> Any:
        fn = call.callee
        args = [self._eval_expr(a, state, signals) for a in call.args]

        if fn == "state":
            if not args:
                raise NeuroRuntimeError("state(...) requires a semantic primitive name")
            key = str(args[0]).upper()
            return state.semantic_states.get(key, 0.0)
        if fn in ("rate", "firing_rate", "spike_rate"):
            reg = str(args[0]) if args else "all"
            return state.region_firing_rate.get(reg, 0.0)
        if fn in ("sync", "synchrony", "coherence"):
            reg = str(args[0]) if args else "all"
            return state.region_synchrony.get(reg, 0.0)
        if fn == "gamma":
            reg = str(args[0]) if args else "all"
            return state.region_gamma.get(reg, 0.0)
        if fn == "theta":
            reg = str(args[0]) if args else "all"
            return state.region_theta.get(reg, 0.0)
        if fn == "entropy":
            reg = str(args[0]) if args else "all"
            return state.region_entropy.get(reg, 0.0)
        if fn == "dopamine":
            return state.dopamine
        if fn == "time":
            return state.time_ms
        if fn == "pred_error":
            return state.prediction_error

        raise NeuroRuntimeError(f"Unknown NeuroLang primitive function '{fn}()'")

    def _exec_stmts(self, stmts: List[Stmt], state: NeuralState, signals: Dict[str, Any]) -> None:
        for stmt in stmts:
            if isinstance(stmt, IfStmt):
                if bool(self._eval_expr(stmt.condition, state, signals)):
                    self._exec_stmts(stmt.then_body, state, signals)
                else:
                    self._exec_stmts(stmt.else_body, state, signals)
            elif isinstance(stmt, ActionStmt):
                self._exec_action(stmt, state, signals)

    def _exec_action(self, stmt: ActionStmt, state: NeuralState, signals: Dict[str, Any]) -> None:
        args = [self._eval_expr(a, state, signals) for a in stmt.args]
        kwargs = {k: self._eval_expr(v, state, signals) for k, v in stmt.kwargs.items()}
        name = stmt.name

        if name == "emit":
            if not args:
                raise NeuroRuntimeError(f"emit() requires an event name (line {stmt.line})")
            evt = EmittedEvent(time_ms=state.time_ms, name=str(args[0]), payload=kwargs)
            self.events.append(evt)
            if self.on_event:
                self.on_event(evt)

        elif name == "route":
            target = str(kwargs.get("target", args[0] if args else "local_llm"))
            payload = {"target": target, **{k: v for k, v in kwargs.items() if k != "target"}}
            evt = EmittedEvent(time_ms=state.time_ms, name="LLM_ROUTE", payload=payload)
            self.events.append(evt)
            if self.on_event:
                self.on_event(evt)

        elif name == "stim":
            if not args:
                raise NeuroRuntimeError(f"stim() requires a target region (line {stmt.line})")
            region_name = str(args[0])
            channels = self.mea.regions.get(region_name)
            if channels is None:
                raise NeuroRuntimeError(f"Unknown MEA region '{region_name}' (line {stmt.line})")
            amp = float(kwargs.get("amp", kwargs.get("amplitude", 12.0)))
            dur = float(kwargs.get("duration", kwargs.get("ms", 10.0)))
            pattern = str(kwargs.get("pattern", "biphasic"))
            self.mea.schedule_stimulation(channels, amp, dur, pattern=pattern)

        elif name == "reward":
            if not args:
                raise NeuroRuntimeError(f"reward() requires a scalar value (line {stmt.line})")
            self.organoid.inject_dopamine(float(args[0]))

        elif name == "modulate":
            if "inhibition" in kwargs:
                self.organoid.set_inhibition_gain(float(kwargs["inhibition"]))
            if "plasticity" in kwargs:
                self.organoid.set_plasticity_gain(float(kwargs["plasticity"]))

        elif name == "log":
            msg = str(args[0]) if args else ""
            if kwargs:
                kv = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in kwargs.items())
                msg = f"{msg} ({kv})" if msg else kv
            self.logs.append(f"[{state.time_ms:6.1f}ms] {msg}")

        else:
            raise NeuroRuntimeError(f"Unknown NeuroLang action '{name}()' at line {stmt.line}")

    def step(self) -> tuple[MEAFrame, NeuralState]:
        """Advance the organoid + MEA + encoder + NeuroLang reactive loop by 1 timestep."""
        frame = self.mea.step()
        self.encoder.push(frame)
        state = self.encoder.encode_latest(self.mea.regions)
        self.latest_state = state

        # Evaluate derived signals in declaration order
        signals: Dict[str, Any] = {}
        for sig in self.program.signals:
            signals[sig.name] = self._eval_expr(sig.expr, state, signals)

        # Trigger scheduled stimulus injections
        for idx, inj in enumerate(self.program.injections):
            if idx not in self._fired_injections and state.time_ms >= inj.at_ms:
                self._fired_injections.add(idx)
                self._exec_stmts(inj.body, state, signals)

        # Wait until one full sliding window has accumulated before evaluating reactive rules
        if self.organoid.step_idx >= self.encoder.max_frames:
            for idx, handler in enumerate(self.program.handlers):
                if state.time_ms - self._handler_last_fired[idx] < handler.cooldown_ms:
                    continue
                if bool(self._eval_expr(handler.condition, state, signals)):
                    self._handler_last_fired[idx] = state.time_ms
                    self._exec_stmts(handler.body, state, signals)

        return frame, state

    def run(self, duration_ms: float = 500.0, sample_every_ms: float = 10.0) -> ExecutionTrace:
        """Run the closed-loop organoid-language simulation for `duration_ms` milliseconds."""
        init_w = self.organoid.mean_excitatory_weight()
        total_steps = max(1, int(round(duration_ms / self.organoid.dt_ms)))
        sample_every = max(1, int(round(sample_every_ms / self.organoid.dt_ms)))
        timeline: List[Dict[str, Any]] = []

        for step_i in range(total_steps):
            _, state = self.step()
            if step_i % sample_every == 0:
                timeline.append(
                    {
                        "time_ms": round(state.time_ms, 1),
                        "states": dict(state.semantic_states),
                        "rates": {k: round(v, 1) for k, v in state.region_firing_rate.items()},
                        "sync": {k: round(v, 3) for k, v in state.region_synchrony.items()},
                        "dopamine": round(state.dopamine, 3),
                        "mean_exc_weight": round(self.organoid.mean_excitatory_weight(), 4),
                    }
                )

        return ExecutionTrace(
            chip_name=self.chip_name,
            duration_ms=duration_ms,
            total_steps=total_steps,
            initial_exc_weight=init_w,
            final_exc_weight=self.organoid.mean_excitatory_weight(),
            total_spikes=self.organoid.total_spikes,
            total_energy_nj=self.organoid.total_energy_nj,
            events=list(self.events),
            logs=list(self.logs),
            timeline=timeline,
        )
