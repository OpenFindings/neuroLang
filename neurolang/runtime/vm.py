"""Reactive closed-loop virtual machine executing NeuroLang programs on a simulated OrganoidChip."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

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
    # Final state of each declared `mode` finite-state machine
    mode_states: Dict[str, str] = field(default_factory=dict)


class NeuroVM:
    """Closed-loop reactive VM connecting NeuroLang programs to the simulated organoid chip."""

    def __init__(
        self,
        program: Program,
        seed: int = 42,
        on_event: Optional[Callable[[EmittedEvent], None]] = None,
        source: Optional[Any] = None,
        calibration: Optional[Any] = None,
        ubm_adapter: Optional[Any] = None,
    ) -> None:
        self.program = program
        self.on_event = on_event
        self.calibration = calibration

        cfg = program.chip.settings if program.chip else {}
        self.chip_name = program.chip.name if program.chip else "default_organoid"
        num_neurons = int(cfg.get("neurons", 120))
        num_channels = int(cfg.get("mea_channels", 16))
        dt_ms = float(cfg.get("dt", 1.0))
        window_ms = float(cfg.get("window", 40.0))
        plasticity = str(cfg.get("plasticity", "r_stdp"))

        if source is None:
            self.organoid: Optional[OrganoidChip] = OrganoidChip(
                num_neurons=num_neurons,
                dt_ms=dt_ms,
                plasticity=plasticity,
                seed=seed,
            )
            self.mea: Any = VirtualMEA(self.organoid, num_channels=num_channels)
            self.source: Any = self.mea
            self.dt_ms: float = dt_ms
        else:
            self.organoid = None
            self.source = source
            self.mea = source
            self.dt_ms = float(getattr(source, "dt_ms", dt_ms))

        for reg in program.regions:
            self.source.register_region(reg.name, reg.channels)

        active_ubm = ubm_adapter
        if (
            active_ubm is None
            and calibration is not None
            and getattr(calibration, "encoder_type", "dsp") == "ubm"
        ):
            from neurolang.encoder.spatiotemporal import UniversalBrainAdapter

            active_ubm = UniversalBrainAdapter(
                checkpoint=getattr(calibration, "encoder_checkpoint", None)
                or "facebook/universal-brain-tiny",
                device_modality=getattr(calibration, "device_modality", "eeg"),
            )

        self.encoder = SpatiotemporalNeuralEncoder(
            window_ms=window_ms,
            dt_ms=self.dt_ms,
            calibration=calibration,
            ubm_adapter=active_ubm,
        )
        self._step_count: int = 0
        self._external_spikes: int = 0

        self._handler_last_fired: List[float] = [-1e9] * len(program.handlers)
        self._fired_injections: set[int] = set()
        # Temporal operators (issue #4): history keyed by call-site node id.
        # The AST is owned by this VM for its lifetime, so ids stay stable.
        self._avg_history: Dict[int, Deque[Tuple[float, float]]] = {}
        self._avg_last: Dict[int, Tuple[float, float]] = {}  # id -> (time_ms, result)
        self._edge_prev: Dict[int, bool] = {}
        self._edge_last: Dict[int, Tuple[float, bool]] = {}
        # Finite-state machines: current state name per declared `mode` block.
        self._mode_current: Dict[str, str] = {m.name: m.initial for m in program.modes}
        self._mode_since_ms: Dict[str, float] = {m.name: 0.0 for m in program.modes}
        self.events: List[EmittedEvent] = []
        self.logs: List[str] = []
        self.latest_state: Optional[NeuralState] = None

    @classmethod
    def from_source(
        cls,
        source: str,
        seed: int = 42,
        on_event: Optional[Callable[[EmittedEvent], None]] = None,
        signal_source: Optional[Any] = None,
        calibration: Optional[Any] = None,
        ubm_adapter: Optional[Any] = None,
    ) -> "NeuroVM":
        return cls(
            parse_source(source),
            seed=seed,
            on_event=on_event,
            source=signal_source,
            calibration=calibration,
            ubm_adapter=ubm_adapter,
        )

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

    # --- Temporal aggregation operators (issue #4) ---
    #
    # Each call site keeps its own history, so two textual `avg(...)` calls
    # accumulate independently. Re-evaluating the same node within one tick
    # (e.g. a signal referenced by a handler and a mode transition) returns
    # the cached result for that timestamp instead of double-sampling.

    def _eval_avg(
        self,
        call: CallExpr,
        state: NeuralState,
        signals: Dict[str, Any],
    ) -> float:
        if len(call.args) < 1 or len(call.args) > 2 or (
            len(call.args) == 2 and "window" in call.kwargs
        ):
            raise NeuroRuntimeError("avg(expr, window) requires one expression and an optional window")
        unknown = set(call.kwargs) - {"window"}
        if unknown:
            raise NeuroRuntimeError(f"avg() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        key = id(call)
        now = state.time_ms
        if self._avg_last.get(key, (None, 0.0))[0] == now:
            return self._avg_last[key][1]
        raw = self._eval_expr(call.args[0], state, signals)
        try:
            value = float(raw)  # bool -> 1.0/0.0 is intentional
        except (TypeError, ValueError) as exc:
            raise NeuroRuntimeError(f"avg() needs a numeric expression, got {raw!r}") from exc
        if len(call.args) == 2:
            window_ms = float(self._eval_expr(call.args[1], state, signals))
        elif "window" in call.kwargs:
            window_ms = float(self._eval_expr(call.kwargs["window"], state, signals))
        else:
            window_ms = 100.0
        if not (window_ms > 0):
            raise NeuroRuntimeError(f"avg() window must be positive, got {window_ms}")
        history = self._avg_history.setdefault(key, deque())
        history.append((now, value))
        cutoff = now - window_ms
        while history and history[0][0] < cutoff:
            history.popleft()
        result = sum(v for _, v in history) / len(history)
        self._avg_last[key] = (now, result)
        return result

    def _eval_edge(
        self,
        call: CallExpr,
        state: NeuralState,
        signals: Dict[str, Any],
        *,
        rising: bool,
    ) -> bool:
        name = "rising_edge" if rising else "falling_edge"
        if len(call.args) != 1 or call.kwargs:
            raise NeuroRuntimeError(f"{name}(expr) requires exactly one boolean expression")
        key = id(call)
        now = state.time_ms
        if self._edge_last.get(key, (None, False))[0] == now:
            return self._edge_last[key][1]
        current = bool(self._eval_expr(call.args[0], state, signals))
        previous = self._edge_prev.get(key, False)
        result = (current and not previous) if rising else ((not current) and previous)
        self._edge_prev[key] = current
        self._edge_last[key] = (now, result)
        return result

    def mode_state(self, name: str) -> str:
        """Return the current state name of the declared `mode` machine `name`."""
        if name not in self._mode_current:
            known = ", ".join(sorted(self._mode_current)) or "(none declared)"
            raise NeuroRuntimeError(f"Unknown mode '{name}'; declared modes: {known}")
        return self._mode_current[name]

    def _advance_modes(self, state: NeuralState, signals: Dict[str, Any]) -> None:
        """Evaluate one FSM step per mode: first matching transition wins.

        When a transition fires its block runs and the new state's body is
        deferred to the next tick; otherwise the current state's body runs.
        """
        for mode in self.program.modes:
            current_name = self._mode_current[mode.name]
            current = mode.state_named(current_name)
            if current is None:  # parser validates; defensive only
                raise NeuroRuntimeError(f"mode '{mode.name}' entered undeclared state '{current_name}'")
            fired = False
            for transition in current.transitions:
                if bool(self._eval_expr(transition.condition, state, signals)):
                    self._mode_current[mode.name] = transition.target
                    self._mode_since_ms[mode.name] = state.time_ms
                    self._exec_stmts(transition.body, state, signals)
                    fired = True
                    break
            if not fired:
                self._exec_stmts(current.body, state, signals)

    def _eval_builtin_call(
        self,
        call: CallExpr,
        state: NeuralState,
        signals: Dict[str, Any],
    ) -> Any:
        fn = call.callee
        if fn == "avg":
            return self._eval_avg(call, state, signals)
        if fn == "rising_edge":
            return self._eval_edge(call, state, signals, rising=True)
        if fn == "falling_edge":
            return self._eval_edge(call, state, signals, rising=False)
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
        if fn == "mode":
            if len(args) != 1 or call.kwargs:
                raise NeuroRuntimeError("mode(name) requires exactly one mode name")
            return self.mode_state(str(args[0]))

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
            if self.organoid is not None:
                self.organoid.inject_dopamine(float(args[0]))

        elif name == "modulate":
            if self.organoid is not None:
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
        """Advance the signal source + encoder + NeuroLang reactive loop by 1 timestep."""
        frame = self.source.step()
        self._step_count += 1
        if self.organoid is None:
            self._external_spikes += sum(frame.channel_spikes)
        self.encoder.push(frame)
        state = self.encoder.encode_latest(self.source.regions)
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

        # Advance declarative FSMs every tick (temporal history therefore
        # starts at t=0, unlike `on` handlers which wait for a full window).
        self._advance_modes(state, signals)

        # Wait until one full sliding window has accumulated before evaluating reactive rules
        if self._step_count >= self.encoder.max_frames:
            for idx, handler in enumerate(self.program.handlers):
                if state.time_ms - self._handler_last_fired[idx] < handler.cooldown_ms:
                    continue
                if bool(self._eval_expr(handler.condition, state, signals)):
                    self._handler_last_fired[idx] = state.time_ms
                    self._exec_stmts(handler.body, state, signals)

        return frame, state

    def run(self, duration_ms: float = 500.0, sample_every_ms: float = 10.0) -> ExecutionTrace:
        """Run the closed-loop organoid or live BCI execution for `duration_ms` milliseconds."""
        init_w = self.organoid.mean_excitatory_weight() if self.organoid is not None else 0.0
        total_steps = max(1, int(round(duration_ms / self.dt_ms)))
        sample_every = max(1, int(round(sample_every_ms / self.dt_ms)))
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
                        "mean_exc_weight": round(
                            self.organoid.mean_excitatory_weight() if self.organoid is not None else 0.0,
                            4,
                        ),
                        "modes": dict(self._mode_current),
                    }
                )

        return ExecutionTrace(
            chip_name=self.chip_name,
            duration_ms=duration_ms,
            total_steps=total_steps,
            initial_exc_weight=init_w,
            final_exc_weight=(
                self.organoid.mean_excitatory_weight() if self.organoid is not None else 0.0
            ),
            total_spikes=(
                self.organoid.total_spikes if self.organoid is not None else self._external_spikes
            ),
            total_energy_nj=(
                self.organoid.total_energy_nj if self.organoid is not None else 0.0
            ),
            events=list(self.events),
            logs=list(self.logs),
            timeline=timeline,
            mode_states=dict(self._mode_current),
        )
