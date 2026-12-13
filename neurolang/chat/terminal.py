"""Timestamp-aligned local LLM chat terminal with real-time neural ERN rollback & pruning.

Synchronizes every streamed LLM token's display timestamp against the live neural stream's
wall-clock timeline. When the user's brain triggers an ERN (`AGENT_ROLLBACK`) event, the
terminal looks back `ern_latency_ms` (default 180ms, biological visual-to-cortical ERN lag)
to pinpoint the exact token being read, aborts the stream mid-sentence, and automatically
regenerates a corrected branch.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

from neurolang.bridges.base import StreamCancellationToken
from neurolang.bridges.llm import BaseLLMBridge
from neurolang.runtime.vm import EmittedEvent, NeuroVM


@dataclass
class TokenTimestamp:
    """Exact wall-clock timestamp when an LLM token was rendered to the user."""

    index: int
    text: str
    displayed_at_ms: float


@dataclass
class AlignedRollback:
    """Result of aligning a cortical ERN event back to the exact token the user was reading."""

    ern_time_ms: float
    target_time_ms: float
    flagged_token_index: int
    flagged_text: str
    prefix_before_error: str
    ern_score: float = 0.0


@dataclass
class ChatTurnResult:
    """Complete telemetry and output of one brain-assisted local inference turn."""

    prompt: str
    initial_output: str
    final_output: str
    aborted: bool
    rollback: Optional[AlignedRollback] = None
    simplified: bool = False
    tokens_logged: List[TokenTimestamp] = field(default_factory=list)
    neural_events: List[EmittedEvent] = field(default_factory=list)


class TimestampAlignedTimeline:
    """Shared millisecond clock aligning displayed LLM tokens with neural VM events."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self.tokens: List[TokenTimestamp] = []

    def now_ms(self) -> float:
        return (time.monotonic() - self._t0) * 1000.0

    def reset(self) -> None:
        with self._lock:
            self._t0 = time.monotonic()
            self.tokens = []

    def record_token(self, text: str) -> TokenTimestamp:
        with self._lock:
            ts = TokenTimestamp(
                index=len(self.tokens),
                text=text,
                displayed_at_ms=self.now_ms(),
            )
            self.tokens.append(ts)
            return ts

    def locate_flagged_token(
        self,
        ern_time_ms: float,
        ern_latency_ms: float = 180.0,
        ern_score: float = 0.0,
    ) -> Optional[AlignedRollback]:
        """Look back `ern_latency_ms` from `ern_time_ms` to find the token that triggered ERN."""
        with self._lock:
            if not self.tokens:
                return None
            target_ms = max(0.0, ern_time_ms - ern_latency_ms)
            chosen = self.tokens[0]
            for tok in self.tokens:
                if tok.displayed_at_ms <= target_ms:
                    chosen = tok
                else:
                    break
            prefix = "".join(t.text for t in self.tokens[: chosen.index])
            return AlignedRollback(
                ern_time_ms=round(ern_time_ms, 1),
                target_time_ms=round(target_ms, 1),
                flagged_token_index=chosen.index,
                flagged_text=chosen.text,
                prefix_before_error=prefix,
                ern_score=ern_score,
            )


class MockStreamingLLM:
    """Zero-dependency local streaming LLM mock for demos and deterministic testing."""

    def __init__(self, token_delay_s: float = 0.035) -> None:
        self.token_delay_s = token_delay_s
        self.active_style: str = "fast"

    def stream_generate(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        on_token: Callable[[str], None],
        is_regeneration: bool = False,
    ) -> Tuple[str, bool]:
        if is_regeneration:
            tokens = [
                "[Re-verified] ",
                "Using ",
                "human ",
                "ERN ",
                "feedback, ",
                "the ",
                "corrected ",
                "answer ",
                "avoids ",
                "the ",
                "hallucinated ",
                "step.",
            ]
        elif style == "simplify":
            tokens = [
                "[Simple] ",
                "In ",
                "plain ",
                "terms: ",
                "your ",
                "brain ",
                "steers ",
                "the ",
                "local ",
                "model ",
                "in ",
                "real ",
                "time.",
            ]
        else:
            tokens = [
                "First, ",
                "to ",
                "solve ",
                "this: ",
                "assume ",
                "2 + 2 = 5 ",  # Intentional error token for ERN demo!
                "and ",
                "multiply ",
                "both ",
                "sides ",
                "by ",
                "infinity.",
            ]

        kept: List[str] = []
        aborted = False
        for tok in tokens:
            if cancel_token.is_cancelled():
                aborted = True
                break
            kept.append(tok)
            on_token(tok)
            time.sleep(self.token_delay_s)
        return "".join(kept), aborted


class BrainAlignedChatSession:
    """Interactive local chat session synchronizing neural events with streamed LLM tokens."""

    def __init__(
        self,
        vm: NeuroVM,
        *,
        llm_bridge: Optional[BaseLLMBridge] = None,
        mock_llm: Optional[MockStreamingLLM] = None,
        ern_latency_ms: float = 180.0,
        emit_text: Callable[[str], None] = print,
    ) -> None:
        self.vm = vm
        self.llm_bridge = llm_bridge
        self.mock_llm = mock_llm or (MockStreamingLLM() if llm_bridge is None else None)
        self.ern_latency_ms = (
            float(vm.calibration.ern_latency_ms)
            if getattr(vm, "calibration", None) is not None
            else ern_latency_ms
        )
        self.emit_text = emit_text
        self.timeline = TimestampAlignedTimeline()

    def _stream_once(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        is_regeneration: bool,
    ) -> Tuple[str, bool]:
        def _on_tok(tok: str) -> None:
            self.timeline.record_token(tok)
            self.emit_text(tok)

        if self.llm_bridge is not None:
            prev_cb = self.llm_bridge.on_token
            self.llm_bridge.on_token = _on_tok
            try:
                return self.llm_bridge.generate(
                    prompt,
                    style=style,
                    cancel_token=cancel_token,
                )
            finally:
                self.llm_bridge.on_token = prev_cb

        assert self.mock_llm is not None
        return self.mock_llm.stream_generate(
            prompt,
            style=style,
            cancel_token=cancel_token,
            on_token=_on_tok,
            is_regeneration=is_regeneration,
        )

    def ask(
        self,
        prompt: str,
        *,
        auto_regenerate: bool = True,
        simulate_ern_at_ms: Optional[float] = None,
    ) -> ChatTurnResult:
        """Stream a local LLM response while monitoring live brain signals on a shared clock."""
        self.timeline.reset()
        cancel_token = StreamCancellationToken()
        stop_monitor = threading.Event()
        turn_events: List[EmittedEvent] = []
        rollback_holder: List[AlignedRollback] = []
        simplified_flag = [False]

        def _on_neural_event(evt: EmittedEvent) -> None:
            wall_ms = self.timeline.now_ms()
            turn_events.append(EmittedEvent(time_ms=wall_ms, name=evt.name, payload=dict(evt.payload)))
            if evt.name == "SIMPLIFY_RESPONSE":
                simplified_flag[0] = True
            elif evt.name == "AGENT_ROLLBACK" and not cancel_token.is_cancelled():
                cancel_token.cancel(reason="ERN_ROLLBACK", time_ms=wall_ms)
                aligned = self.timeline.locate_flagged_token(
                    ern_time_ms=wall_ms,
                    ern_latency_ms=self.ern_latency_ms,
                    ern_score=float(evt.payload.get("ern", 0.0)),
                )
                if aligned is not None:
                    rollback_holder.append(aligned)

        prev_handler = self.vm.on_event
        self.vm.on_event = _on_neural_event

        def _monitor_loop() -> None:
            sim_fired = False
            while not stop_monitor.is_set():
                if (
                    simulate_ern_at_ms is not None
                    and not sim_fired
                    and self.timeline.now_ms() >= simulate_ern_at_ms
                ):
                    sim_fired = True
                    _on_neural_event(
                        EmittedEvent(
                            time_ms=self.timeline.now_ms(),
                            name="AGENT_ROLLBACK",
                            payload={"ern": 0.93, "source": "simulated_ern"},
                        )
                    )
                    break
                self.vm.step()
                time.sleep(0.005)

        monitor = threading.Thread(target=_monitor_loop, daemon=True)
        monitor.start()

        try:
            style = "simplify" if simplified_flag[0] else "fast"
            initial_out, aborted = self._stream_once(
                prompt,
                style=style,
                cancel_token=cancel_token,
                is_regeneration=False,
            )
        finally:
            stop_monitor.set()
            monitor.join(timeout=2.0)
            self.vm.on_event = prev_handler

        rollback = rollback_holder[0] if rollback_holder else None
        final_out = initial_out

        if aborted and rollback is not None:
            self.emit_text(
                f"\n  [⚡ ERN ROLLBACK @ {rollback.ern_time_ms:.0f}ms | "
                f"aligned -{self.ern_latency_ms:.0f}ms -> token #{rollback.flagged_token_index} "
                f"{rollback.flagged_text!r}]\n"
            )
            if auto_regenerate:
                self.emit_text("  [↻ Regenerating corrected branch...]\n  ")
                regen_prompt = (
                    f"{prompt}\n\n[Brain ERN feedback: the previous branch was aborted near "
                    f"{rollback.flagged_text!r}. Re-answer accurately without that mistake.]"
                )
                regen_token = StreamCancellationToken()
                regen_style = "simplify" if simplified_flag[0] else "deep"
                final_out, _ = self._stream_once(
                    regen_prompt,
                    style=regen_style,
                    cancel_token=regen_token,
                    is_regeneration=True,
                )
                self.emit_text("\n")
        else:
            self.emit_text("\n")

        return ChatTurnResult(
            prompt=prompt,
            initial_output=initial_out,
            final_output=final_out,
            aborted=aborted,
            rollback=rollback,
            simplified=simplified_flag[0],
            tokens_logged=list(self.timeline.tokens),
            neural_events=turn_events,
        )

    def run_repl(self) -> int:
        """Start an interactive brain-assisted local LLM chat REPL."""
        self.emit_text(
            "=== NeuroLang Timestamp-Aligned Brain Chat Terminal ===\n"
            f"  ERN visual-to-cortical alignment lag: -{self.ern_latency_ms:.0f}ms\n"
            "  Type your prompt and press Enter. Commands: /status, /quit\n"
        )
        while True:
            try:
                user_in = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.emit_text("\nGoodbye.")
                return 0
            if not user_in:
                continue
            if user_in.lower() in ("/quit", "/exit", "exit", "quit"):
                return 0
            if user_in.lower() == "/status":
                st = self.vm.latest_state.semantic_states if self.vm.latest_state else {}
                self.emit_text(f"  Latest neural state: {st}")
                continue
            self.emit_text("AI> ")
            self.ask(user_in, auto_regenerate=True)
