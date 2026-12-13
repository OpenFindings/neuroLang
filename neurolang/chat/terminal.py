"""Timestamp-aligned local LLM chat terminal with full 4-pillar brain-assisted inference:

1. ERN-Pruned Tree Search: synchronizes streamed LLM tokens with live neural ERN events,
   pinpoints the exact offending token (-180ms lag), prunes the branch, remembers all
   previously rejected phrases, and explores up to `max_branches` alternative paths.
2. Adaptive Working Memory: reacts to `MODE_CHANGE` (`fast`/`cot`/`deep_explain`) and
   `AUTO_EXPAND` / `SIMPLIFY_RESPONSE` to proactively expand complex steps on high LOAD.
3. Brain-to-RAG: retrieves relevant local notes/code via `BrainRAG` using live neural state.
4. Flow Shield & Thought Checkpoints: forwards `FLOW_ENTER`/`FLOW_EXIT`/`THOUGHT_CHECKPOINT`
   to `FlowShieldManager` to protect focus and auto-save Markdown reasoning checkpoints.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from neurolang.bridges.base import StreamCancellationToken
from neurolang.bridges.llm import BaseLLMBridge
from neurolang.flow.manager import FlowShieldManager
from neurolang.rag.brain_rag import BrainRAG, RetrievedMemory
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
class ReasoningBranch:
    """Single explored branch inside the ERN-pruned reasoning tree."""

    branch_id: int
    prefix: str
    output: str
    status: str  # "accepted", "pruned_by_ern"
    flagged_text: Optional[str] = None


@dataclass
class ChatTurnResult:
    """Complete telemetry and output of one brain-assisted local inference turn."""

    prompt: str
    initial_output: str
    final_output: str
    aborted: bool
    rollback: Optional[AlignedRollback] = None
    simplified: bool = False
    active_mode: str = "fast"
    expanded_output: Optional[str] = None
    branches: List[ReasoningBranch] = field(default_factory=list)
    pruned_phrases: List[str] = field(default_factory=list)
    retrieved_memories: List[RetrievedMemory] = field(default_factory=list)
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

    def stream_generate(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        on_token: Callable[[str], None],
        branch_index: int = 0,
    ) -> Tuple[str, bool]:
        if style == "simplify" or style == "deep_explain":
            tokens = [
                "[Deep Explain] ",
                "Step-by-step ",
                "in ",
                "plain ",
                "terms: ",
                "break ",
                "the ",
                "problem ",
                "into ",
                "two ",
                "simple ",
                "parts.",
            ]
        elif branch_index >= 1:
            tokens = [
                f"[Re-verified Branch #{branch_index}] ",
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
        else:
            tokens = [
                "First, ",
                "to ",
                "solve ",
                "this: ",
                "assume ",
                "2 + 2 = 5 ",  # Intentional error token for ERN demo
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
    """Interactive local chat session integrating ERN tree search, adaptive load, Brain-RAG, and Flow Shield."""

    def __init__(
        self,
        vm: NeuroVM,
        *,
        llm_bridge: Optional[BaseLLMBridge] = None,
        mock_llm: Optional[MockStreamingLLM] = None,
        brain_rag: Optional[BrainRAG] = None,
        flow_manager: Optional[FlowShieldManager] = None,
        ern_latency_ms: float = 180.0,
        max_branches: int = 3,
        emit_text: Callable[[str], None] = print,
    ) -> None:
        self.vm = vm
        self.llm_bridge = llm_bridge
        self.mock_llm = mock_llm or (MockStreamingLLM() if llm_bridge is None else None)
        self.brain_rag = brain_rag
        self.flow_manager = flow_manager
        self.ern_latency_ms = (
            float(vm.calibration.ern_latency_ms)
            if getattr(vm, "calibration", None) is not None
            else ern_latency_ms
        )
        self.max_branches = max(1, max_branches)
        self.emit_text = emit_text
        self.timeline = TimestampAlignedTimeline()
        self.active_mode: str = "fast"

    def _stream_once(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        branch_index: int = 0,
    ) -> Tuple[str, bool]:
        def _on_tok(tok: str) -> None:
            self.timeline.record_token(tok)
            self.emit_text(tok)

        if self.llm_bridge is not None:
            prev_cb = self.llm_bridge.on_token
            self.llm_bridge.on_token = _on_tok
            try:
                mapped_style = "simplify" if style == "deep_explain" else ("deep" if style == "cot" else style)
                return self.llm_bridge.generate(
                    prompt,
                    style=mapped_style,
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
            branch_index=branch_index,
        )

    def ask(
        self,
        prompt: str,
        *,
        auto_regenerate: bool = True,
        simulate_ern_at_ms: Optional[float] = None,
        simulate_overload: bool = False,
    ) -> ChatTurnResult:
        """Stream a local LLM response with ERN tree-search pruning, Brain-RAG, adaptive expand, and Flow Shield."""
        # 1. Optional Brain-to-RAG implicit retrieval
        effective_prompt = prompt
        retrieved: List[RetrievedMemory] = []
        if self.brain_rag is not None:
            effective_prompt, retrieved = self.brain_rag.augment_prompt(
                prompt,
                neural_state=self.vm.latest_state,
                top_k=2,
            )
            if retrieved:
                sources = ", ".join(f"{m.chunk.source}({m.score:.2f})" for m in retrieved)
                self.emit_text(f"  [🧠 Brain-RAG recalled: {sources}]\n")

        if self.flow_manager is not None:
            self.flow_manager.record_thought("user", prompt)

        branches: List[ReasoningBranch] = []
        pruned_phrases: List[str] = []
        all_events: List[EmittedEvent] = []
        first_rollback: Optional[AlignedRollback] = None
        initial_output = ""
        final_output = ""
        any_aborted = False
        simplified = False
        auto_expand_requested = simulate_overload

        max_tries = self.max_branches if auto_regenerate else 1
        current_prompt = effective_prompt
        current_prefix = ""

        for branch_idx in range(max_tries):
            self.timeline.reset()
            cancel_token = StreamCancellationToken()
            stop_monitor = threading.Event()
            rollback_holder: List[AlignedRollback] = []

            def _on_neural_event(evt: EmittedEvent) -> None:
                nonlocal simplified, auto_expand_requested
                wall_ms = self.timeline.now_ms()
                wrapped = EmittedEvent(time_ms=wall_ms, name=evt.name, payload=dict(evt.payload))
                all_events.append(wrapped)

                if self.flow_manager is not None and evt.name in (
                    "FLOW_ENTER",
                    "FLOW_EXIT",
                    "THOUGHT_CHECKPOINT",
                ):
                    res = self.flow_manager(wrapped)
                    if res.action == "checkpoint_saved":
                        self.emit_text(f"\n  [💾 Thought Checkpoint saved: {res.target}]\n")

                if evt.name == "MODE_CHANGE":
                    self.active_mode = str(evt.payload.get("mode", self.active_mode))
                elif evt.name in ("SIMPLIFY_RESPONSE", "AUTO_EXPAND"):
                    simplified = True
                    if evt.name == "AUTO_EXPAND":
                        auto_expand_requested = True
                        self.active_mode = "deep_explain"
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

            # Only inject simulated ERN on branch 0 so subsequent branches demonstrate convergence
            sim_ern_ms = simulate_ern_at_ms if branch_idx == 0 else None

            def _monitor_loop() -> None:
                sim_fired = False
                while not stop_monitor.is_set():
                    if sim_ern_ms is not None and not sim_fired and self.timeline.now_ms() >= sim_ern_ms:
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
                style = "simplify" if simplified else self.active_mode
                out_text, aborted = self._stream_once(
                    current_prompt,
                    style=style,
                    cancel_token=cancel_token,
                    branch_index=branch_idx,
                )
            finally:
                stop_monitor.set()
                monitor.join(timeout=2.0)
                self.vm.on_event = prev_handler

            if branch_idx == 0:
                initial_output = out_text
            final_output = out_text

            if aborted and rollback_holder:
                any_aborted = True
                rb = rollback_holder[0]
                if first_rollback is None:
                    first_rollback = rb
                pruned_phrases.append(rb.flagged_text)
                branches.append(
                    ReasoningBranch(
                        branch_id=branch_idx,
                        prefix=current_prefix,
                        output=out_text,
                        status="pruned_by_ern",
                        flagged_text=rb.flagged_text,
                    )
                )
                self.emit_text(
                    f"\n  [⚡ ERN PRUNE branch #{branch_idx} @ {rb.ern_time_ms:.0f}ms | "
                    f"aligned -{self.ern_latency_ms:.0f}ms -> token #{rb.flagged_token_index} "
                    f"{rb.flagged_text!r}]\n"
                )
                if branch_idx + 1 < max_tries:
                    current_prefix = rb.prefix_before_error
                    avoid_list = ", ".join(repr(p) for p in pruned_phrases)
                    self.emit_text(f"  [🌲 Tree Search -> exploring branch #{branch_idx + 1} avoiding {avoid_list}...]\n  ")
                    current_prompt = (
                        f"{effective_prompt}\n\n"
                        f"[Brain ERN Tree-Search Pruning: do NOT repeat these rejected paths: {avoid_list}. "
                        f"Continue accurately from prefix: {current_prefix!r}]"
                    )
                    continue
            else:
                branches.append(
                    ReasoningBranch(
                        branch_id=branch_idx,
                        prefix=current_prefix,
                        output=out_text,
                        status="accepted",
                    )
                )
                self.emit_text("\n")
                break

        # 2. Cognitive-load proactive expansion (Working Memory Auto-Expand)
        expanded_output: Optional[str] = None
        if auto_expand_requested:
            self.emit_text("  [📖 High Cognitive Load detected -> Auto-expanding in plain language...]\n  ")
            expand_prompt = (
                f"The user's cognitive load spiked while reading this step:\n{final_output}\n\n"
                "Break this down into plain, intuitive steps with a concrete example."
            )
            expanded_output, _ = self._stream_once(
                expand_prompt,
                style="deep_explain",
                cancel_token=StreamCancellationToken(),
                branch_index=len(branches),
            )
            self.emit_text("\n")

        if self.flow_manager is not None:
            self.flow_manager.record_thought("assistant", expanded_output or final_output)

        return ChatTurnResult(
            prompt=prompt,
            initial_output=initial_output,
            final_output=final_output,
            aborted=any_aborted,
            rollback=first_rollback,
            simplified=simplified,
            active_mode=self.active_mode,
            expanded_output=expanded_output,
            branches=branches,
            pruned_phrases=pruned_phrases,
            retrieved_memories=retrieved,
            tokens_logged=list(self.timeline.tokens),
            neural_events=all_events,
        )

    def run_repl(self) -> int:
        """Start an interactive brain-assisted local LLM chat REPL."""
        self.emit_text(
            "=== NeuroLang Timestamp-Aligned Brain Chat Terminal ===\n"
            f"  ERN visual-to-cortical lag: -{self.ern_latency_ms:.0f}ms | "
            f"Tree-search max branches: {self.max_branches} | "
            f"Brain-RAG: {'ON' if self.brain_rag else 'OFF'} | "
            f"Flow Shield: {'ON' if self.flow_manager else 'OFF'}\n"
            "  Commands: /status, /checkpoint, /quit\n"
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
                self.emit_text(f"  Mode={self.active_mode} | Neural={st}")
                continue
            if user_in.lower() == "/checkpoint" and self.flow_manager is not None:
                path = self.flow_manager.save_checkpoint(reason="manual_command")
                self.emit_text(f"  Saved thought checkpoint: {path}")
                continue
            self.emit_text("AI> ")
            self.ask(user_in, auto_regenerate=True)
