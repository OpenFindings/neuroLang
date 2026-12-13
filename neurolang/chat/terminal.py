"""Timestamp-aligned local LLM chat terminal with full brain-assisted inference stack:

1. Logprob x ERN Fusion Gate: combines LLM token uncertainty (`1 - exp(logprob)`) with
   cortical ERN amplitude to suppress blink/motion false positives on high-confidence
   tokens while reliably catching low-confidence hallucinations.
2. ERN-Pruned Tree Search + Dual-Model Escalation: pinpoints the offending token (-180ms
   visual-to-cortical lag), prunes the branch, remembers rejected phrases, and optionally
   escalates from a fast local 4B model to a strong local 14B/32B model via `DualModelRouter`.
3. Adaptive Working Memory: reacts to `MODE_CHANGE` (`fast`/`cot`/`deep_explain`) and
   `AUTO_EXPAND` / `SIMPLIFY_RESPONSE` to proactively expand complex steps on high LOAD.
4. Brain-to-RAG & Flow Shield: retrieves local notes via `BrainRAG` and manages focus
   protection + Markdown thought checkpoints via `FlowShieldManager`.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from neurolang.bridges.base import StreamCancellationToken
from neurolang.bridges.llm import BaseLLMBridge
from neurolang.bridges.router import DualModelRouter
from neurolang.chat.keyboard import (
    HARDWARE_UPGRADE_TIP,
    KEYBOARD_HUD_BANNER,
    KeyboardNeuralListener,
    key_to_neural_event,
)
from neurolang.flow.manager import FlowShieldManager
from neurolang.rag.brain_rag import BrainRAG, RetrievedMemory
from neurolang.runtime.vm import EmittedEvent, NeuroVM


@dataclass
class TokenTimestamp:
    """Exact wall-clock timestamp and optional logprob when an LLM token was rendered."""

    index: int
    text: str
    displayed_at_ms: float
    logprob: Optional[float] = None

    @property
    def probability(self) -> Optional[float]:
        if self.logprob is None:
            return None
        return math.exp(min(0.0, self.logprob))

    @property
    def uncertainty(self) -> Optional[float]:
        p = self.probability
        if p is None:
            return None
        return max(0.0, min(1.0, 1.0 - p))


@dataclass
class FusionDecision:
    """Decision from combining cortical ERN score with LLM token uncertainty."""

    should_prune: bool
    fusion_score: float
    ern_score: float
    token_uncertainty: Optional[float]
    token_prob: Optional[float]
    reason: str


class LogprobERNFusion:
    """Joint verifier fusing cortical ERN with token-level LLM uncertainty.

    Formula:
        uncertainty = 1 - exp(logprob)
        fusion_score = ern_score * (base_weight + (1 - base_weight) * uncertainty)

    High-confidence tokens (`prob ~ 0.96`, `uncertainty ~ 0.04`) require an extreme ERN
    or get suppressed (filtering blinks/muscle artifacts), whereas uncertain tokens
    (`prob ~ 0.15`, `uncertainty ~ 0.85`) paired with a moderate-to-high ERN trigger
    immediate pruning. If a backend omits `logprob`, falls back cleanly to raw `ern_score`.
    """

    def __init__(self, threshold: float = 0.42, base_weight: float = 0.25) -> None:
        self.threshold = threshold
        self.base_weight = max(0.0, min(1.0, base_weight))

    def evaluate(self, ern_score: float, logprob: Optional[float]) -> FusionDecision:
        if logprob is None:
            prune = ern_score >= self.threshold
            return FusionDecision(
                should_prune=prune,
                fusion_score=round(ern_score, 4),
                ern_score=round(ern_score, 4),
                token_uncertainty=None,
                token_prob=None,
                reason="raw_ern_no_logprob" if prune else "below_threshold_no_logprob",
            )

        prob = math.exp(min(0.0, logprob))
        uncertainty = max(0.0, min(1.0, 1.0 - prob))
        fusion_score = ern_score * (self.base_weight + (1.0 - self.base_weight) * uncertainty)
        prune = fusion_score >= self.threshold
        return FusionDecision(
            should_prune=prune,
            fusion_score=round(fusion_score, 4),
            ern_score=round(ern_score, 4),
            token_uncertainty=round(uncertainty, 4),
            token_prob=round(prob, 4),
            reason="fused_ern_low_confidence" if prune else "suppressed_high_confidence_artifact",
        )


@dataclass
class AlignedRollback:
    """Result of aligning a cortical ERN event back to the exact token the user was reading."""

    ern_time_ms: float
    target_time_ms: float
    flagged_token_index: int
    flagged_text: str
    prefix_before_error: str
    ern_score: float = 0.0
    token_logprob: Optional[float] = None
    fusion_score: Optional[float] = None


@dataclass
class ReasoningBranch:
    """Single explored branch inside the ERN-pruned reasoning tree."""

    branch_id: int
    prefix: str
    output: str
    status: str  # "accepted", "pruned_by_ern"
    tier: str = "fast"
    model: str = "mock"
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
    suppressed_false_positives: int = 0
    escalated_to_strong: bool = False
    final_tier: str = "fast"
    keyboard_triggers_used: int = 0
    branches: List[ReasoningBranch] = field(default_factory=list)
    pruned_phrases: List[str] = field(default_factory=list)
    retrieved_memories: List[RetrievedMemory] = field(default_factory=list)
    tokens_logged: List[TokenTimestamp] = field(default_factory=list)
    neural_events: List[EmittedEvent] = field(default_factory=list)


class TimestampAlignedTimeline:
    """Shared millisecond clock aligning displayed LLM tokens (and logprobs) with neural VM events."""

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

    def record_token(self, text: str, logprob: Optional[float] = None) -> TokenTimestamp:
        with self._lock:
            ts = TokenTimestamp(
                index=len(self.tokens),
                text=text,
                displayed_at_ms=self.now_ms(),
                logprob=logprob,
            )
            self.tokens.append(ts)
            return ts

    def locate_flagged_token(
        self,
        ern_time_ms: float,
        ern_latency_ms: float = 180.0,
        ern_score: float = 0.0,
        prefer_uncertain_window_ms: float = 0.0,
    ) -> Optional[AlignedRollback]:
        """Look back `ern_latency_ms` from `ern_time_ms` to pinpoint the token that triggered ERN.

        When `prefer_uncertain_window_ms > 0`, also inspects tokens within
        `[target_ms - prefer_uncertain_window_ms, ern_time_ms]` and picks the lowest-confidence
        token if its logprob indicates model uncertainty (`prob < 0.5`).
        """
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

            if prefer_uncertain_window_ms > 0.0:
                win_start = max(0.0, target_ms - prefer_uncertain_window_ms)
                candidates = [
                    t
                    for t in self.tokens
                    if win_start <= t.displayed_at_ms <= ern_time_ms and t.logprob is not None
                ]
                if candidates:
                    most_uncertain = min(candidates, key=lambda t: t.logprob if t.logprob is not None else 0.0)
                    if (most_uncertain.probability or 1.0) < 0.5:
                        chosen = most_uncertain

            prefix = "".join(t.text for t in self.tokens[: chosen.index])
            return AlignedRollback(
                ern_time_ms=round(ern_time_ms, 1),
                target_time_ms=round(target_ms, 1),
                flagged_token_index=chosen.index,
                flagged_text=chosen.text,
                prefix_before_error=prefix,
                ern_score=ern_score,
                token_logprob=chosen.logprob,
            )


class MockStreamingLLM:
    """Zero-dependency local streaming LLM mock emitting realistic per-token logprobs."""

    def __init__(self, token_delay_s: float = 0.035) -> None:
        self.token_delay_s = token_delay_s

    def stream_generate(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        on_token: Callable[[str, Optional[float]], None],
        branch_index: int = 0,
        tier: str = "fast",
    ) -> Tuple[str, bool]:
        if style in ("simplify", "deep_explain"):
            token_pairs: List[Tuple[str, float]] = [
                ("[Deep Explain] ", -0.05),
                ("Step-by-step ", -0.04),
                ("in ", -0.02),
                ("plain ", -0.04),
                ("terms: ", -0.03),
                ("break ", -0.05),
                ("the ", -0.02),
                ("problem ", -0.04),
                ("into ", -0.03),
                ("two ", -0.04),
                ("simple ", -0.04),
                ("parts.", -0.03),
            ]
        elif branch_index >= 1:
            tag = "[Strong 14B · Branch #1] " if tier == "strong" else f"[Re-verified Branch #{branch_index}] "
            token_pairs = [
                (tag, -0.03),
                ("Using ", -0.04),
                ("human ", -0.03),
                ("ERN ", -0.04),
                ("feedback, ", -0.03),
                ("the ", -0.02),
                ("corrected ", -0.04),
                ("answer ", -0.03),
                ("avoids ", -0.04),
                ("the ", -0.02),
                ("hallucinated ", -0.05),
                ("step.", -0.03),
            ]
        else:
            # High-confidence opening tokens (-0.03..-0.05, prob ~96%) followed by
            # a low-confidence hallucinated token (-2.1, prob ~12%) for Logprob x ERN demos!
            token_pairs = [
                ("First, ", -0.03),
                ("to ", -0.02),
                ("solve ", -0.04),
                ("this: ", -0.03),
                ("assume ", -0.08),
                ("2 + 2 = 5 ", -2.10),
                ("and ", -0.45),
                ("multiply ", -0.35),
                ("both ", -0.20),
                ("sides ", -0.20),
                ("by ", -0.15),
                ("infinity.", -0.90),
            ]

        kept: List[str] = []
        aborted = False
        for tok, lp in token_pairs:
            if cancel_token.is_cancelled():
                aborted = True
                break
            kept.append(tok)
            on_token(tok, lp)
            time.sleep(self.token_delay_s)
        return "".join(kept), aborted


class BrainAlignedChatSession:
    """Interactive local chat session integrating Logprob x ERN fusion, DualModelRouter, Brain-RAG, and Flow Shield."""

    def __init__(
        self,
        vm: NeuroVM,
        *,
        llm_bridge: Optional[BaseLLMBridge] = None,
        router: Optional[DualModelRouter] = None,
        mock_llm: Optional[MockStreamingLLM] = None,
        fusion_gate: Optional[LogprobERNFusion] = None,
        brain_rag: Optional[BrainRAG] = None,
        flow_manager: Optional[FlowShieldManager] = None,
        keyboard_mode: bool = False,
        key_listener: Optional[KeyboardNeuralListener] = None,
        ern_latency_ms: float = 180.0,
        max_branches: int = 3,
        emit_text: Callable[[str], None] = print,
    ) -> None:
        self.vm = vm
        self.llm_bridge = llm_bridge
        self.router = router
        self.keyboard_mode = keyboard_mode or (key_listener is not None)
        self.key_listener = key_listener
        if mock_llm is not None:
            self.mock_llm: Optional[MockStreamingLLM] = mock_llm
        elif llm_bridge is None and router is None:
            # Give humans comfortable reaction time (~160ms/token) in interactive keyboard mode
            self.mock_llm = MockStreamingLLM(token_delay_s=0.16 if self.keyboard_mode else 0.035)
        else:
            self.mock_llm = None
        self.fusion_gate = fusion_gate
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
        self._shown_hardware_tip: bool = False

    def _stream_once(
        self,
        prompt: str,
        *,
        style: str,
        cancel_token: StreamCancellationToken,
        branch_index: int = 0,
        prunes_in_turn: int = 0,
        high_load: bool = False,
    ) -> Tuple[str, bool, str, str]:
        def _on_tok_meta(tok: str, lp: Optional[float]) -> None:
            self.timeline.record_token(tok, logprob=lp)
            self.emit_text(tok)

        mapped_style = "simplify" if style == "deep_explain" else ("deep" if style == "cot" else style)

        if self.router is not None:
            return self.router.generate(
                prompt,
                style=mapped_style,
                cancel_token=cancel_token,
                prunes_in_turn=prunes_in_turn,
                high_load=high_load,
                on_token_meta=_on_tok_meta,
            )

        if self.llm_bridge is not None:
            prev_tok = self.llm_bridge.on_token
            prev_meta = self.llm_bridge.on_token_meta
            self.llm_bridge.on_token = None
            self.llm_bridge.on_token_meta = _on_tok_meta
            try:
                text, aborted = self.llm_bridge.generate(
                    prompt,
                    style=mapped_style,
                    cancel_token=cancel_token,
                )
                return text, aborted, "fast", self.llm_bridge.default_model
            finally:
                self.llm_bridge.on_token = prev_tok
                self.llm_bridge.on_token_meta = prev_meta

        assert self.mock_llm is not None
        tier = "strong" if (prunes_in_turn >= 1 or high_load) else "fast"
        model_label = "mock-strong-14b" if tier == "strong" else "mock-fast-4b"
        text, aborted = self.mock_llm.stream_generate(
            prompt,
            style=style,
            cancel_token=cancel_token,
            on_token=_on_tok_meta,
            branch_index=branch_index,
            tier=tier,
        )
        return text, aborted, tier, model_label

    def ask(
        self,
        prompt: str,
        *,
        auto_regenerate: bool = True,
        simulate_ern_at_ms: Optional[float] = None,
        simulate_blink_at_ms: Optional[float] = None,
        simulate_overload: bool = False,
    ) -> ChatTurnResult:
        """Stream a local LLM response with Logprob x ERN fusion, tree-search escalation, Brain-RAG, and Flow Shield."""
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
        suppressed_fp = 0
        escalated_to_strong = False
        final_tier = "fast"
        keyboard_triggers_used = 0

        max_tries = self.max_branches if auto_regenerate else 1
        current_prompt = effective_prompt
        current_prefix = ""

        active_listener = (
            (self.key_listener or KeyboardNeuralListener())
            if self.keyboard_mode
            else None
        )

        for branch_idx in range(max_tries):
            self.timeline.reset()
            cancel_token = StreamCancellationToken()
            stop_monitor = threading.Event()
            rollback_holder: List[AlignedRollback] = []

            def _on_neural_event(evt: EmittedEvent) -> None:
                nonlocal simplified, auto_expand_requested, suppressed_fp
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
                    ern_score = float(evt.payload.get("ern", 0.85))
                    aligned = self.timeline.locate_flagged_token(
                        ern_time_ms=wall_ms,
                        ern_latency_ms=self.ern_latency_ms,
                        ern_score=ern_score,
                        prefer_uncertain_window_ms=100.0 if self.fusion_gate is not None else 0.0,
                    )
                    if aligned is None:
                        return

                    # Apply Logprob x ERN Fusion Gate if enabled
                    if self.fusion_gate is not None:
                        decision = self.fusion_gate.evaluate(ern_score, aligned.token_logprob)
                        aligned.fusion_score = decision.fusion_score
                        if not decision.should_prune:
                            suppressed_fp += 1
                            self.emit_text(
                                f" [🛡️ Suppressed blink/artifact: ERN={decision.ern_score:.2f} "
                                f"× tok_prob={decision.token_prob:.2f} -> fusion={decision.fusion_score:.2f}] "
                            )
                            return

                    cancel_token.cancel(reason="ERN_ROLLBACK", time_ms=wall_ms)
                    rollback_holder.append(aligned)

            prev_handler = self.vm.on_event
            self.vm.on_event = _on_neural_event

            sim_blink_ms = simulate_blink_at_ms if branch_idx == 0 else None
            sim_ern_ms = simulate_ern_at_ms if branch_idx == 0 else None

            def _monitor_loop() -> None:
                nonlocal keyboard_triggers_used
                blink_fired = False
                ern_fired = False
                while not stop_monitor.is_set():
                    now_t = self.timeline.now_ms()
                    if active_listener is not None:
                        pressed = active_listener.poll_key()
                        if pressed is not None:
                            kb_evt = key_to_neural_event(pressed, now_t)
                            if kb_evt is not None:
                                keyboard_triggers_used += 1
                                _on_neural_event(kb_evt)
                                if cancel_token.is_cancelled():
                                    break
                    if sim_blink_ms is not None and not blink_fired and now_t >= sim_blink_ms:
                        blink_fired = True
                        _on_neural_event(
                            EmittedEvent(
                                time_ms=now_t,
                                name="AGENT_ROLLBACK",
                                payload={"ern": 0.72, "source": "simulated_blink"},
                            )
                        )
                    if sim_ern_ms is not None and not ern_fired and now_t >= sim_ern_ms:
                        ern_fired = True
                        _on_neural_event(
                            EmittedEvent(
                                time_ms=now_t,
                                name="AGENT_ROLLBACK",
                                payload={"ern": 0.93, "source": "simulated_ern"},
                            )
                        )
                        if cancel_token.is_cancelled():
                            break
                    self.vm.step()
                    time.sleep(0.005)

            if active_listener is not None:
                active_listener.__enter__()
            monitor = threading.Thread(target=_monitor_loop, daemon=True)
            monitor.start()

            try:
                style = "simplify" if simplified else self.active_mode
                out_text, aborted, tier, model_name = self._stream_once(
                    current_prompt,
                    style=style,
                    cancel_token=cancel_token,
                    branch_index=branch_idx,
                    prunes_in_turn=len(pruned_phrases),
                    high_load=auto_expand_requested,
                )
            finally:
                stop_monitor.set()
                monitor.join(timeout=2.0)
                if active_listener is not None:
                    active_listener.__exit__(None, None, None)
                self.vm.on_event = prev_handler

            if tier == "strong":
                escalated_to_strong = True
            final_tier = tier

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
                        tier=tier,
                        model=model_name,
                        flagged_text=rb.flagged_text,
                    )
                )
                fusion_info = (
                    f" | fusion={rb.fusion_score:.2f}" if rb.fusion_score is not None else ""
                )
                self.emit_text(
                    f"\n  [⚡ ERN PRUNE branch #{branch_idx} ({tier}:{model_name}) @ {rb.ern_time_ms:.0f}ms"
                    f"{fusion_info} -> token #{rb.flagged_token_index} {rb.flagged_text!r}]\n"
                )
                if branch_idx + 1 < max_tries:
                    current_prefix = rb.prefix_before_error
                    avoid_list = ", ".join(repr(p) for p in pruned_phrases)
                    next_tier_note = (
                        " (escalating to STRONG model)"
                        if (self.router is not None and len(pruned_phrases) >= self.router.escalate_after_prunes)
                        else ""
                    )
                    self.emit_text(
                        f"  [🌲 Tree Search -> branch #{branch_idx + 1}{next_tier_note} avoiding {avoid_list}...]\n  "
                    )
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
                        tier=tier,
                        model=model_name,
                    )
                )
                self.emit_text("\n")
                break

        expanded_output: Optional[str] = None
        if auto_expand_requested:
            self.emit_text("  [📖 High Cognitive Load detected -> Auto-expanding in plain language...]\n  ")
            expand_prompt = (
                f"The user's cognitive load spiked while reading this step:\n{final_output}\n\n"
                "Break this down into plain, intuitive steps with a concrete example."
            )
            expanded_output, _, exp_tier, _ = self._stream_once(
                expand_prompt,
                style="deep_explain",
                cancel_token=StreamCancellationToken(),
                branch_index=len(branches),
                prunes_in_turn=len(pruned_phrases),
                high_load=True,
            )
            if exp_tier == "strong":
                escalated_to_strong = True
                final_tier = "strong"
            self.emit_text("\n")

        if self.flow_manager is not None:
            self.flow_manager.record_thought("assistant", expanded_output or final_output)

        if self.keyboard_mode and keyboard_triggers_used > 0 and not self._shown_hardware_tip:
            self._shown_hardware_tip = True
            self.emit_text(HARDWARE_UPGRADE_TIP)

        return ChatTurnResult(
            prompt=prompt,
            initial_output=initial_output,
            final_output=final_output,
            aborted=any_aborted,
            rollback=first_rollback,
            simplified=simplified,
            active_mode=self.active_mode,
            expanded_output=expanded_output,
            suppressed_false_positives=suppressed_fp,
            escalated_to_strong=escalated_to_strong,
            final_tier=final_tier,
            keyboard_triggers_used=keyboard_triggers_used,
            branches=branches,
            pruned_phrases=pruned_phrases,
            retrieved_memories=retrieved,
            tokens_logged=list(self.timeline.tokens),
            neural_events=all_events,
        )

    def run_repl(self) -> int:
        """Start an interactive brain-assisted local LLM chat REPL."""
        router_str = (
            f"{self.router.fast_bridge.default_model} -> {self.router.strong_bridge.default_model}"
            if self.router is not None
            else (self.llm_bridge.default_model if self.llm_bridge is not None else "mock")
        )
        self.emit_text(
            "=== NeuroLang Timestamp-Aligned Brain Chat Terminal ===\n"
            f"  Model(s): {router_str} | ERN lag: -{self.ern_latency_ms:.0f}ms | "
            f"Logprob×ERN Fusion: {'ON' if self.fusion_gate else 'OFF'} | "
            f"Brain-RAG: {'ON' if self.brain_rag else 'OFF'} | "
            f"Flow Shield: {'ON' if self.flow_manager else 'OFF'}\n"
            "  Commands: /status, /checkpoint, /quit\n"
        )
        if self.keyboard_mode:
            self.emit_text(KEYBOARD_HUD_BANNER)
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
                router_info = (
                    f" | Router fast={self.router.stats.fast_calls} strong={self.router.stats.strong_calls} "
                    f"({self.router.stats.fast_ratio_pct:.0f}% local-fast)"
                    if self.router is not None
                    else ""
                )
                self.emit_text(f"  Mode={self.active_mode}{router_info} | Neural={st}")
                continue
            if user_in.lower() == "/checkpoint" and self.flow_manager is not None:
                path = self.flow_manager.save_checkpoint(reason="manual_command")
                self.emit_text(f"  Saved thought checkpoint: {path}")
                continue
            self.emit_text("AI> ")
            self.ask(user_in, auto_regenerate=True)
