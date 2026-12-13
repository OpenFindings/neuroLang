"""Brain-driven dual-model escalation router (Fast local 4B <-> Strong local 14B/32B or cloud)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from neurolang.bridges.base import BridgeResult, HostBridge, StreamCancellationToken
from neurolang.bridges.llm import BaseLLMBridge
from neurolang.runtime.vm import EmittedEvent


@dataclass
class RouterStats:
    """Cost and escalation telemetry for `DualModelRouter`."""

    fast_calls: int = 0
    strong_calls: int = 0
    escalations: int = 0
    last_reason: str = "fast_default"

    @property
    def fast_ratio_pct(self) -> float:
        total = self.fast_calls + self.strong_calls
        return (100.0 * self.fast_calls / total) if total > 0 else 100.0


class DualModelRouter(HostBridge):
    """Routes routine inference to a fast local small model (e.g. 3B/4B) and escalates
    automatically to a strong model (e.g. 14B/32B or cloud fallback) when brain signals
    indicate repeated ERN rollbacks or sustained high cognitive load.
    """

    def __init__(
        self,
        fast_bridge: BaseLLMBridge,
        strong_bridge: BaseLLMBridge,
        *,
        escalate_after_prunes: int = 1,
        load_escalation_threshold: float = 0.72,
        on_escalate: Optional[Callable[[str, str], None]] = None,
        on_result: Optional[Callable[[BridgeResult], None]] = None,
    ) -> None:
        super().__init__(on_result=on_result)
        self.fast_bridge = fast_bridge
        self.strong_bridge = strong_bridge
        self.escalate_after_prunes = max(1, escalate_after_prunes)
        self.load_escalation_threshold = load_escalation_threshold
        self.on_escalate = on_escalate

        self.stats = RouterStats()
        self._consecutive_erns: int = 0
        self._escalated_next: bool = False
        self._escalation_reason: str = "fast_default"

    def should_escalate(
        self,
        *,
        prunes_in_turn: int = 0,
        high_load: bool = False,
        requested_target: Optional[str] = None,
    ) -> Tuple[bool, str]:
        if requested_target and any(k in requested_target.lower() for k in ("strong", "14b", "32b", "70b", "cloud")):
            return True, f"explicit_target:{requested_target}"
        if prunes_in_turn >= self.escalate_after_prunes:
            return True, f"ern_prunes>={self.escalate_after_prunes}"
        if self._consecutive_erns >= self.escalate_after_prunes:
            return True, f"consecutive_ern>={self.escalate_after_prunes}"
        if high_load or self._escalated_next:
            return True, self._escalation_reason if self._escalated_next else "sustained_high_load"
        return False, "fast_default"

    def select_bridge(
        self,
        *,
        prunes_in_turn: int = 0,
        high_load: bool = False,
        requested_target: Optional[str] = None,
    ) -> Tuple[BaseLLMBridge, str, str]:
        """Return `(selected_bridge, tier_label, reason)` and update telemetry counters."""
        escalate, reason = self.should_escalate(
            prunes_in_turn=prunes_in_turn,
            high_load=high_load,
            requested_target=requested_target,
        )
        if escalate:
            self.stats.strong_calls += 1
            self.stats.escalations += 1
            self.stats.last_reason = reason
            self._escalated_next = False
            self._consecutive_erns = 0
            if self.on_escalate is not None:
                self.on_escalate(self.strong_bridge.default_model, reason)
            return self.strong_bridge, "strong", reason

        self.stats.fast_calls += 1
        self.stats.last_reason = reason
        return self.fast_bridge, "fast", reason

    def generate(
        self,
        prompt: str,
        *,
        style: str = "fast",
        cancel_token: Optional[StreamCancellationToken] = None,
        prunes_in_turn: int = 0,
        high_load: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
        on_token_meta: Optional[Callable[[str, Optional[float]], None]] = None,
    ) -> Tuple[str, bool, str, str]:
        """Select fast or strong bridge and stream generation.

        Returns `(output_text, aborted, tier_label, model_name)`.
        """
        bridge, tier, _reason = self.select_bridge(
            prunes_in_turn=prunes_in_turn,
            high_load=high_load,
        )
        prev_tok = bridge.on_token
        prev_meta = bridge.on_token_meta
        if on_token is not None:
            bridge.on_token = on_token
        if on_token_meta is not None:
            bridge.on_token_meta = on_token_meta
        try:
            text, aborted = bridge.generate(
                prompt,
                style=style,
                cancel_token=cancel_token,
            )
            return text, aborted, tier, bridge.default_model
        finally:
            bridge.on_token = prev_tok
            bridge.on_token_meta = prev_meta

    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        if event.name == "AGENT_ROLLBACK":
            self._consecutive_erns += 1
            fast_res = self.fast_bridge(event)
            strong_res = self.strong_bridge(event)
            if self._consecutive_erns >= self.escalate_after_prunes:
                self._escalated_next = True
                self._escalation_reason = f"ern_rollback_x{self._consecutive_erns}"
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="cancelled",
                aborted=fast_res.aborted or strong_res.aborted,
                metadata={
                    "consecutive_erns": self._consecutive_erns,
                    "will_escalate_next": self._escalated_next,
                    **event.payload,
                },
            )

        if event.name in ("SIMPLIFY_RESPONSE", "AUTO_EXPAND"):
            load = float(event.payload.get("load", 1.0))
            self.fast_bridge(event)
            self.strong_bridge(event)
            if load >= self.load_escalation_threshold or event.name == "AUTO_EXPAND":
                self._escalated_next = True
                self._escalation_reason = f"high_load:{load:.2f}"
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="simplified",
                metadata={"will_escalate_next": self._escalated_next, **event.payload},
            )

        if event.name == "LLM_ROUTE":
            target = str(event.payload.get("target", ""))
            bridge, tier, reason = self.select_bridge(requested_target=target)
            res = bridge(event)
            res.metadata["router_tier"] = tier
            res.metadata["router_reason"] = reason
            return res

        return BridgeResult(
            event_name=event.name,
            time_ms=event.time_ms,
            action="ignored",
            metadata=dict(event.payload),
        )
