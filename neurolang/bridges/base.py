"""Base abstractions for NeuroLang host bridges (Organoid/BCI -> Silicon LLMs & Agents)."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from neurolang.runtime.vm import EmittedEvent


class StreamCancellationToken:
    """Thread-safe cancellation token used to abort streaming LLM generation on ERN rollback."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: Optional[str] = None
        self.cancelled_at_ms: Optional[float] = None

    def cancel(self, reason: str = "AGENT_ROLLBACK", time_ms: Optional[float] = None) -> None:
        self.reason = reason
        self.cancelled_at_ms = time_ms
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class BridgeResult:
    """Structured outcome produced when a host bridge processes a NeuroLang `EmittedEvent`."""

    event_name: str
    time_ms: float
    action: str  # "routed", "cancelled", "simplified", "mcp_notified", "mcp_tool_called", "ignored", "error"
    target: Optional[str] = None
    output: str = ""
    aborted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class HostBridge(ABC):
    """Base class for pluggable host bridges attached to `NeuroVM(..., on_event=bridge)`.

    Subclasses translate `EmittedEvent` instances (`LLM_ROUTE`, `AGENT_ROLLBACK`,
    `SIMPLIFY_RESPONSE`, or custom `emit()` events) into concrete silicon-side actions.
    """

    def __init__(self, on_result: Optional[Callable[[BridgeResult], None]] = None) -> None:
        self.history: List[BridgeResult] = []
        self.on_result = on_result

    def __call__(self, event: EmittedEvent) -> BridgeResult:
        result = self.handle_event(event)
        self.history.append(result)
        if self.on_result is not None:
            self.on_result(result)
        return result

    @abstractmethod
    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        """Process a single `EmittedEvent` and return a `BridgeResult`."""


class CompositeBridge(HostBridge):
    """Fan-out bridge that forwards every `EmittedEvent` to multiple downstream bridges."""

    def __init__(
        self,
        bridges: Sequence[HostBridge],
        on_result: Optional[Callable[[BridgeResult], None]] = None,
    ) -> None:
        super().__init__(on_result=on_result)
        self.bridges: List[HostBridge] = list(bridges)

    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        sub_results = [bridge(event) for bridge in self.bridges]
        actions = [r.action for r in sub_results]
        aborted = any(r.aborted for r in sub_results)
        return BridgeResult(
            event_name=event.name,
            time_ms=event.time_ms,
            action="composite",
            aborted=aborted,
            metadata={"actions": actions, "count": len(sub_results)},
        )
