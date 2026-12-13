"""Flow Shield & Thought Checkpoint manager: protect deep focus and auto-save thoughts on fatigue."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from neurolang.bridges.base import BridgeResult, HostBridge
from neurolang.runtime.vm import EmittedEvent


@dataclass
class ThoughtEntry:
    """Single prompt/response or note captured during a working session."""

    role: str
    content: str
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )


class FlowShieldManager(HostBridge):
    """Host bridge managing deep-flow distraction shielding and fatigue-triggered thought checkpoints.

    Reacts to NeuroLang events:
      - `FLOW_ENTER`: activates Flow Shield (Do-Not-Disturb) via `on_dnd_change(True)`.
      - `FLOW_EXIT`: deactivates Flow Shield via `on_dnd_change(False)`.
      - `THOUGHT_CHECKPOINT`: summarizes the user's active reasoning session and writes a
        timestamped Markdown checkpoint file so work can be resumed effortlessly after a break.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path = "checkpoints",
        *,
        on_dnd_change: Optional[Callable[[bool], None]] = None,
        summarizer: Optional[Callable[[str], str]] = None,
        on_result: Optional[Callable[[BridgeResult], None]] = None,
    ) -> None:
        super().__init__(on_result=on_result)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.on_dnd_change = on_dnd_change
        self.summarizer = summarizer

        self.in_flow: bool = False
        self.dnd_enabled: bool = False
        self.flow_entries: int = 0
        self.saved_checkpoints: List[Path] = []
        self.thoughts: List[ThoughtEntry] = []

    def record_thought(self, role: str, content: str) -> None:
        if content.strip():
            self.thoughts.append(ThoughtEntry(role=role, content=content.strip()))

    def _build_summary(self, reason: str, payload: Dict[str, object]) -> str:
        if not self.thoughts:
            return f"No active conversation turns recorded yet (trigger: {reason})."

        transcript = "\n".join(f"- **{t.role}** ({t.timestamp_utc}): {t.content}" for t in self.thoughts[-12:])
        if self.summarizer is not None:
            try:
                return self.summarizer(
                    "Summarize the user's current reasoning state and next concrete step in 3 bullet points:\n"
                    + transcript
                )
            except Exception:
                pass

        # Deterministic zero-dependency extractive summary fallback
        latest_user = next((t.content for t in reversed(self.thoughts) if t.role == "user"), "")
        latest_ai = next((t.content for t in reversed(self.thoughts) if t.role == "assistant"), "")
        lines = [
            f"- **Trigger**: `{reason}` ({', '.join(f'{k}={v}' for k, v in payload.items()) or 'fatigue'})",
            f"- **Active Question**: {latest_user or '(none)'}",
            f"- **Latest Progress**: {latest_ai[:240] or '(none)'}",
            f"- **Total Recorded Turns**: {len(self.thoughts)}",
        ]
        return "\n".join(lines)

    def save_checkpoint(self, reason: str = "fatigue", payload: Optional[Dict[str, object]] = None) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = self.checkpoint_dir / f"thought_checkpoint_{stamp}.md"
        meta = dict(payload or {})
        summary = self._build_summary(reason, meta)

        transcript_md = "\n".join(
            f"### {idx + 1}. {t.role.capitalize()} ({t.timestamp_utc})\n{t.content}\n"
            for idx, t in enumerate(self.thoughts[-20:])
        )
        doc = (
            f"# NeuroLang Thought Checkpoint\n\n"
            f"- **Saved (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"- **Trigger**: `{reason}`\n"
            f"- **Flow Shield Active**: `{self.in_flow}`\n\n"
            f"## Executive Summary\n\n{summary}\n\n"
            f"## Recent Reasoning Trace\n\n{transcript_md or '_No turns recorded._'}\n"
        )
        out_path.write_text(doc, encoding="utf-8")
        self.saved_checkpoints.append(out_path)
        return out_path

    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        if event.name == "FLOW_ENTER":
            self.in_flow = True
            self.dnd_enabled = True
            self.flow_entries += 1
            if self.on_dnd_change is not None:
                self.on_dnd_change(True)
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="flow_enter",
                metadata={"dnd_enabled": True, **event.payload},
            )

        if event.name == "FLOW_EXIT":
            self.in_flow = False
            self.dnd_enabled = False
            if self.on_dnd_change is not None:
                self.on_dnd_change(False)
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="flow_exit",
                metadata={"dnd_enabled": False, **event.payload},
            )

        if event.name == "THOUGHT_CHECKPOINT":
            reason = str(event.payload.get("reason", "fatigue_detected"))
            path = self.save_checkpoint(reason=reason, payload=event.payload)
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="checkpoint_saved",
                target=str(path),
                output=str(path),
                metadata={"path": str(path), **event.payload},
            )

        return BridgeResult(
            event_name=event.name,
            time_ms=event.time_ms,
            action="ignored",
            metadata=dict(event.payload),
        )
