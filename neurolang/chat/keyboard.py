"""Non-blocking keyboard simulator for testing real-time neural triggers without an EEG headset.

Allows anyone cloning `neuroLang` to experience millisecond ERN pruning, blink-artifact
suppression, high-LOAD auto-expansion, and Flow Shield thought checkpoints right from
their keyboard while a local LLM streams tokens:

  - Space / e : ERN error spike (`AGENT_ROLLBACK`, ern=0.93) -> prune & tree-search!
  - b         : Blink artifact (`AGENT_ROLLBACK`, ern=0.72)  -> test Logprob x ERN suppression
  - l         : High cognitive load (`AUTO_EXPAND`, load=0.88) -> auto-expand in plain terms
  - f         : Flow Shield / Thought Checkpoint (`THOUGHT_CHECKPOINT` / `FLOW_ENTER`)
"""

from __future__ import annotations

import os
import queue
import sys
from typing import Callable, Optional

from neurolang.runtime.vm import EmittedEvent


HARDWARE_UPGRADE_TIP = (
    "\n  [💡 Hands-Free Upgrade] You just steered a local LLM with your keyboard.\n"
    "  Want your brain to trigger ERN pruning subconsciously (~180ms faster than your fingers)?\n"
    "  Plug in a NeuroNode EEG (--source neuronode) -> https://humannode.dev/#p-eeg\n"
)

KEYBOARD_HUD_BANNER = (
    "  [⌨️ Keyboard Neural Mode] While AI streams, tap a key in real time:\n"
    "    [Space / e] ERN Error Spike (prune!)  |  [b] Blink Artifact  |  "
    "[l] High LOAD (auto-expand)  |  [f] Flow Checkpoint\n"
)


def key_to_neural_event(key: str, time_ms: float) -> Optional[EmittedEvent]:
    """Map a single keypress character to its corresponding NeuroLang `EmittedEvent`."""
    k = key.lower()
    if key == " " or k == "e":
        return EmittedEvent(
            time_ms=time_ms,
            name="AGENT_ROLLBACK",
            payload={"ern": 0.93, "source": "keyboard_ern"},
        )
    if k == "b":
        return EmittedEvent(
            time_ms=time_ms,
            name="AGENT_ROLLBACK",
            payload={"ern": 0.72, "source": "keyboard_blink"},
        )
    if k == "l":
        return EmittedEvent(
            time_ms=time_ms,
            name="AUTO_EXPAND",
            payload={"load": 0.88, "source": "keyboard_load"},
        )
    if k == "f":
        return EmittedEvent(
            time_ms=time_ms,
            name="THOUGHT_CHECKPOINT",
            payload={"reason": "keyboard_flow_checkpoint", "fatigue": 0.78},
        )
    return None


class KeyboardNeuralListener:
    """Context manager providing non-blocking single-key reads from TTY or an injected test queue.

    Safely restores terminal attributes (`termios`) on exit and degrades gracefully when
    `sys.stdin` is not a TTY (e.g., CI pipelines or piped scripts).
    """

    def __init__(self, key_queue: Optional["queue.Queue[str]"] = None) -> None:
        self._injected_queue = key_queue
        self._is_tty = False
        self._fd: Optional[int] = None
        self._old_settings = None

    def inject_key(self, key: str) -> None:
        """Programmatically inject a keypress (used in deterministic tests and demos)."""
        if self._injected_queue is None:
            self._injected_queue = queue.Queue()
        self._injected_queue.put(key)

    def __enter__(self) -> "KeyboardNeuralListener":
        if self._injected_queue is not None:
            return self
        if os.name == "nt":
            self._is_tty = sys.stdin.isatty()
            return self
        try:
            if sys.stdin.isatty():
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_settings = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
                self._is_tty = True
        except Exception:
            self._is_tty = False
        return self

    def __exit__(self, *args: object) -> None:
        if self._is_tty and self._fd is not None and self._old_settings is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
        self._is_tty = False

    def poll_key(self) -> Optional[str]:
        """Return a single pressed character immediately if available, else `None`."""
        if self._injected_queue is not None:
            try:
                return self._injected_queue.get_nowait()
            except queue.Empty:
                return None

        if not self._is_tty:
            return None

        if os.name == "nt":
            try:
                import msvcrt  # type: ignore[import-not-found]

                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    return ch
            except Exception:
                return None
            return None

        try:
            import select

            assert self._fd is not None
            ready, _, _ = select.select([self._fd], [], [], 0.0)
            if ready:
                data = os.read(self._fd, 1)
                if data:
                    return data.decode("utf-8", errors="ignore")
        except Exception:
            return None
        return None
