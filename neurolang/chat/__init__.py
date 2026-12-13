"""Timestamp-aligned brain-in-the-loop local LLM chat terminal."""

from neurolang.chat.keyboard import (
    HARDWARE_UPGRADE_TIP,
    KEYBOARD_HUD_BANNER,
    KeyboardNeuralListener,
    key_to_neural_event,
)
from neurolang.chat.terminal import (
    AlignedRollback,
    BrainAlignedChatSession,
    ChatTurnResult,
    FusionDecision,
    LogprobERNFusion,
    MockStreamingLLM,
    ReasoningBranch,
    TimestampAlignedTimeline,
    TokenTimestamp,
)

__all__ = [
    "AlignedRollback",
    "BrainAlignedChatSession",
    "ChatTurnResult",
    "FusionDecision",
    "HARDWARE_UPGRADE_TIP",
    "KEYBOARD_HUD_BANNER",
    "KeyboardNeuralListener",
    "LogprobERNFusion",
    "MockStreamingLLM",
    "ReasoningBranch",
    "TimestampAlignedTimeline",
    "TokenTimestamp",
    "key_to_neural_event",
]
