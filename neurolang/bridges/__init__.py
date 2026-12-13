"""Host bridges connecting NeuroLang events to Ollama, vLLM/OpenAI-compatible APIs, MCP, and DualModelRouter."""

from neurolang.bridges.base import (
    BridgeResult,
    CompositeBridge,
    HostBridge,
    StreamCancellationToken,
)
from neurolang.bridges.llm import BaseLLMBridge, OllamaBridge, OpenAICompatBridge
from neurolang.bridges.mcp import MCPBridge
from neurolang.bridges.router import DualModelRouter, RouterStats

__all__ = [
    "BaseLLMBridge",
    "BridgeResult",
    "CompositeBridge",
    "DualModelRouter",
    "HostBridge",
    "MCPBridge",
    "OllamaBridge",
    "OpenAICompatBridge",
    "RouterStats",
    "StreamCancellationToken",
]
