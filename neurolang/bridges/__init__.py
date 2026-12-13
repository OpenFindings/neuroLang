"""Host bridges connecting NeuroLang events to Ollama, vLLM/OpenAI-compatible APIs, and MCP."""

from neurolang.bridges.base import (
    BridgeResult,
    CompositeBridge,
    HostBridge,
    StreamCancellationToken,
)
from neurolang.bridges.llm import BaseLLMBridge, OllamaBridge, OpenAICompatBridge
from neurolang.bridges.mcp import MCPBridge

__all__ = [
    "BaseLLMBridge",
    "BridgeResult",
    "CompositeBridge",
    "HostBridge",
    "MCPBridge",
    "OllamaBridge",
    "OpenAICompatBridge",
    "StreamCancellationToken",
]
