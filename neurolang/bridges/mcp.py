"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 bridge for NeuroLang events."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, IO, Optional, Tuple

from neurolang.bridges.base import BridgeResult, HostBridge
from neurolang.runtime.vm import EmittedEvent


class MCPBridge(HostBridge):
    """Forwards NeuroLang events to an MCP server via JSON-RPC 2.0 (`stdio` or `http`).

    - For events mapped in `tool_map` (e.g. `{"AGENT_ROLLBACK": "rollback_agent"}`),
      dispatches a JSON-RPC 2.0 `tools/call` request.
    - For all other events, emits a JSON-RPC 2.0 notification
      `notifications/neurolang/event` so any MCP host can react to live neural states.
    """

    def __init__(
        self,
        *,
        transport: str = "stdio",
        endpoint_url: Optional[str] = None,
        stream: Optional[IO[str]] = None,
        tool_map: Optional[Dict[str, str]] = None,
        timeout_s: float = 10.0,
        headers: Optional[Dict[str, str]] = None,
        on_result: Optional[Callable[[BridgeResult], None]] = None,
    ) -> None:
        super().__init__(on_result=on_result)
        if transport not in ("stdio", "http"):
            raise ValueError(f"Unsupported MCP transport '{transport}'; expected 'stdio' or 'http'")
        if transport == "http" and not endpoint_url:
            raise ValueError("MCPBridge with transport='http' requires endpoint_url")

        self.transport = transport
        self.endpoint_url = endpoint_url
        self.stream: IO[str] = stream if stream is not None else sys.stdout
        self.tool_map: Dict[str, str] = dict(tool_map or {})
        self.timeout_s = timeout_s
        self.headers: Dict[str, str] = dict(headers or {})
        self._next_id = 1

    def build_message(self, event: EmittedEvent) -> Tuple[Dict[str, Any], str]:
        """Construct a JSON-RPC 2.0 payload (`tools/call` or `notifications/neurolang/event`)."""
        tool_name = self.tool_map.get(event.name)
        if tool_name:
            msg_id = self._next_id
            self._next_id += 1
            msg = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": {
                        "event": event.name,
                        "time_ms": event.time_ms,
                        **event.payload,
                    },
                },
            }
            return msg, "mcp_tool_called"

        msg = {
            "jsonrpc": "2.0",
            "method": "notifications/neurolang/event",
            "params": {
                "event": event.name,
                "time_ms": event.time_ms,
                "payload": dict(event.payload),
            },
        }
        return msg, "mcp_notified"

    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        message, action = self.build_message(event)
        encoded = json.dumps(message)
        target = self.tool_map.get(event.name) or self.endpoint_url or "stdio"

        if self.transport == "stdio":
            self.stream.write(encoded + "\n")
            self.stream.flush()
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action=action,
                target=target,
                output=encoded,
                metadata={"transport": "stdio", "method": message["method"]},
            )

        assert self.endpoint_url is not None
        req_headers = {"Content-Type": "application/json", **self.headers}
        req = urllib.request.Request(
            self.endpoint_url,
            data=encoded.encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp_text = resp.read().decode("utf-8").strip()
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action=action,
                target=target,
                output=resp_text,
                metadata={"transport": "http", "method": message["method"]},
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="error",
                target=target,
                output=str(exc),
                metadata={"transport": "http", "error": repr(exc)},
            )
