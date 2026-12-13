"""Zero-dependency HTTP streaming bridges for Ollama and OpenAI-compatible (vLLM / llama.cpp) servers."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from neurolang.bridges.base import BridgeResult, HostBridge, StreamCancellationToken
from neurolang.runtime.vm import EmittedEvent


DEFAULT_SYSTEM_PROMPTS: Dict[str, str] = {
    "fast": "Be concise, direct, and accurate.",
    "deep": "Think step by step and verify every assumption carefully.",
    "simplify": (
        "The user's cognitive load is high. Explain in plain, simple terms with short "
        "steps and concrete examples."
    ),
}


class BaseLLMBridge(HostBridge):
    """Shared reactive state machine for local LLM bridges (Ollama, vLLM, llama.cpp).

    Event handling:
      - `LLM_ROUTE`: dispatches the configured prompt to the resolved local model.
        Supports streaming token callbacks and mid-stream `StreamCancellationToken` abortion.
      - `AGENT_ROLLBACK`: immediately cancels any in-flight generation (e.g. on ERN surge),
        records a rollback event, and invokes `on_rollback` if supplied.
      - `SIMPLIFY_RESPONSE`: switches the active response style to `"simplify"` so the next
        routed inference automatically lowers cognitive load.
    """

    def __init__(
        self,
        base_url: str,
        default_model: str,
        *,
        prompt: str = "Summarize the current reasoning step concisely.",
        target_map: Optional[Dict[str, str]] = None,
        timeout_s: float = 30.0,
        stream: bool = True,
        max_tokens: int = 256,
        request_logprobs: bool = True,
        on_token: Optional[Callable[[str], None]] = None,
        on_token_meta: Optional[Callable[[str, Optional[float]], None]] = None,
        on_rollback: Optional[Callable[[EmittedEvent, str], None]] = None,
        on_result: Optional[Callable[[BridgeResult], None]] = None,
    ) -> None:
        super().__init__(on_result=on_result)
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.prompt = prompt
        self.target_map: Dict[str, str] = dict(target_map or {})
        self.timeout_s = timeout_s
        self.stream = stream
        self.max_tokens = max_tokens
        self.request_logprobs = request_logprobs
        self.on_token = on_token
        self.on_token_meta = on_token_meta
        self.on_rollback = on_rollback

        self.active_style: str = "fast"
        self.rollback_count: int = 0
        self.route_count: int = 0
        self._lock = threading.Lock()
        self._active_token: Optional[StreamCancellationToken] = None
        self._active_chunks: List[str] = []

    def resolve_model(self, target: Optional[str]) -> str:
        if not target:
            return self.default_model
        return self.target_map.get(target, self.default_model)

    def cancel_active(
        self,
        reason: str = "AGENT_ROLLBACK",
        time_ms: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Abort any currently streaming generation and return `(was_active, partial_text)`."""
        with self._lock:
            token = self._active_token
            partial = "".join(self._active_chunks)
            if token is not None and not token.is_cancelled():
                token.cancel(reason=reason, time_ms=time_ms)
                return True, partial
            return False, partial

    def _begin_stream(self) -> StreamCancellationToken:
        token = StreamCancellationToken()
        with self._lock:
            self._active_token = token
            self._active_chunks = []
        return token

    def _record_chunk(self, chunk: str, logprob: Optional[float] = None) -> None:
        if not chunk:
            return
        with self._lock:
            self._active_chunks.append(chunk)
        if self.on_token is not None:
            self.on_token(chunk)
        if self.on_token_meta is not None:
            self.on_token_meta(chunk, logprob)

    def _end_stream(self, token: StreamCancellationToken) -> None:
        with self._lock:
            if self._active_token is token:
                self._active_token = None

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        style: Optional[str] = None,
        cancel_token: Optional[StreamCancellationToken] = None,
    ) -> Tuple[str, bool]:
        """Run inference against the backend and return `(text, was_aborted)`."""
        resolved_model = model or self.default_model
        resolved_style = style or self.active_style
        system_prompt = DEFAULT_SYSTEM_PROMPTS.get(resolved_style, DEFAULT_SYSTEM_PROMPTS["fast"])
        token = cancel_token or self._begin_stream()
        try:
            return self._invoke_backend(
                model=resolved_model,
                prompt=prompt,
                system_prompt=system_prompt,
                cancel_token=token,
            )
        finally:
            if cancel_token is None:
                self._end_stream(token)

    def _invoke_backend(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str,
        cancel_token: StreamCancellationToken,
    ) -> Tuple[str, bool]:
        raise NotImplementedError

    def handle_event(self, event: EmittedEvent) -> BridgeResult:
        if event.name == "AGENT_ROLLBACK":
            self.rollback_count += 1
            was_active, partial = self.cancel_active(
                reason=str(event.payload.get("reason", "ern_rollback")),
                time_ms=event.time_ms,
            )
            if self.on_rollback is not None:
                self.on_rollback(event, partial)
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="cancelled",
                output=partial,
                aborted=was_active,
                metadata={"was_active_stream": was_active, **event.payload},
            )

        if event.name == "SIMPLIFY_RESPONSE":
            self.active_style = "simplify"
            return BridgeResult(
                event_name=event.name,
                time_ms=event.time_ms,
                action="simplified",
                metadata={"active_style": self.active_style, **event.payload},
            )

        if event.name == "LLM_ROUTE":
            self.route_count += 1
            target = str(event.payload.get("target", ""))
            model = self.resolve_model(target)
            # Respect simplify override until cleared; otherwise honor route(..., mode=...)
            req_mode = str(event.payload.get("mode", self.active_style))
            style = "simplify" if self.active_style == "simplify" else req_mode
            prompt = str(event.payload.get("prompt", self.prompt))
            try:
                text, aborted = self.generate(prompt, model=model, style=style)
                return BridgeResult(
                    event_name=event.name,
                    time_ms=event.time_ms,
                    action="cancelled" if aborted else "routed",
                    target=model,
                    output=text,
                    aborted=aborted,
                    metadata={"style": style, "logical_target": target, **event.payload},
                )
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                return BridgeResult(
                    event_name=event.name,
                    time_ms=event.time_ms,
                    action="error",
                    target=model,
                    output=str(exc),
                    metadata={"error": repr(exc), "logical_target": target},
                )

        return BridgeResult(
            event_name=event.name,
            time_ms=event.time_ms,
            action="ignored",
            metadata=dict(event.payload),
        )


class OllamaBridge(BaseLLMBridge):
    """Bridge for local Ollama servers (`/api/generate` with NDJSON streaming & cancellation)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3.2:3b",
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url=base_url, default_model=default_model, **kwargs)

    def _invoke_backend(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str,
        cancel_token: StreamCancellationToken,
    ) -> Tuple[str, bool]:
        url = f"{self.base_url}/api/generate"
        body: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": self.stream,
            "options": {"num_predict": self.max_tokens},
        }
        if self.request_logprobs:
            body["logprobs"] = True
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        chunks: List[str] = []
        aborted = False
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            if not self.stream:
                data = json.loads(resp.read().decode("utf-8"))
                text = str(data.get("response", ""))
                self._record_chunk(text, _extract_ollama_logprob(data))
                return text, False

            for raw_line in resp:
                if cancel_token.is_cancelled():
                    aborted = True
                    break
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                payload = json.loads(line)
                piece = str(payload.get("response", ""))
                if piece:
                    chunks.append(piece)
                    self._record_chunk(piece, _extract_ollama_logprob(payload))
                if payload.get("done"):
                    break

        return "".join(chunks), aborted


def _extract_ollama_logprob(payload: Dict[str, Any]) -> Optional[float]:
    lp = payload.get("logprob")
    if isinstance(lp, (int, float)):
        return float(lp)
    lps = payload.get("logprobs")
    if isinstance(lps, list) and lps:
        first = lps[0]
        if isinstance(first, dict) and isinstance(first.get("logprob"), (int, float)):
            return float(first["logprob"])
        if isinstance(first, (int, float)):
            return float(first)
    return None


def _extract_openai_logprob(choice: Dict[str, Any]) -> Optional[float]:
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return None
    content = lp_obj.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("logprob"), (int, float)):
            return float(first["logprob"])
    token_lps = lp_obj.get("token_logprobs")
    if isinstance(token_lps, list) and token_lps and isinstance(token_lps[0], (int, float)):
        return float(token_lps[0])
    return None


class OpenAICompatBridge(BaseLLMBridge):
    """Bridge for vLLM, llama.cpp server, LM Studio, or any OpenAI-compatible `/v1/chat/completions` API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        default_model: str = "Qwen/Qwen2.5-3B-Instruct",
        *,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url=base_url, default_model=default_model, **kwargs)
        self.api_key = api_key

    def _invoke_backend(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str,
        cancel_token: StreamCancellationToken,
    ) -> Tuple[str, bool]:
        url = f"{self.base_url}/v1/chat/completions"
        body: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_tokens,
            "stream": self.stream,
        }
        if self.request_logprobs:
            body["logprobs"] = True
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        chunks: List[str] = []
        aborted = False
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            if not self.stream:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                text = ""
                lp: Optional[float] = None
                if choices:
                    text = str(choices[0].get("message", {}).get("content", ""))
                    lp = _extract_openai_logprob(choices[0])
                self._record_chunk(text, lp)
                return text, False

            for raw_line in resp:
                if cancel_token.is_cancelled():
                    aborted = True
                    break
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                payload = json.loads(data_str)
                choices = payload.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = str(delta.get("content", ""))
                if piece:
                    chunks.append(piece)
                    self._record_chunk(piece, _extract_openai_logprob(choices[0]))

        return "".join(chunks), aborted
