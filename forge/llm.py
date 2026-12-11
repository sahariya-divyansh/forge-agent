"""LLM provider layer: one message format, many backends.

Every free option worth using (Ollama, Groq, Gemini, OpenRouter, GitHub Models)
exposes an OpenAI-compatible /chat/completions endpoint, so one small client
covers all of them. Only the standard library is used.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_openai(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content or ""}
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class Completion:
    message: Message
    usage: Usage
    latency_ms: float = 0.0


def estimate_tokens(messages: list[Message]) -> int:
    """Cheap token estimate (~4 chars per token). Good enough for budgeting."""
    chars = 0
    for m in messages:
        chars += len(m.content or "") + 16
        for tc in m.tool_calls:
            chars += len(tc.name) + len(json.dumps(tc.arguments))
    return chars // 4


class Provider(Protocol):
    name: str

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> Completion: ...


# preset -> (base_url, api-key env var, default model)
PRESETS: dict[str, tuple[str, str | None, str]] = {
    "ollama": (os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), None, "qwen2.5:7b"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-2.5-flash",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    "github": ("https://models.github.ai/inference", "GITHUB_TOKEN", "openai/gpt-4.1-mini"),
}


class ProviderError(RuntimeError):
    pass


class OpenAICompatProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 180.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = model

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> Completion:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        start = time.perf_counter()
        data = self._post(f"{self.base_url}/chat/completions", body, headers)
        latency = (time.perf_counter() - start) * 1000

        try:
            raw = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise ProviderError(f"Unexpected response: {json.dumps(data)[:500]}") from e

        calls = []
        for i, tc in enumerate(raw.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_invalid_json": args}
            calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))

        usage = data.get("usage") or {}
        return Completion(
            message=Message("assistant", raw.get("content"), tool_calls=calls),
            usage=Usage(usage.get("prompt_tokens", 0) or 0, usage.get("completion_tokens", 0) or 0),
            latency_ms=latency,
        )

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        payload = json.dumps(body).encode()
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                retryable = e.code == 429 or e.code >= 500
                if not retryable or attempt == self.max_retries:
                    raise ProviderError(f"HTTP {e.code} from {url}: {detail}") from e
            except urllib.error.URLError as e:
                if attempt == self.max_retries:
                    raise ProviderError(f"Cannot reach {url}: {e.reason}") from e
            time.sleep(2**attempt)  # exponential backoff
        raise ProviderError("unreachable")


def make_provider(spec: str, temperature: float = 0.0) -> OpenAICompatProvider:
    """Build a provider from 'preset' or 'preset:model', e.g. 'ollama:qwen2.5:7b'."""
    preset, _, model = spec.partition(":")
    if preset not in PRESETS:
        raise ValueError(f"Unknown provider '{preset}'. Choose one of: {', '.join(PRESETS)}")
    base_url, key_env, default_model = PRESETS[preset]
    api_key = os.environ.get(key_env) if key_env else None
    if key_env and not api_key:
        raise ProviderError(f"Set the {key_env} environment variable to use {preset}.")
    p = OpenAICompatProvider(base_url, model or default_model, api_key, temperature)
    p.name = f"{preset}:{p.model}"
    return p


# ---------------------------------------------------------------- testing ---

class ScriptedProvider:
    """Deterministic fake LLM for tests and offline demos.

    Each script item is a Message, or a callable(messages) -> Message.
    """

    name = "scripted"

    def __init__(self, script: list[Message | Callable[[list[Message]], Message]]):
        self.script = list(script)
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> Completion:
        self.calls.append(list(messages))
        if self.script:
            item = self.script.pop(0)
            msg = item(messages) if callable(item) else item
        else:
            msg = Message("assistant", "(script exhausted)")
        return Completion(msg, Usage(estimate_tokens(messages), estimate_tokens([msg])))


def say(text: str) -> Message:
    return Message("assistant", text)


_call_counter = 0


def call(name: str, **arguments: Any) -> Message:
    global _call_counter
    _call_counter += 1
    return Message("assistant", None, [ToolCall(f"call_{_call_counter}", name, arguments)])
