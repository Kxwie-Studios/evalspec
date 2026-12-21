import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from .models import EvalCase, ProviderResponse, ToolCall


class Provider(ABC):
    name: str
    model: str

    @abstractmethod
    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        raise NotImplementedError


class MockProvider(Provider):
    def __init__(self, fixtures: dict[str, dict[str, Any]] | None = None, model: str = "mock-v1"):
        self.name = "mock"
        self.model = model
        self._fixtures = fixtures or {}

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        payload = self._fixtures.get(case.id) or case.mock_response or {}
        raw_calls = payload.get("tool_calls", [])
        calls = [
            ToolCall(name=str(tc["name"]), arguments=dict(tc.get("arguments", {})))
            for tc in raw_calls
        ]
        return ProviderResponse(
            content=str(payload.get("content", "")),
            tool_calls=calls,
            latency_ms=float(payload.get("latency_ms", 12.0)),
            prompt_tokens=int(payload.get("prompt_tokens", max(8, len(case.prompt) // 4))),
            completion_tokens=int(payload.get("completion_tokens", max(4, len(str(payload.get("content", ""))) // 4))),
            model=self.model,
        )


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
    ):
        self.name = "openai"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError(f"environment variable {api_key_env} is not set")

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = []
        sys_msg = case.system or system_prompt
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": case.prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if case.tools:
            body["tools"] = case.tools

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"provider HTTP {err.code}: {detail}") from err
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        choice = parsed["choices"][0]["message"]
        content = choice.get("content") or ""
        calls: list[ToolCall] = []
        for raw_tc in choice.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args))

        usage = parsed.get("usage", {})
        return ProviderResponse(
            content=content,
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            model=str(parsed.get("model", self.model)),
        )


class OllamaProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_s: float = 120.0,
    ):
        self.name = "ollama"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = []
        sys_msg = case.system or system_prompt
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": case.prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if case.tools:
            body["tools"] = case.tools

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        msg = parsed.get("message", {})
        calls = [
            ToolCall(
                name=str(tc.get("function", {}).get("name", "")),
                arguments=dict(tc.get("function", {}).get("arguments", {})),
            )
            for tc in msg.get("tool_calls") or []
        ]
        return ProviderResponse(
            content=str(msg.get("content", "")),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=int(parsed.get("prompt_eval_count", 0)),
            completion_tokens=int(parsed.get("eval_count", 0)),
            model=str(parsed.get("model", self.model)),
        )
