import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from .models import EvalCase, ProviderResponse, ToolCall
from .pricing import estimate_cost_usd

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid HTTP(S) base URL: {url!r}")
    return url.rstrip("/")


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _http_json_post(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
) -> tuple[dict[str, Any], float]:
    data = json.dumps(body).encode("utf-8")
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as err:
                raise RuntimeError(f"provider returned invalid JSON: {err}") from err
            if not isinstance(parsed, dict):
                raise RuntimeError("provider returned non-object JSON payload")
            return parsed, elapsed_ms
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            retry_after = err.headers.get("Retry-After") if err.headers else None
            status_code = err.code
            err.close()
            if status_code in _RETRYABLE_STATUSES and attempt < max_retries:
                delay = retry_base_s * (2 ** attempt)
                if retry_after:
                    try:
                        delay = min(10.0, max(0.05, float(retry_after)))
                    except ValueError:
                        pass
                time.sleep(delay)
                attempt += 1
                continue
            raise RuntimeError(f"provider HTTP {status_code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            if attempt < max_retries:
                time.sleep(retry_base_s * (2 ** attempt))
                attempt += 1
                continue
            raise RuntimeError(f"provider network error: {err}") from err


class Provider(ABC):
    name: str
    model: str
    temperature: float | None = None

    @abstractmethod
    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        raise NotImplementedError

    def supports_multi_turn(self) -> bool:
        return False

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        if case is not None:
            return self.complete(case, system_prompt)
        user_msg = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")
        return self.complete(EvalCase(id="inline", prompt=user_msg, assertions=[], tools=tools), system_prompt)


class MockProvider(Provider):
    def __init__(self, fixtures: dict[str, dict[str, Any]] | None = None, model: str = "mock-v1"):
        self.name = "mock"
        self.model = model
        self.temperature = 0.0
        self._fixtures = fixtures or {}

    def supports_multi_turn(self) -> bool:
        return True

    def _payload_for_turn(self, case: EvalCase, turn_idx: int) -> dict[str, Any]:
        if case.id in self._fixtures:
            base = self._fixtures[case.id]
        else:
            base = case.mock_response or {}
        if isinstance(base.get("turns"), list) and base["turns"]:
            idx = min(turn_idx, len(base["turns"]) - 1)
            turn_payload = base["turns"][idx]
            return turn_payload if isinstance(turn_payload, dict) else {}
        return base if isinstance(base, dict) else {}

    def _build_response(self, case: EvalCase, payload: dict[str, Any]) -> ProviderResponse:
        raw_calls = payload.get("tool_calls", [])
        calls = [
            ToolCall(name=str(tc["name"]), arguments=dict(tc.get("arguments", {})))
            for tc in raw_calls
        ]
        content = str(payload.get("content", ""))
        prompt_tokens = int(payload.get("prompt_tokens", max(8, len(case.prompt) // 4)))
        completion_tokens = int(payload.get("completion_tokens", max(4, len(content) // 4)))
        cost = float(
            payload.get(
                "cost_usd",
                estimate_cost_usd(self.model, prompt_tokens, completion_tokens),
            )
        )
        return ProviderResponse(
            content=content,
            tool_calls=calls,
            latency_ms=float(payload.get("latency_ms", 12.0)),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.model,
            cost_usd=cost,
        )

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        return self._build_response(case, self._payload_for_turn(case, 0))

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        if case is None:
            return super().complete_messages(messages, tools, system_prompt, case)
        assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
        return self._build_response(case, self._payload_for_turn(case, assistant_turns))


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
    ):
        self.name = "openai"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        if not self.api_key and api_key_env and not _is_local_url(self.base_url):
            raise ValueError(f"environment variable {api_key_env} is not set")

    def supports_multi_turn(self) -> bool:
        return True

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = [{"role": "user", "content": case.prompt}]
        return self.complete_messages(messages, case.tools, case.system or system_prompt, case=case)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        wire_msgs: list[dict[str, Any]] = []
        if system_prompt:
            wire_msgs.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                wire_msgs.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments", {})),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                wire_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", "call_0"),
                        "content": msg.get("content", ""),
                    }
                )
            else:
                wire_msgs.append({"role": role, "content": msg.get("content", "")})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": wire_msgs,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = tools

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        parsed, elapsed_ms = _http_json_post(
            f"{self.base_url}/chat/completions",
            headers,
            body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_base_s=self.retry_base_s,
        )

        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("provider response missing non-empty 'choices'")
        first = choices[0]
        choice = first.get("message") if isinstance(first, dict) else None
        if not isinstance(choice, dict):
            raise RuntimeError("provider response choice missing 'message' object")

        content = choice.get("content") or ""
        calls: list[ToolCall] = []
        for raw_tc in choice.get("tool_calls") or []:
            if not isinstance(raw_tc, dict):
                continue
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except (json.JSONDecodeError, TypeError):
                args = {}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args))

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        resp_model = str(parsed.get("model") or self.model)
        return ProviderResponse(
            content=content,
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(resp_model, prompt_tokens, completion_tokens),
        )


class OllamaProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        retry_base_s: float = 0.5,
    ):
        self.name = "ollama"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s

    def supports_multi_turn(self) -> bool:
        return True

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = [{"role": "user", "content": case.prompt}]
        return self.complete_messages(messages, case.tools, case.system or system_prompt, case=case)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        wire_msgs: list[dict[str, Any]] = []
        if system_prompt:
            wire_msgs.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = msg.get("role")
            if role == "tool":
                wire_msgs.append({"role": "tool", "content": msg.get("content", "")})
            else:
                wire_msgs.append({"role": role, "content": msg.get("content", "")})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": wire_msgs,
            "stream": False,
        }
        if self.temperature is not None:
            body["options"] = {"temperature": self.temperature}
        if tools:
            body["tools"] = tools

        parsed, elapsed_ms = _http_json_post(
            f"{self.base_url}/api/chat",
            {"Content-Type": "application/json"},
            body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_base_s=self.retry_base_s,
        )

        msg = parsed.get("message") or {}
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=dict(args)))

        prompt_tokens = int(parsed.get("prompt_eval_count") or 0)
        completion_tokens = int(parsed.get("eval_count") or 0)
        return ProviderResponse(
            content=str(msg.get("content") or ""),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=str(parsed.get("model") or self.model),
            cost_usd=0.0,
        )


class AnthropicProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.anthropic.com",
        api_key_env: str = "ANTHROPIC_API_KEY",
        temperature: float | None = None,
        max_tokens: int = 1024,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
    ):
        self.name = "anthropic"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        if not self.api_key and api_key_env and not _is_local_url(self.base_url):
            raise ValueError(f"environment variable {api_key_env} is not set")

    def supports_multi_turn(self) -> bool:
        return True

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = [{"role": "user", "content": case.prompt}]
        return self.complete_messages(messages, case.tools, case.system or system_prompt, case=case)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        wire_msgs: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("arguments", {}),
                        }
                    )
                wire_msgs.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id", "call_0"),
                    "content": str(msg.get("content", "")),
                }
                if wire_msgs and wire_msgs[-1]["role"] == "user" and isinstance(wire_msgs[-1]["content"], list):
                    wire_msgs[-1]["content"].append(block)
                else:
                    wire_msgs.append({"role": "user", "content": [block]})
            else:
                wire_msgs.append({"role": role, "content": str(msg.get("content", ""))})

        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": wire_msgs,
        }
        if system_prompt:
            body["system"] = system_prompt
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            anth_tools = []
            for t in tools:
                fn = t.get("function", t)
                anth_tools.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            body["tools"] = anth_tools

        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        parsed, elapsed_ms = _http_json_post(
            f"{self.base_url}/v1/messages",
            headers,
            body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_base_s=self.retry_base_s,
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in parsed.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                calls.append(
                    ToolCall(
                        name=str(block.get("name", "")),
                        arguments=dict(block.get("input") or {}),
                    )
                )

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        resp_model = str(parsed.get("model") or self.model)
        return ProviderResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(resp_model, prompt_tokens, completion_tokens),
        )


class GeminiProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
    ):
        self.name = "gemini"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        if not self.api_key and api_key_env and not _is_local_url(self.base_url):
            raise ValueError(f"environment variable {api_key_env} is not set")

    def supports_multi_turn(self) -> bool:
        return True

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = [{"role": "user", "content": case.prompt}]
        return self.complete_messages(messages, case.tools, case.system or system_prompt, case=case)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments", {})}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif role == "tool":
                try:
                    resp_obj = json.loads(str(msg.get("content", "{}")))
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except json.JSONDecodeError:
                    resp_obj = {"result": str(msg.get("content", ""))}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": str(msg.get("name", "tool")),
                                    "response": resp_obj,
                                }
                            }
                        ],
                    }
                )
            else:
                contents.append({"role": "user", "parts": [{"text": str(msg.get("content", ""))}]})

        body: dict[str, Any] = {"contents": contents}
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if self.temperature is not None:
            body["generationConfig"] = {"temperature": self.temperature}
        if tools:
            decls = []
            for t in tools:
                fn = t.get("function", t)
                decls.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            body["tools"] = [{"functionDeclarations": decls}]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        url = f"{self.base_url}/v1beta/models/{urllib.parse.quote(self.model, safe='')}:generateContent"
        parsed, elapsed_ms = _http_json_post(
            url,
            headers,
            body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_base_s=self.retry_base_s,
        )

        candidates = parsed.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise RuntimeError("Gemini response missing non-empty 'candidates'")
        content_obj = (candidates[0] or {}).get("content") or {}
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for part in content_obj.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if "text" in part:
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                calls.append(
                    ToolCall(
                        name=str(fc.get("name", "")),
                        arguments=dict(fc.get("args") or {}),
                    )
                )

        usage = parsed.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        resp_model = str(parsed.get("modelVersion") or self.model)
        return ProviderResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(resp_model, prompt_tokens, completion_tokens),
        )
