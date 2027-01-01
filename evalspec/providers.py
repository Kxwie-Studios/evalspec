import email.utils
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from .models import EvalCase, ProviderResponse, ToolCall
from .pricing import estimate_cost_usd

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504, 529}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid HTTP(S) base URL: {url!r}")
    return url.rstrip("/")


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        return min(30.0, max(0.05, float(raw)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(30.0, max(0.05, delta))
    except (TypeError, ValueError):
        return None


def _retry_delay(retry_base_s: float, attempt: int, retry_after: str | None = None) -> float:
    parsed = _parse_retry_after(retry_after)
    if parsed is not None:
        return parsed
    cap = min(30.0, retry_base_s * (2 ** attempt))
    return random.uniform(cap * 0.5, cap)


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
                time.sleep(_retry_delay(retry_base_s, attempt, retry_after))
                attempt += 1
                continue
            raise RuntimeError(f"provider HTTP {status_code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            if attempt < max_retries:
                time.sleep(_retry_delay(retry_base_s, attempt))
                attempt += 1
                continue
            raise RuntimeError(f"provider network error: {err}") from err


def _http_sse_post(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
) -> tuple[list[dict[str, Any]], float, float | None]:
    data = json.dumps(body).encode("utf-8")
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        started = time.perf_counter()
        events: list[dict[str, Any]] = []
        ttft_ms: float | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        payload_str = line[5:].strip()
                        if not payload_str or payload_str == "[DONE]":
                            continue
                    elif line.startswith("{"):
                        payload_str = line
                    else:
                        continue
                    try:
                        obj = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000.0
                        events.append(obj)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return events, elapsed_ms, ttft_ms
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            retry_after = err.headers.get("Retry-After") if err.headers else None
            status_code = err.code
            err.close()
            if status_code in _RETRYABLE_STATUSES and attempt < max_retries:
                time.sleep(_retry_delay(retry_base_s, attempt, retry_after))
                attempt += 1
                continue
            raise RuntimeError(f"provider HTTP {status_code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            if attempt < max_retries:
                time.sleep(_retry_delay(retry_base_s, attempt))
                attempt += 1
                continue
            raise RuntimeError(f"provider network error: {err}") from err


def _calc_tps(completion_tokens: int, elapsed_ms: float, ttft_ms: float | None) -> float | None:
    if completion_tokens <= 0 or elapsed_ms <= 0:
        return None
    gen_ms = elapsed_ms - (ttft_ms or 0.0)
    secs = (gen_ms if gen_ms > 1.0 else elapsed_ms) / 1000.0
    return round(completion_tokens / secs, 2) if secs > 0 else None


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            loaded = json.loads(raw_args) if raw_args.strip() else {}
            return loaded if isinstance(loaded, dict) else {"__value__": loaded}
        except json.JSONDecodeError as err:
            return {"__raw_arguments__": raw_args, "__parse_error__": str(err)}
    return {}


class Provider(ABC):
    name: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    base_url: str = ""
    custom_rates: dict[str, tuple[float, float]] | None = None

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
    def __init__(
        self,
        fixtures: dict[str, dict[str, Any]] | None = None,
        model: str = "mock-v1",
        custom_rates: dict[str, tuple[float, float]] | None = None,
    ):
        self.name = "mock"
        self.model = model
        self.temperature = 0.0
        self.custom_rates = custom_rates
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
            ToolCall(
                name=str(tc["name"]),
                arguments=dict(tc.get("arguments", {})),
                id=str(tc.get("id", "")),
            )
            for tc in raw_calls
        ]
        content = str(payload.get("content", ""))
        prompt_tokens = int(payload.get("prompt_tokens", max(8, len(case.prompt) // 4)))
        completion_tokens = int(payload.get("completion_tokens", max(4, len(content) // 4)))
        cached_tokens = int(payload.get("cached_tokens", 0))
        reasoning_tokens = int(payload.get("reasoning_tokens", 0))
        cost = float(
            payload.get(
                "cost_usd",
                estimate_cost_usd(
                    self.model,
                    prompt_tokens,
                    completion_tokens,
                    custom_rates=self.custom_rates,
                    cached_tokens=cached_tokens,
                    reasoning_tokens=reasoning_tokens,
                ),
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
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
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
        max_tokens: int | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
        custom_rates: dict[str, tuple[float, float]] | None = None,
        stream: bool = False,
    ):
        self.name = "openai"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.custom_rates = custom_rates
        self.stream = bool(stream)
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
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if tools:
            body["tools"] = tools
        if case is not None and case.response_format:
            body["response_format"] = case.response_format

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if self.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            events, elapsed_ms, ttft_ms = _http_sse_post(
                f"{self.base_url}/chat/completions",
                headers,
                body,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                retry_base_s=self.retry_base_s,
            )
            content_parts: list[str] = []
            tc_acc: dict[int, dict[str, str]] = {}
            usage: dict[str, Any] = {}
            resp_model = self.model
            for ev in events:
                if ev.get("model"):
                    resp_model = str(ev["model"])
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        content_parts.append(delta["content"])
                    for raw_tc in delta.get("tool_calls") or []:
                        if not isinstance(raw_tc, dict):
                            continue
                        idx = int(raw_tc.get("index", 0))
                        slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if raw_tc.get("id"):
                            slot["id"] = str(raw_tc["id"])
                        fn = raw_tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
            content = "".join(content_parts)
            calls = [
                ToolCall(
                    name=tc_acc[i]["name"],
                    arguments=_parse_tool_args(tc_acc[i]["arguments"]),
                    id=tc_acc[i]["id"],
                )
                for i in sorted(tc_acc.keys())
                if tc_acc[i]["name"]
            ]
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or max(0, len(content) // 4))
            cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            return ProviderResponse(
                content=content,
                tool_calls=calls,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=resp_model,
                cost_usd=estimate_cost_usd(
                    resp_model,
                    prompt_tokens,
                    completion_tokens,
                    custom_rates=self.custom_rates,
                    cached_tokens=cached_tokens,
                    cache_read_multiplier=0.50,
                ),
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                ttft_ms=ttft_ms,
                tokens_per_sec=_calc_tps(completion_tokens, elapsed_ms, ttft_ms),
            )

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
            calls.append(
                ToolCall(
                    name=str(fn.get("name", "")),
                    arguments=_parse_tool_args(fn.get("arguments", "{}")),
                    id=str(raw_tc.get("id", "")),
                )
            )

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        resp_model = str(parsed.get("model") or self.model)
        return ProviderResponse(
            content=content,
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(
                resp_model,
                prompt_tokens,
                completion_tokens,
                custom_rates=self.custom_rates,
                cached_tokens=cached_tokens,
                cache_read_multiplier=0.50,
            ),
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )


class OpenAIResponsesProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
        custom_rates: dict[str, tuple[float, float]] | None = None,
    ):
        self.name = "openai-responses"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.custom_rates = custom_rates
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
        items: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant":
                if msg.get("content"):
                    items.append({"role": "assistant", "content": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments", {})),
                        }
                    )
            elif role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.get("tool_call_id", "call_0"),
                        "output": str(msg.get("content", "")),
                    }
                )
            else:
                items.append({"role": role or "user", "content": str(msg.get("content", ""))})

        body: dict[str, Any] = {"model": self.model, "input": items}
        if system_prompt:
            body["instructions"] = system_prompt
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_output_tokens"] = self.max_tokens
        if tools:
            resp_tools = []
            for t in tools:
                fn = t.get("function", t)
                resp_tools.append(
                    {
                        "type": "function",
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            body["tools"] = resp_tools
        if case is not None and case.response_format:
            body["text"] = {"format": case.response_format}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        parsed, elapsed_ms = _http_json_post(
            f"{self.base_url}/responses",
            headers,
            body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_base_s=self.retry_base_s,
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        if isinstance(parsed.get("output_text"), str) and parsed["output_text"]:
            text_parts.append(parsed["output_text"])
        for out_item in parsed.get("output") or []:
            if not isinstance(out_item, dict):
                continue
            otype = out_item.get("type")
            if otype == "message" and not text_parts:
                for block in out_item.get("content") or []:
                    if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                        text_parts.append(str(block.get("text", "")))
            elif otype == "function_call":
                calls.append(
                    ToolCall(
                        name=str(out_item.get("name", "")),
                        arguments=_parse_tool_args(out_item.get("arguments", "{}")),
                        id=str(out_item.get("call_id") or out_item.get("id") or ""),
                    )
                )

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        cached_tokens = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning_tokens = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        resp_model = str(parsed.get("model") or self.model)
        return ProviderResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(
                resp_model,
                prompt_tokens,
                completion_tokens,
                custom_rates=self.custom_rates,
                cached_tokens=cached_tokens,
                cache_read_multiplier=0.50,
            ),
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )


class OllamaProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        retry_base_s: float = 0.5,
        custom_rates: dict[str, tuple[float, float]] | None = None,
        stream: bool = False,
    ):
        self.name = "ollama"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.custom_rates = custom_rates
        self.stream = bool(stream)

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
                        "content": str(msg.get("content") or ""),
                        "tool_calls": [
                            {
                                "function": {
                                    "name": tc["name"],
                                    "arguments": tc.get("arguments", {}),
                                }
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                tool_entry: dict[str, Any] = {"role": "tool", "content": str(msg.get("content", ""))}
                if msg.get("name"):
                    tool_entry["tool_name"] = str(msg["name"])
                wire_msgs.append(tool_entry)
            else:
                wire_msgs.append({"role": role, "content": str(msg.get("content", ""))})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": wire_msgs,
            "stream": False,
        }
        options: dict[str, Any] = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.max_tokens is not None:
            options["num_predict"] = self.max_tokens
        if options:
            body["options"] = options
        if tools:
            body["tools"] = tools

        if self.stream:
            body["stream"] = True
            events, elapsed_ms, ttft_ms = _http_sse_post(
                f"{self.base_url}/api/chat",
                {"Content-Type": "application/json"},
                body,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                retry_base_s=self.retry_base_s,
            )
            parts: list[str] = []
            calls: list[ToolCall] = []
            prompt_tokens = 0
            completion_tokens = 0
            resp_model = self.model
            for ev in events:
                if ev.get("model"):
                    resp_model = str(ev["model"])
                msg = ev.get("message") or {}
                if isinstance(msg.get("content"), str) and msg["content"]:
                    parts.append(msg["content"])
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    calls.append(
                        ToolCall(
                            name=str(fn.get("name", "")),
                            arguments=_parse_tool_args(fn.get("arguments", {})),
                            id=str(tc.get("id", "")),
                        )
                    )
                if ev.get("prompt_eval_count"):
                    prompt_tokens = int(ev["prompt_eval_count"])
                if ev.get("eval_count"):
                    completion_tokens = int(ev["eval_count"])
            content = "".join(parts)
            return ProviderResponse(
                content=content,
                tool_calls=calls,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=resp_model,
                cost_usd=0.0,
                ttft_ms=ttft_ms,
                tokens_per_sec=_calc_tps(completion_tokens or max(1, len(content) // 4), elapsed_ms, ttft_ms),
            )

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
            calls.append(
                ToolCall(
                    name=str(fn.get("name", "")),
                    arguments=_parse_tool_args(fn.get("arguments", {})),
                    id=str(tc.get("id", "")),
                )
            )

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
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
        custom_rates: dict[str, tuple[float, float]] | None = None,
        stream: bool = False,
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
        self.custom_rates = custom_rates
        self.stream = bool(stream)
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
            "max_tokens": self.max_tokens or 2048,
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

        if self.stream:
            body["stream"] = True
            events, elapsed_ms, ttft_ms = _http_sse_post(
                f"{self.base_url}/v1/messages",
                headers,
                body,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                retry_base_s=self.retry_base_s,
            )
            text_parts: list[str] = []
            tool_blocks: dict[int, dict[str, str]] = {}
            uncached_input = 0
            cached_tokens = 0
            cache_creation_tokens = 0
            completion_tokens = 0
            resp_model = self.model
            for ev in events:
                etype = ev.get("type")
                if etype == "message_start":
                    m = ev.get("message") or {}
                    if m.get("model"):
                        resp_model = str(m["model"])
                    u = m.get("usage") or {}
                    uncached_input = int(u.get("input_tokens") or 0)
                    cached_tokens = int(u.get("cache_read_input_tokens") or 0)
                    cache_creation_tokens = int(u.get("cache_creation_input_tokens") or 0)
                elif etype == "content_block_start":
                    cb = ev.get("content_block") or {}
                    if cb.get("type") == "tool_use":
                        idx = int(ev.get("index", 0))
                        tool_blocks[idx] = {
                            "id": str(cb.get("id", "")),
                            "name": str(cb.get("name", "")),
                            "input": "",
                        }
                elif etype == "content_block_delta":
                    delta = ev.get("delta") or {}
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        text_parts.append(str(delta.get("text", "")))
                    elif dtype == "input_json_delta":
                        idx = int(ev.get("index", 0))
                        if idx in tool_blocks:
                            tool_blocks[idx]["input"] += str(delta.get("partial_json", ""))
                elif etype == "message_delta":
                    u = ev.get("usage") or {}
                    if u.get("output_tokens") is not None:
                        completion_tokens = int(u["output_tokens"])
            calls = [
                ToolCall(
                    name=tool_blocks[i]["name"],
                    arguments=_parse_tool_args(tool_blocks[i]["input"] or "{}"),
                    id=tool_blocks[i]["id"],
                )
                for i in sorted(tool_blocks.keys())
                if tool_blocks[i]["name"]
            ]
            prompt_tokens = uncached_input + cached_tokens + cache_creation_tokens
            content = "".join(text_parts)
            return ProviderResponse(
                content=content,
                tool_calls=calls,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=resp_model,
                cost_usd=estimate_cost_usd(
                    resp_model,
                    uncached_input,
                    completion_tokens,
                    custom_rates=self.custom_rates,
                    cached_tokens=cached_tokens,
                    cached_included_in_prompt=False,
                    cache_read_multiplier=0.10,
                    cache_creation_tokens=cache_creation_tokens,
                    cache_write_multiplier=1.25,
                ),
                cached_tokens=cached_tokens,
                cache_creation_tokens=cache_creation_tokens,
                ttft_ms=ttft_ms,
                tokens_per_sec=_calc_tps(completion_tokens or max(1, len(content) // 4), elapsed_ms, ttft_ms),
            )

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
                        id=str(block.get("id", "")),
                    )
                )

        usage = parsed.get("usage") or {}
        uncached_input = int(usage.get("input_tokens") or 0)
        cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
        cache_creation_tokens = int(usage.get("cache_creation_input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        prompt_tokens = uncached_input + cached_tokens + cache_creation_tokens
        resp_model = str(parsed.get("model") or self.model)
        return ProviderResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(
                resp_model,
                uncached_input,
                completion_tokens,
                custom_rates=self.custom_rates,
                cached_tokens=cached_tokens,
                cached_included_in_prompt=False,
                cache_read_multiplier=0.10,
                cache_creation_tokens=cache_creation_tokens,
                cache_write_multiplier=1.25,
            ),
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )


class GeminiProvider(Provider):
    def __init__(
        self,
        model: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
        custom_rates: dict[str, tuple[float, float]] | None = None,
        stream: bool = False,
    ):
        self.name = "gemini"
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.custom_rates = custom_rates
        self.stream = bool(stream)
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
                    part: dict[str, Any] = {"functionCall": {"name": tc["name"], "args": tc.get("arguments", {})}}
                    if tc.get("thought_signature"):
                        part["thoughtSignature"] = tc["thought_signature"]
                    parts.append(part)
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif role == "tool":
                try:
                    resp_obj = json.loads(str(msg.get("content", "{}")))
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except json.JSONDecodeError:
                    resp_obj = {"result": str(msg.get("content", ""))}
                fn_resp_part = {
                    "functionResponse": {
                        "name": str(msg.get("name", "tool")),
                        "response": resp_obj,
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and isinstance(contents[-1].get("parts"), list)
                    and contents[-1]["parts"]
                    and "functionResponse" in contents[-1]["parts"][0]
                ):
                    contents[-1]["parts"].append(fn_resp_part)
                else:
                    contents.append({"role": "user", "parts": [fn_resp_part]})
            else:
                contents.append({"role": "user", "parts": [{"text": str(msg.get("content", ""))}]})

        body: dict[str, Any] = {"contents": contents}
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        gen_cfg: dict[str, Any] = {}
        if self.temperature is not None:
            gen_cfg["temperature"] = self.temperature
        if self.max_tokens is not None:
            gen_cfg["maxOutputTokens"] = self.max_tokens
        if case is not None and case.response_format:
            if case.response_format.get("type") == "json_object":
                gen_cfg["responseMimeType"] = "application/json"
            elif isinstance(case.response_format.get("schema"), dict):
                gen_cfg["responseMimeType"] = "application/json"
                gen_cfg["responseSchema"] = case.response_format["schema"]
        if gen_cfg:
            body["generationConfig"] = gen_cfg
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

        if self.stream:
            url = f"{self.base_url}/v1beta/models/{urllib.parse.quote(self.model, safe='')}:streamGenerateContent?alt=sse"
            events, elapsed_ms, ttft_ms = _http_sse_post(
                url,
                headers,
                body,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                retry_base_s=self.retry_base_s,
            )
            text_parts: list[str] = []
            calls: list[ToolCall] = []
            usage: dict[str, Any] = {}
            resp_model = self.model
            for ev in events:
                if ev.get("modelVersion"):
                    resp_model = str(ev["modelVersion"])
                if isinstance(ev.get("usageMetadata"), dict):
                    usage = ev["usageMetadata"]
                cands = ev.get("candidates") or []
                if cands and isinstance(cands[0], dict):
                    content_obj = cands[0].get("content") or {}
                    for part in content_obj.get("parts") or []:
                        if not isinstance(part, dict):
                            continue
                        if "text" in part and not part.get("thought"):
                            text_parts.append(str(part["text"]))
                        if "functionCall" in part:
                            fc = part["functionCall"] or {}
                            calls.append(
                                ToolCall(
                                    name=str(fc.get("name", "")),
                                    arguments=dict(fc.get("args") or {}),
                                    id=str(fc.get("id", "")),
                                    thought_signature=str(part.get("thoughtSignature") or ""),
                                )
                            )
            prompt_tokens = int(usage.get("promptTokenCount") or 0)
            completion_tokens = int(usage.get("candidatesTokenCount") or 0)
            reasoning_tokens = int(usage.get("thoughtsTokenCount") or 0)
            cached_tokens = int(usage.get("cachedContentTokenCount") or 0)
            content = "".join(text_parts)
            return ProviderResponse(
                content=content,
                tool_calls=calls,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=resp_model,
                cost_usd=estimate_cost_usd(
                    resp_model,
                    prompt_tokens,
                    completion_tokens,
                    custom_rates=self.custom_rates,
                    cached_tokens=cached_tokens,
                    reasoning_tokens=reasoning_tokens,
                ),
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                ttft_ms=ttft_ms,
                tokens_per_sec=_calc_tps(completion_tokens or max(1, len(content) // 4), elapsed_ms, ttft_ms),
            )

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
            if "text" in part and not part.get("thought"):
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                calls.append(
                    ToolCall(
                        name=str(fc.get("name", "")),
                        arguments=dict(fc.get("args") or {}),
                        id=str(fc.get("id", "")),
                        thought_signature=str(part.get("thoughtSignature") or ""),
                    )
                )

        usage = parsed.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        reasoning_tokens = int(usage.get("thoughtsTokenCount") or 0)
        cached_tokens = int(usage.get("cachedContentTokenCount") or 0)
        resp_model = str(parsed.get("modelVersion") or self.model)
        return ProviderResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=calls,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=resp_model,
            cost_usd=estimate_cost_usd(
                resp_model,
                prompt_tokens,
                completion_tokens,
                custom_rates=self.custom_rates,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
            ),
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )
