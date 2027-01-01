import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from .models import EvalCase, ProviderResponse, ToolCall
from .providers import Provider


def _canonical_request_key(
    provider: str,
    model: str,
    system_prompt: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    response_format: dict[str, Any] | None,
) -> str:
    payload = {
        "provider": provider,
        "model": model,
        "system": system_prompt,
        "messages": messages,
        "tools": tools,
        "response_format": response_format,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _serialize_response(resp: ProviderResponse) -> dict[str, Any]:
    return {
        "content": resp.content,
        "tool_calls": [
            {
                "name": tc.name,
                "arguments": tc.arguments,
                **({"id": tc.id} if tc.id else {}),
                **({"thought_signature": tc.thought_signature} if tc.thought_signature else {}),
            }
            for tc in resp.tool_calls
        ],
        "latency_ms": round(resp.latency_ms, 2),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cached_tokens": resp.cached_tokens,
        "cache_creation_tokens": resp.cache_creation_tokens,
        "reasoning_tokens": resp.reasoning_tokens,
        "model": resp.model,
        "cost_usd": round(resp.cost_usd, 8),
        **({"ttft_ms": round(resp.ttft_ms, 2)} if resp.ttft_ms is not None else {}),
        **({"tokens_per_sec": round(resp.tokens_per_sec, 2)} if resp.tokens_per_sec is not None else {}),
    }


def _deserialize_response(data: dict[str, Any], default_model: str) -> ProviderResponse:
    calls = [
        ToolCall(
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
            id=str(tc.get("id", "")),
            thought_signature=str(tc.get("thought_signature", "")),
        )
        for tc in (data.get("tool_calls") or [])
    ]
    return ProviderResponse(
        content=str(data.get("content", "")),
        tool_calls=calls,
        latency_ms=float(data.get("latency_ms", 0.0)),
        prompt_tokens=int(data.get("prompt_tokens", 0)),
        completion_tokens=int(data.get("completion_tokens", 0)),
        model=str(data.get("model") or default_model),
        cost_usd=float(data.get("cost_usd", 0.0)),
        cached=True,
        cached_tokens=int(data.get("cached_tokens", 0)),
        cache_creation_tokens=int(data.get("cache_creation_tokens", 0)),
        reasoning_tokens=int(data.get("reasoning_tokens", 0)),
        ttft_ms=float(data["ttft_ms"]) if data.get("ttft_ms") is not None else None,
        tokens_per_sec=float(data["tokens_per_sec"]) if data.get("tokens_per_sec") is not None else None,
    )


class CassetteStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[str, list[dict[str, Any]]] = {}
        self._cursors: dict[str, int] = {}
        self._tool_entries: dict[str, list[dict[str, Any]]] = {}
        self._tool_cursors: dict[str, int] = {}
        self._discovered_tools: list[dict[str, Any]] = []
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("interactions"), dict):
                for k, v in raw["interactions"].items():
                    if isinstance(v, list):
                        self._entries[str(k)] = list(v)
            if isinstance(raw, dict) and isinstance(raw.get("tool_interactions"), dict):
                for k, v in raw["tool_interactions"].items():
                    if isinstance(v, list):
                        self._tool_entries[str(k)] = list(v)
            if isinstance(raw, dict) and isinstance(raw.get("discovered_tools"), list):
                self._discovered_tools = [t for t in raw["discovered_tools"] if isinstance(t, dict)]

    def record(self, key: str, meta: dict[str, Any], response: ProviderResponse) -> None:
        entry = {
            "request": meta,
            "response": _serialize_response(response),
        }
        with self._lock:
            self._entries.setdefault(key, []).append(entry)

    def record_tool(self, key: str, meta: dict[str, Any], output: str) -> None:
        entry = {"request": meta, "output": output}
        with self._lock:
            self._tool_entries.setdefault(key, []).append(entry)

    def replay(self, key: str, default_model: str) -> ProviderResponse | None:
        with self._lock:
            bucket = self._entries.get(key)
            if not bucket:
                return None
            idx = self._cursors.get(key, 0)
            chosen = bucket[min(idx, len(bucket) - 1)]
            self._cursors[key] = idx + 1
            return _deserialize_response(chosen["response"], default_model)

    def replay_tool(self, key: str) -> str | None:
        with self._lock:
            bucket = self._tool_entries.get(key)
            if not bucket:
                return None
            idx = self._tool_cursors.get(key, 0)
            chosen = bucket[min(idx, len(bucket) - 1)]
            self._tool_cursors[key] = idx + 1
            return str(chosen.get("output", ""))

    def record_discovered_tools(self, tools: list[dict[str, Any]]) -> None:
        with self._lock:
            seen = {str((t.get("function") or t).get("name", "")) for t in self._discovered_tools}
            for t in tools:
                name = str((t.get("function") or t).get("name", ""))
                if name and name not in seen:
                    self._discovered_tools.append(t)
                    seen.add(name)

    def replay_discovered_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._discovered_tools)

    def save(self) -> None:
        with self._lock:
            ordered = {k: self._entries[k] for k in sorted(self._entries.keys())}
            doc: dict[str, Any] = {"format": "evalspec-cassette-v1", "interactions": ordered}
            if self._tool_entries:
                doc["tool_interactions"] = {k: self._tool_entries[k] for k in sorted(self._tool_entries.keys())}
            if self._discovered_tools:
                doc["discovered_tools"] = self._discovered_tools
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(self.path)


class RecordingProvider(Provider):
    def __init__(self, inner: Provider, store: CassetteStore) -> None:
        self._inner = inner
        self._store = store
        self.name = inner.name
        self.model = inner.model
        self.temperature = inner.temperature
        self.max_tokens = inner.max_tokens
        self.base_url = inner.base_url
        self.custom_rates = inner.custom_rates

    def supports_multi_turn(self) -> bool:
        return self._inner.supports_multi_turn()

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        messages = [{"role": "user", "content": case.prompt}]
        sys_msg = case.system or system_prompt
        key = _canonical_request_key(self.name, self.model, sys_msg, messages, case.tools, case.response_format)
        resp = self._inner.complete(case, system_prompt)
        self._store.record(
            key,
            {"provider": self.name, "model": self.model, "case_id": case.id, "turns": 1},
            resp,
        )
        return resp

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        rf = case.response_format if case is not None else None
        key = _canonical_request_key(self.name, self.model, system_prompt, messages, tools, rf)
        resp = self._inner.complete_messages(messages, tools, system_prompt, case=case)
        self._store.record(
            key,
            {
                "provider": self.name,
                "model": self.model,
                "case_id": case.id if case is not None else "inline",
                "message_count": len(messages),
            },
            resp,
        )
        return resp


class ReplayProvider(Provider):
    def __init__(
        self,
        store: CassetteStore,
        *,
        source_provider: str = "",
        model: str = "replay",
        strict: bool = True,
        fallback: Provider | None = None,
        update: bool = False,
    ) -> None:
        self._store = store
        self._source_provider = source_provider
        self._strict = strict
        self._fallback = fallback
        self._update = update
        self.name = "replay"
        self.model = model
        self.temperature = None
        self.max_tokens = None

    def supports_multi_turn(self) -> bool:
        return True

    def _lookup(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None,
    ) -> ProviderResponse:
        rf = case.response_format if case is not None else None
        providers_to_try = [self._source_provider] if self._source_provider else [
            "openai", "openai-responses", "anthropic", "gemini", "ollama", "mock", "replay"
        ]
        for pname in providers_to_try:
            key = _canonical_request_key(pname, self.model, system_prompt, messages, tools, rf)
            hit = self._store.replay(key, self.model)
            if hit is not None:
                return hit
        if self._update and self._fallback is not None:
            resp = self._fallback.complete_messages(messages, tools, system_prompt, case=case)
            key = _canonical_request_key(self._fallback.name, self._fallback.model, system_prompt, messages, tools, rf)
            self._store.record(
                key,
                {
                    "provider": self._fallback.name,
                    "model": self._fallback.model,
                    "case_id": case.id if case is not None else "inline",
                    "message_count": len(messages),
                },
                resp,
            )
            return resp
        if self._strict:
            cid = case.id if case is not None else "inline"
            raise RuntimeError(f"cassette miss for case '{cid}' (model={self.model})")
        return ProviderResponse(content="", model=self.model, cached=True)

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        return self._lookup([{"role": "user", "content": case.prompt}], case.tools, case.system or system_prompt, case)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str | None,
        case: EvalCase | None = None,
    ) -> ProviderResponse:
        return self._lookup(messages, tools, system_prompt, case)


class RateLimiter:
    def __init__(self, max_rpm: float) -> None:
        self.max_rpm = max(0.0, float(max_rpm))
        self._interval = 60.0 / self.max_rpm if self.max_rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0.0:
                self._next_allowed += self._interval
            else:
                self._next_allowed = now + self._interval
                wait = 0.0
        if wait > 0.0:
            time.sleep(wait)
