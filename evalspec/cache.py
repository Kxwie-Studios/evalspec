import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .models import ProviderResponse, ToolCall


def make_cache_key(
    provider: str,
    model: str,
    temperature: float | None,
    system_prompt: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    trial: int,
    *,
    max_turns: int = 1,
    mock_tools: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    base_url: str = "",
    response_format: dict[str, Any] | None = None,
    mock_signature: Any = None,
) -> str:
    safe_mock_tools = {
        k: (f"<callable:{getattr(v, '__name__', 'fn')}>" if callable(v) else v)
        for k, v in (mock_tools or {}).items()
    }
    payload = {
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": messages,
        "tools": tools,
        "max_turns": max_turns,
        "mock_tools": safe_mock_tools,
        "response_format": response_format,
        "mock_signature": mock_signature,
        "trial": trial,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ResponseCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), timeout=10.0, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def get(self, key: str) -> ProviderResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM responses WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        data = json.loads(row[0])
        calls = [
            ToolCall(
                name=str(tc["name"]),
                arguments=dict(tc.get("arguments", {})),
                id=str(tc.get("id", "")),
            )
            for tc in data.get("tool_calls", [])
        ]
        return ProviderResponse(
            content=str(data.get("content", "")),
            tool_calls=calls,
            latency_ms=float(data.get("latency_ms", 0.0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            model=str(data.get("model", "")),
            cost_usd=float(data.get("cost_usd", 0.0)),
            turns=int(data.get("turns", 1)),
            cached=True,
            cached_tokens=int(data.get("cached_tokens", 0)),
            cache_creation_tokens=int(data.get("cache_creation_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            trace=list(data.get("trace", [])),
        )

    def put(self, key: str, provider: str, response: ProviderResponse) -> None:
        payload = json.dumps(
            {
                "content": response.content,
                "tool_calls": [
                    {
                        "name": tc.name,
                        "arguments": tc.arguments,
                        **({"id": tc.id} if tc.id else {}),
                    }
                    for tc in response.tool_calls
                ],
                "latency_ms": response.latency_ms,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "cached_tokens": response.cached_tokens,
                "cache_creation_tokens": response.cache_creation_tokens,
                "reasoning_tokens": response.reasoning_tokens,
                "model": response.model,
                "cost_usd": response.cost_usd,
                "turns": response.turns,
                "trace": response.trace,
            },
            separators=(",", ":"),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO responses (cache_key, provider, model, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, provider, response.model, payload, time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
