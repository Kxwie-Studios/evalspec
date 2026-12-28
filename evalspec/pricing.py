import json
from pathlib import Path
from typing import Any

# (input_per_1m_usd, output_per_1m_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "claude-opus-4-6": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-3-pro": (1.25, 10.00),
    "gemini-3-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
}


def load_pricing_file(path: str | Path) -> dict[str, tuple[float, float]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("pricing file must be a JSON object mapping model -> [in_per_1m, out_per_1m]")
    rates: dict[str, tuple[float, float]] = {}
    for k, v in raw.items():
        if isinstance(v, list) and len(v) == 2 and all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in v):
            rates[str(k).strip().lower()] = (float(v[0]), float(v[1]))
        elif isinstance(v, dict) and "input" in v and "output" in v:
            rates[str(k).strip().lower()] = (float(v["input"]), float(v["output"]))
        else:
            raise ValueError(f"invalid pricing entry for {k!r}: expected [in, out] or {{\"input\", \"output\"}}")
    return rates


def lookup_rates(
    model: str,
    custom_rates: dict[str, tuple[float, float]] | None = None,
) -> tuple[float, float] | None:
    norm = model.strip().lower()
    if "/" in norm:
        norm = norm.rsplit("/", 1)[-1]
    tables = [custom_rates, MODEL_PRICING_PER_1M]
    for table in tables:
        if not table:
            continue
        if norm in table:
            return table[norm]
        for key in sorted(table.keys(), key=len, reverse=True):
            if norm.startswith(key) and (len(norm) == len(key) or norm[len(key)] in "-_.:@"):
                return table[key]
    return None


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    custom_rates: dict[str, tuple[float, float]] | None = None,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> float:
    rates = lookup_rates(model, custom_rates=custom_rates)
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    cached = min(max(0, cached_tokens), max(0, prompt_tokens))
    uncached_in = max(0, prompt_tokens) - cached
    # Cached prompt tokens are billed at ~25% of standard input rate across major providers
    billable_out = max(0, completion_tokens) + max(0, reasoning_tokens)
    return (uncached_in * in_rate + cached * (in_rate * 0.25) + billable_out * out_rate) / 1_000_000.0
