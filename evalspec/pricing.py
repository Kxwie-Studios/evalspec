import json
from pathlib import Path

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
    *,
    cached_included_in_prompt: bool = True,
    cache_read_multiplier: float = 0.25,
    cache_creation_tokens: int = 0,
    cache_write_multiplier: float = 1.25,
) -> float:
    rates = lookup_rates(model, custom_rates=custom_rates)
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    pt = max(0, prompt_tokens)
    cached_read = max(0, cached_tokens)
    cached_write = max(0, cache_creation_tokens)
    if cached_included_in_prompt:
        cached_read = min(cached_read, pt)
        uncached_in = pt - cached_read
    else:
        uncached_in = pt
    billable_out = max(0, completion_tokens) + max(0, reasoning_tokens)
    total = (
        uncached_in * in_rate
        + cached_read * (in_rate * cache_read_multiplier)
        + cached_write * (in_rate * cache_write_multiplier)
        + billable_out * out_rate
    )
    return total / 1_000_000.0
