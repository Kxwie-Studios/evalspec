MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
}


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
            if norm.startswith(key):
                return table[key]
    return None


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    custom_rates: dict[str, tuple[float, float]] | None = None,
) -> float:
    rates = lookup_rates(model, custom_rates=custom_rates)
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    return (max(0, prompt_tokens) * in_rate + max(0, completion_tokens) * out_rate) / 1_000_000.0
