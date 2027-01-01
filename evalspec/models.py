from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    thought_signature: str = ""


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    cost_usd: float = 0.0
    turns: int = 1
    cached: bool = False
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    assertions: list[dict[str, Any]]
    system: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    mock_response: dict[str, Any] | None = None
    mock_tools: dict[str, Any] = field(default_factory=dict)
    command_tools: dict[str, Any] = field(default_factory=dict)
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    max_turns: int = 1
    response_format: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvalSuite:
    name: str
    cases: list[EvalCase]
    system: str | None = None
    description: str = ""
    dataset_source: str | None = None
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    command_tools: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AssertionResult:
    grader: str
    passed: bool
    detail: str
    score: float | None = None
    judge_tokens: int = 0
    judge_cost_usd: float = 0.0


@dataclass(frozen=True)
class TrialResult:
    trial: int
    passed: bool
    latency_ms: float
    total_tokens: int
    assertions: list[AssertionResult]
    output_preview: str
    output: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: list[ToolCall] = field(default_factory=list)
    turns: int = 1
    cached: bool = False
    error: str | None = None
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    judge_tokens: int = 0
    judge_cost_usd: float = 0.0
    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CaseResult:
    id: str
    passed: bool
    pass_rate: float
    pass_at_k: bool
    avg_latency_ms: float
    total_tokens: int
    trials: list[TrialResult]
    tags: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    judge_tokens: int = 0
    judge_cost_usd: float = 0.0


@dataclass(frozen=True)
class SuiteResult:
    suite: str
    provider: str
    model: str
    trials_per_case: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    pass_at_k_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    cases: list[CaseResult]
    mean_trial_pass_rate: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    cached_trials: int = 0
    error_trials: int = 0
    judge_tokens: int = 0
    judge_cost_usd: float = 0.0
    p50_ttft_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "provider": self.provider,
            "model": self.model,
            "trials_per_case": self.trials_per_case,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": round(self.pass_rate, 4),
            "pass_pow_k_rate": round(self.pass_rate, 4),
            "mean_trial_pass_rate": round(self.mean_trial_pass_rate, 4),
            "pass_at_k_rate": round(self.pass_at_k_rate, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            **({"p50_ttft_ms": round(self.p50_ttft_ms, 2)} if self.p50_ttft_ms is not None else {}),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "judge_tokens": self.judge_tokens,
            "judge_cost_usd": round(self.judge_cost_usd, 6),
            "cached_trials": self.cached_trials,
            "error_trials": self.error_trials,
            "cases": [
                {
                    "id": c.id,
                    "passed": c.passed,
                    "pass_rate": round(c.pass_rate, 4),
                    "pass_at_k": c.pass_at_k,
                    "avg_latency_ms": round(c.avg_latency_ms, 2),
                    "prompt_tokens": c.prompt_tokens,
                    "completion_tokens": c.completion_tokens,
                    "total_tokens": c.total_tokens,
                    "total_cost_usd": round(c.total_cost_usd, 6),
                    "judge_tokens": c.judge_tokens,
                    "judge_cost_usd": round(c.judge_cost_usd, 6),
                    "tags": c.tags,
                    "trials": [
                        {
                            "trial": t.trial,
                            "passed": t.passed,
                            "latency_ms": round(t.latency_ms, 2),
                            **({"ttft_ms": round(t.ttft_ms, 2)} if t.ttft_ms is not None else {}),
                            **({"tokens_per_sec": round(t.tokens_per_sec, 2)} if t.tokens_per_sec is not None else {}),
                            "prompt_tokens": t.prompt_tokens,
                            "completion_tokens": t.completion_tokens,
                            "cached_tokens": t.cached_tokens,
                            "cache_creation_tokens": t.cache_creation_tokens,
                            "reasoning_tokens": t.reasoning_tokens,
                            "total_tokens": t.total_tokens,
                            "cost_usd": round(t.cost_usd, 6),
                            "judge_tokens": t.judge_tokens,
                            "judge_cost_usd": round(t.judge_cost_usd, 6),
                            "turns": t.turns,
                            "cached": t.cached,
                            "error": t.error,
                            "output": t.output,
                            "output_preview": t.output_preview,
                            "tool_calls": [
                                {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                    **({"id": tc.id} if tc.id else {}),
                                }
                                for tc in t.tool_calls
                            ],
                            "trace": t.trace,
                            "assertions": [
                                {
                                    "grader": a.grader,
                                    "passed": a.passed,
                                    "detail": a.detail,
                                    **({"score": round(a.score, 4)} if a.score is not None else {}),
                                }
                                for a in t.assertions
                            ],
                        }
                        for t in c.trials
                    ],
                }
                for c in self.cases
            ],
        }


@dataclass(frozen=True)
class MatrixEntry:
    label: str
    result: SuiteResult


@dataclass(frozen=True)
class MatrixResult:
    suite: str
    trials_per_case: int
    entries: list[MatrixEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "trials_per_case": self.trials_per_case,
            "entries": [
                {"label": e.label, "result": e.result.to_dict()}
                for e in self.entries
            ],
        }
