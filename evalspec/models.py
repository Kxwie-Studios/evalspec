from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    assertions: list[dict[str, Any]]
    system: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    mock_response: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvalSuite:
    name: str
    cases: list[EvalCase]
    system: str | None = None
    description: str = ""


@dataclass(frozen=True)
class AssertionResult:
    grader: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class TrialResult:
    trial: int
    passed: bool
    latency_ms: float
    total_tokens: int
    assertions: list[AssertionResult]
    output_preview: str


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "provider": self.provider,
            "model": self.model,
            "trials_per_case": self.trials_per_case,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": round(self.pass_rate, 4),
            "pass_at_k_rate": round(self.pass_at_k_rate, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "total_tokens": self.total_tokens,
            "cases": [
                {
                    "id": c.id,
                    "passed": c.passed,
                    "pass_rate": round(c.pass_rate, 4),
                    "pass_at_k": c.pass_at_k,
                    "avg_latency_ms": round(c.avg_latency_ms, 2),
                    "total_tokens": c.total_tokens,
                    "tags": c.tags,
                    "trials": [
                        {
                            "trial": t.trial,
                            "passed": t.passed,
                            "latency_ms": round(t.latency_ms, 2),
                            "total_tokens": t.total_tokens,
                            "output_preview": t.output_preview,
                            "assertions": [
                                {
                                    "grader": a.grader,
                                    "passed": a.passed,
                                    "detail": a.detail,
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
