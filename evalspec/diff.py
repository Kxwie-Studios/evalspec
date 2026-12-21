from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DiffReport:
    suite: str
    baseline_model: str
    candidate_model: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    p50_latency_delta_ms: float
    regressions: list[str]
    improvements: list[str]
    unchanged_pass: int
    unchanged_fail: int


def diff_runs(baseline: dict[str, Any], candidate: dict[str, Any]) -> DiffReport:
    base_cases = {c["id"]: bool(c["passed"]) for c in baseline.get("cases", [])}
    cand_cases = {c["id"]: bool(c["passed"]) for c in candidate.get("cases", [])}

    regressions: list[str] = []
    improvements: list[str] = []
    unchanged_pass = 0
    unchanged_fail = 0

    for cid, cand_ok in cand_cases.items():
        if cid not in base_cases:
            continue
        base_ok = base_cases[cid]
        if base_ok and not cand_ok:
            regressions.append(cid)
        elif not base_ok and cand_ok:
            improvements.append(cid)
        elif cand_ok:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    base_rate = float(baseline.get("pass_rate", 0.0))
    cand_rate = float(candidate.get("pass_rate", 0.0))
    base_p50 = float(baseline.get("p50_latency_ms", 0.0))
    cand_p50 = float(candidate.get("p50_latency_ms", 0.0))

    return DiffReport(
        suite=str(candidate.get("suite", baseline.get("suite", "unknown"))),
        baseline_model=str(baseline.get("model", "baseline")),
        candidate_model=str(candidate.get("model", "candidate")),
        baseline_pass_rate=base_rate,
        candidate_pass_rate=cand_rate,
        pass_rate_delta=cand_rate - base_rate,
        p50_latency_delta_ms=cand_p50 - base_p50,
        regressions=regressions,
        improvements=improvements,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
    )
