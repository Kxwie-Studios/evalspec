import math
from dataclasses import dataclass, field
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
    added_cases: list[str] = field(default_factory=list)
    removed_cases: list[str] = field(default_factory=list)
    partial_regressions: list[str] = field(default_factory=list)
    partial_improvements: list[str] = field(default_factory=list)
    mean_trial_pass_rate_delta: float = 0.0
    total_tokens_delta: int = 0
    total_cost_delta_usd: float = 0.0
    mcnemar_p_value: float = 1.0
    case_deltas: list[dict[str, Any]] = field(default_factory=list)


def _case_rate(case: dict[str, Any]) -> float:
    if "pass_rate" in case:
        return float(case["pass_rate"])
    return 1.0 if bool(case.get("passed")) else 0.0


def _exact_mcnemar_p_value(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def diff_runs(baseline: dict[str, Any], candidate: dict[str, Any]) -> DiffReport:
    if not isinstance(baseline, dict) or not isinstance(candidate, dict):
        raise ValueError("baseline and candidate reports must be JSON objects")
    base_map = {str(c["id"]): c for c in baseline.get("cases", []) if isinstance(c, dict) and "id" in c}
    cand_map = {str(c["id"]): c for c in candidate.get("cases", []) if isinstance(c, dict) and "id" in c}

    regressions: list[str] = []
    improvements: list[str] = []
    partial_regressions: list[str] = []
    partial_improvements: list[str] = []
    added_cases: list[str] = []
    removed_cases: list[str] = []
    unchanged_pass = 0
    unchanged_fail = 0
    case_deltas: list[dict[str, Any]] = []

    ordered_ids = list(cand_map.keys()) + [cid for cid in base_map.keys() if cid not in cand_map]
    for cid in ordered_ids:
        b = base_map.get(cid)
        c = cand_map.get(cid)
        if b is None and c is not None:
            added_cases.append(cid)
            case_deltas.append(
                {
                    "id": cid,
                    "status": "added",
                    "baseline_passed": None,
                    "candidate_passed": bool(c.get("passed")),
                    "baseline_pass_rate": None,
                    "candidate_pass_rate": round(_case_rate(c), 4),
                    "latency_delta_ms": round(float(c.get("avg_latency_ms", 0.0)), 2),
                    "tokens_delta": int(c.get("total_tokens", 0)),
                    "cost_delta_usd": round(float(c.get("total_cost_usd", 0.0)), 6),
                }
            )
            continue
        if c is None and b is not None:
            removed_cases.append(cid)
            case_deltas.append(
                {
                    "id": cid,
                    "status": "removed",
                    "baseline_passed": bool(b.get("passed")),
                    "candidate_passed": None,
                    "baseline_pass_rate": round(_case_rate(b), 4),
                    "candidate_pass_rate": None,
                    "latency_delta_ms": round(-float(b.get("avg_latency_ms", 0.0)), 2),
                    "tokens_delta": -int(b.get("total_tokens", 0)),
                    "cost_delta_usd": round(-float(b.get("total_cost_usd", 0.0)), 6),
                }
            )
            continue

        assert b is not None and c is not None
        base_ok = bool(b.get("passed"))
        cand_ok = bool(c.get("passed"))
        base_r = _case_rate(b)
        cand_r = _case_rate(c)

        if base_ok and not cand_ok:
            regressions.append(cid)
            status = "regression"
        elif not base_ok and cand_ok:
            improvements.append(cid)
            status = "improvement"
        elif cand_r < base_r - 1e-9:
            partial_regressions.append(cid)
            status = "partial_regression"
        elif cand_r > base_r + 1e-9:
            partial_improvements.append(cid)
            status = "partial_improvement"
        elif cand_ok:
            unchanged_pass += 1
            status = "unchanged_pass"
        else:
            unchanged_fail += 1
            status = "unchanged_fail"

        case_deltas.append(
            {
                "id": cid,
                "status": status,
                "baseline_passed": base_ok,
                "candidate_passed": cand_ok,
                "baseline_pass_rate": round(base_r, 4),
                "candidate_pass_rate": round(cand_r, 4),
                "latency_delta_ms": round(
                    float(c.get("avg_latency_ms", 0.0)) - float(b.get("avg_latency_ms", 0.0)), 2
                ),
                "tokens_delta": int(c.get("total_tokens", 0)) - int(b.get("total_tokens", 0)),
                "cost_delta_usd": round(
                    float(c.get("total_cost_usd", 0.0)) - float(b.get("total_cost_usd", 0.0)), 6
                ),
            }
        )

    base_rate = float(baseline.get("pass_rate", 0.0))
    cand_rate = float(candidate.get("pass_rate", 0.0))
    base_mean = float(baseline.get("mean_trial_pass_rate", base_rate))
    cand_mean = float(candidate.get("mean_trial_pass_rate", cand_rate))
    base_p50 = float(baseline.get("p50_latency_ms", 0.0))
    cand_p50 = float(candidate.get("p50_latency_ms", 0.0))
    base_toks = int(baseline.get("total_tokens", 0))
    cand_toks = int(candidate.get("total_tokens", 0))
    base_cost = float(baseline.get("total_cost_usd", 0.0))
    cand_cost = float(candidate.get("total_cost_usd", 0.0))
    p_val = _exact_mcnemar_p_value(len(regressions), len(improvements))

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
        added_cases=added_cases,
        removed_cases=removed_cases,
        partial_regressions=partial_regressions,
        partial_improvements=partial_improvements,
        mean_trial_pass_rate_delta=cand_mean - base_mean,
        total_tokens_delta=cand_toks - base_toks,
        total_cost_delta_usd=cand_cost - base_cost,
        mcnemar_p_value=round(p_val, 6),
        case_deltas=case_deltas,
    )
