import math
import random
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
    p95_latency_delta_ms: float = 0.0
    total_tokens_delta: int = 0
    total_cost_delta_usd: float = 0.0
    mcnemar_p_value: float = 1.0
    bootstrap_ci_low: float = 0.0
    bootstrap_ci_high: float = 0.0
    bootstrap_p_value: float = 1.0
    grader_regressions: dict[str, int] = field(default_factory=dict)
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


def _paired_bootstrap(deltas: list[float], resamples: int = 2000) -> tuple[float, float, float]:
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 1.0
    if all(abs(d) < 1e-12 for d in deltas):
        return 0.0, 0.0, 1.0
    rng = random.Random(0xE5A15EC)
    means: list[float] = []
    non_neg = 0
    non_pos = 0
    for _ in range(resamples):
        acc = 0.0
        for _ in range(n):
            acc += deltas[rng.randrange(n)]
        m = acc / n
        means.append(m)
        if m >= 0.0:
            non_neg += 1
        if m <= 0.0:
            non_pos += 1
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    obs = sum(deltas) / n
    if obs < 0:
        p_val = min(1.0, 2.0 * (non_neg / resamples))
    elif obs > 0:
        p_val = min(1.0, 2.0 * (non_pos / resamples))
    else:
        p_val = 1.0
    return round(lo, 4), round(hi, 4), round(p_val, 6)


def _failed_graders(case: dict[str, Any]) -> set[str]:
    failed: set[str] = set()
    for tr in case.get("trials") or []:
        if not isinstance(tr, dict):
            continue
        for a in tr.get("assertions") or []:
            if isinstance(a, dict) and not a.get("passed", True):
                failed.add(str(a.get("grader", "unknown")))
    return failed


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
    paired_trial_deltas: list[float] = []
    grader_regressions: dict[str, int] = {}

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
                    "new_failed_graders": sorted(_failed_graders(c)),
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
                    "new_failed_graders": [],
                }
            )
            continue

        assert b is not None and c is not None
        base_ok = bool(b.get("passed"))
        cand_ok = bool(c.get("passed"))
        base_r = _case_rate(b)
        cand_r = _case_rate(c)

        b_trials = b.get("trials") or []
        c_trials = c.get("trials") or []
        if b_trials and c_trials and len(b_trials) == len(c_trials):
            for bt, ct in zip(b_trials, c_trials):
                paired_trial_deltas.append((1.0 if ct.get("passed") else 0.0) - (1.0 if bt.get("passed") else 0.0))
        else:
            paired_trial_deltas.append(cand_r - base_r)

        new_failed = sorted(_failed_graders(c) - _failed_graders(b))
        for g in new_failed:
            grader_regressions[g] = grader_regressions.get(g, 0) + 1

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
                "new_failed_graders": new_failed,
            }
        )

    base_rate = float(baseline.get("pass_rate", 0.0))
    cand_rate = float(candidate.get("pass_rate", 0.0))
    base_mean = float(baseline.get("mean_trial_pass_rate", base_rate))
    cand_mean = float(candidate.get("mean_trial_pass_rate", cand_rate))
    base_p50 = float(baseline.get("p50_latency_ms", 0.0))
    cand_p50 = float(candidate.get("p50_latency_ms", 0.0))
    base_p95 = float(baseline.get("p95_latency_ms", 0.0))
    cand_p95 = float(candidate.get("p95_latency_ms", 0.0))
    base_toks = int(baseline.get("total_tokens", 0))
    cand_toks = int(candidate.get("total_tokens", 0))
    base_cost = float(baseline.get("total_cost_usd", 0.0))
    cand_cost = float(candidate.get("total_cost_usd", 0.0))
    p_val = _exact_mcnemar_p_value(len(regressions), len(improvements))
    ci_lo, ci_hi, boot_p = _paired_bootstrap(paired_trial_deltas)

    return DiffReport(
        suite=str(candidate.get("suite", baseline.get("suite", "unknown"))),
        baseline_model=str(baseline.get("model", "baseline")),
        candidate_model=str(candidate.get("model", "candidate")),
        baseline_pass_rate=base_rate,
        candidate_pass_rate=cand_rate,
        pass_rate_delta=cand_rate - base_rate,
        p50_latency_delta_ms=cand_p50 - base_p50,
        p95_latency_delta_ms=cand_p95 - base_p95,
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
        bootstrap_ci_low=ci_lo,
        bootstrap_ci_high=ci_hi,
        bootstrap_p_value=boot_p,
        grader_regressions=dict(sorted(grader_regressions.items())),
        case_deltas=case_deltas,
    )
