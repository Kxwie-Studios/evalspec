import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .graders import KNOWN_GRADERS, grade_assertion
from .models import CaseResult, EvalCase, EvalSuite, SuiteResult, TrialResult
from .providers import Provider


def load_suite(path: str | Path) -> EvalSuite:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_suite_data(raw)
    if errors:
        raise ValueError("; ".join(errors))

    cases = [
        EvalCase(
            id=str(item["id"]),
            prompt=str(item["prompt"]),
            assertions=list(item["assertions"]),
            system=item.get("system"),
            tools=list(item.get("tools", [])),
            tags=[str(t) for t in item.get("tags", [])],
            mock_response=item.get("mock_response"),
        )
        for item in raw["cases"]
    ]
    return EvalSuite(
        name=str(raw["name"]),
        cases=cases,
        system=raw.get("system"),
        description=str(raw.get("description", "")),
    )


def validate_suite(path: str | Path) -> list[str]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        return [str(err)]
    return validate_suite_data(raw)


def validate_suite_data(raw: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["suite root must be a JSON object"]
    if not raw.get("name"):
        errors.append("missing non-empty 'name'")
    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("missing non-empty 'cases' array")
        return errors

    seen_ids: set[str] = set()
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"case[{idx}] must be an object")
            continue
        cid = case.get("id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"case[{idx}] missing valid 'id'")
        elif cid in seen_ids:
            errors.append(f"duplicate case id '{cid}'")
        else:
            seen_ids.add(cid)
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            errors.append(f"case '{cid or idx}' missing non-empty 'prompt'")
        assertions = case.get("assertions")
        if not isinstance(assertions, list) or not assertions:
            errors.append(f"case '{cid or idx}' missing non-empty 'assertions'")
            continue
        for a_idx, assertion in enumerate(assertions):
            if not isinstance(assertion, dict):
                errors.append(f"case '{cid or idx}' assertion[{a_idx}] must be an object")
                continue
            gtype = assertion.get("type")
            if gtype not in KNOWN_GRADERS:
                errors.append(f"case '{cid or idx}' assertion[{a_idx}] unknown grader '{gtype}'")
    return errors


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _run_case(case: EvalCase, suite: EvalSuite, provider: Provider, trials: int) -> CaseResult:
    trial_results: list[TrialResult] = []
    for t in range(1, trials + 1):
        resp = provider.complete(case, suite.system)
        assertions = [grade_assertion(spec, resp) for spec in case.assertions]
        passed = all(a.passed for a in assertions)
        preview = resp.content.replace("\n", " ").strip()[:120]
        trial_results.append(
            TrialResult(
                trial=t,
                passed=passed,
                latency_ms=resp.latency_ms,
                total_tokens=resp.prompt_tokens + resp.completion_tokens,
                assertions=assertions,
                output_preview=preview,
            )
        )

    passed_trials = sum(1 for tr in trial_results if tr.passed)
    pass_rate = passed_trials / len(trial_results)
    avg_latency = sum(tr.latency_ms for tr in trial_results) / len(trial_results)
    total_tokens = sum(tr.total_tokens for tr in trial_results)

    return CaseResult(
        id=case.id,
        passed=passed_trials == len(trial_results),
        pass_rate=pass_rate,
        pass_at_k=passed_trials > 0,
        avg_latency_ms=avg_latency,
        total_tokens=total_tokens,
        trials=trial_results,
        tags=case.tags,
    )


def run_suite(
    suite: EvalSuite,
    provider: Provider,
    trials: int = 1,
    workers: int = 4,
    tag_filter: str | None = None,
) -> SuiteResult:
    trials = max(1, trials)
    selected = [
        c for c in suite.cases if not tag_filter or tag_filter in c.tags
    ]
    if not selected:
        raise ValueError(f"no cases matched tag '{tag_filter}'")

    max_workers = max(1, min(workers, len(selected)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_case, case, suite, provider, trials) for case in selected]
        results = [f.result() for f in futures]

    all_latencies = [tr.latency_ms for c in results for tr in c.trials]
    passed_cases = sum(1 for c in results if c.passed)
    pass_at_k_cases = sum(1 for c in results if c.pass_at_k)
    total_tokens = sum(c.total_tokens for c in results)

    return SuiteResult(
        suite=suite.name,
        provider=provider.name,
        model=provider.model,
        trials_per_case=trials,
        total_cases=len(results),
        passed_cases=passed_cases,
        pass_rate=passed_cases / len(results),
        pass_at_k_rate=pass_at_k_cases / len(results),
        p50_latency_ms=_percentile(all_latencies, 50.0),
        p95_latency_ms=_percentile(all_latencies, 95.0),
        total_tokens=total_tokens,
        cases=results,
    )
