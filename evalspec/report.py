from .diff import DiffReport
from .models import SuiteResult


def format_run_text(result: SuiteResult) -> str:
    col_w = max(24, max((len(c.id) for c in result.cases), default=24) + 2)
    lines = [
        f"evalspec // {result.suite}",
        f"provider={result.provider}  model={result.model}  trials={result.trials_per_case}",
        (
            f"passed={result.passed_cases}/{result.total_cases} "
            f"({result.pass_rate * 100:.1f}%)  "
            f"pass@{result.trials_per_case}={result.pass_at_k_rate * 100:.1f}%  "
            f"p50={result.p50_latency_ms:.1f}ms  p95={result.p95_latency_ms:.1f}ms  "
            f"tokens={result.total_tokens}"
        ),
        "",
        f"{'CASE':<{col_w}} {'STATUS':<8} {'RATE':<8} {'LATENCY':<10} DETAIL",
    ]
    for case in result.cases:
        status = "PASS" if case.passed else "FAIL"
        failed_details = [
            f"{a.grader}: {a.detail}"
            for tr in case.trials
            for a in tr.assertions
            if not a.passed
        ]
        detail = failed_details[0] if failed_details else "ok"
        lines.append(
            f"{case.id:<{col_w}} {status:<8} {case.pass_rate * 100:>5.0f}%   {case.avg_latency_ms:>7.1f}ms  {detail}"
        )
    return "\n".join(lines) + "\n"


def format_run_markdown(result: SuiteResult) -> str:
    lines = [
        f"### evalspec: `{result.suite}`",
        "",
        (
            f"- **Model:** `{result.provider}/{result.model}`\n"
            f"- **Pass rate:** `{result.passed_cases}/{result.total_cases}` (`{result.pass_rate * 100:.1f}%`)\n"
            f"- **Latency:** p50 `{result.p50_latency_ms:.1f}ms` · p95 `{result.p95_latency_ms:.1f}ms`\n"
            f"- **Tokens:** `{result.total_tokens}`"
        ),
        "",
        "| Case | Status | Rate | Latency | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for case in result.cases:
        status = "PASS" if case.passed else "FAIL"
        failed = [f"{a.grader}: {a.detail}" for tr in case.trials for a in tr.assertions if not a.passed]
        note = failed[0] if failed else "ok"
        lines.append(
            f"| `{case.id}` | {status} | {case.pass_rate * 100:.0f}% | {case.avg_latency_ms:.1f}ms | {note} |"
        )
    return "\n".join(lines) + "\n"


def format_diff_text(diff: DiffReport) -> str:
    lines = [
        f"evalspec diff // {diff.suite}",
        f"baseline={diff.baseline_model} ({diff.baseline_pass_rate * 100:.1f}%) -> candidate={diff.candidate_model} ({diff.candidate_pass_rate * 100:.1f}%)",
        f"delta={diff.pass_rate_delta * 100:+.1f}%  p50_latency={diff.p50_latency_delta_ms:+.1f}ms",
        f"regressions={len(diff.regressions)}  improvements={len(diff.improvements)}  unchanged_pass={diff.unchanged_pass}  unchanged_fail={diff.unchanged_fail}",
    ]
    if diff.regressions:
        lines.append("Regressions: " + ", ".join(diff.regressions))
    if diff.improvements:
        lines.append("Improvements: " + ", ".join(diff.improvements))
    return "\n".join(lines) + "\n"


def format_diff_markdown(diff: DiffReport) -> str:
    lines = [
        f"### evalspec diff: `{diff.suite}`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Baseline | `{diff.baseline_model}` (`{diff.baseline_pass_rate * 100:.1f}%`) |",
        f"| Candidate | `{diff.candidate_model}` (`{diff.candidate_pass_rate * 100:.1f}%`) |",
        f"| Pass rate delta | `{diff.pass_rate_delta * 100:+.1f}%` |",
        f"| p50 latency delta | `{diff.p50_latency_delta_ms:+.1f}ms` |",
        f"| Regressions | `{len(diff.regressions)}` |",
        f"| Improvements | `{len(diff.improvements)}` |",
    ]
    if diff.regressions:
        lines.append("\n**Regressions:** " + ", ".join(f"`{r}`" for r in diff.regressions))
    if diff.improvements:
        lines.append("\n**Improvements:** " + ", ".join(f"`{i}`" for i in diff.improvements))
    return "\n".join(lines) + "\n"
