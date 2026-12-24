from .diff import DiffReport
from .models import SuiteResult


def _md_cell(value: object) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("`", "'")
    )


def format_run_text(result: SuiteResult) -> str:
    col_w = max(24, max((len(c.id) for c in result.cases), default=24) + 2)
    cost_part = f"  cost=${result.total_cost_usd:.5f}" if result.total_cost_usd > 0 else ""
    cache_part = f"  cached={result.cached_trials}" if result.cached_trials > 0 else ""
    err_part = f"  errors={result.error_trials}" if result.error_trials > 0 else ""
    lines = [
        f"evalspec // {result.suite}",
        f"provider={result.provider}  model={result.model}  trials={result.trials_per_case}{cache_part}{err_part}",
        (
            f"pass^{result.trials_per_case}={result.passed_cases}/{result.total_cases} "
            f"({result.pass_rate * 100:.1f}%)  "
            f"mean_trial={result.mean_trial_pass_rate * 100:.1f}%  "
            f"pass@{result.trials_per_case}={result.pass_at_k_rate * 100:.1f}%  "
            f"p50={result.p50_latency_ms:.1f}ms  p95={result.p95_latency_ms:.1f}ms  "
            f"tokens={result.total_tokens}{cost_part}"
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
        f"### evalspec: `{_md_cell(result.suite)}`",
        "",
        (
            f"- **Model:** `{_md_cell(result.provider)}/{_md_cell(result.model)}`\n"
            f"- **Pass^{result.trials_per_case}:** `{result.passed_cases}/{result.total_cases}` (`{result.pass_rate * 100:.1f}%`) · "
            f"**Mean trial:** `{result.mean_trial_pass_rate * 100:.1f}%` · **Pass@{result.trials_per_case}:** `{result.pass_at_k_rate * 100:.1f}%`\n"
            f"- **Latency:** p50 `{result.p50_latency_ms:.1f}ms` · p95 `{result.p95_latency_ms:.1f}ms`\n"
            f"- **Tokens / Cost:** `{result.total_tokens}` (`{result.prompt_tokens}` in / `{result.completion_tokens}` out) · `${result.total_cost_usd:.5f}`"
        ),
        "",
        "| Case | Status | Rate | Latency | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for case in result.cases:
        status = "PASS" if case.passed else "FAIL"
        failed = [f"{a.grader}: {a.detail}" for tr in case.trials for a in tr.assertions if not a.passed]
        note = _md_cell(failed[0] if failed else "ok")
        lines.append(
            f"| `{_md_cell(case.id)}` | {status} | {case.pass_rate * 100:.0f}% | {case.avg_latency_ms:.1f}ms | {note} |"
        )
    return "\n".join(lines) + "\n"


def format_diff_text(diff: DiffReport) -> str:
    lines = [
        f"evalspec diff // {diff.suite}",
        f"baseline={diff.baseline_model} ({diff.baseline_pass_rate * 100:.1f}%) -> candidate={diff.candidate_model} ({diff.candidate_pass_rate * 100:.1f}%)",
        (
            f"delta={diff.pass_rate_delta * 100:+.1f}%  mean_trial={diff.mean_trial_pass_rate_delta * 100:+.1f}%  "
            f"p50_latency={diff.p50_latency_delta_ms:+.1f}ms  tokens={diff.total_tokens_delta:+d}  cost={diff.total_cost_delta_usd:+.5f} USD"
        ),
        (
            f"regressions={len(diff.regressions)}  partial_regressions={len(diff.partial_regressions)}  "
            f"improvements={len(diff.improvements)}  added={len(diff.added_cases)}  removed={len(diff.removed_cases)}  "
            f"unchanged_pass={diff.unchanged_pass}  unchanged_fail={diff.unchanged_fail}"
        ),
    ]
    if diff.regressions:
        lines.append("Regressions: " + ", ".join(diff.regressions))
    if diff.partial_regressions:
        lines.append("Partial regressions: " + ", ".join(diff.partial_regressions))
    if diff.improvements:
        lines.append("Improvements: " + ", ".join(diff.improvements))
    if diff.added_cases:
        lines.append("Added: " + ", ".join(diff.added_cases))
    if diff.removed_cases:
        lines.append("Removed: " + ", ".join(diff.removed_cases))
    return "\n".join(lines) + "\n"


def format_diff_markdown(diff: DiffReport) -> str:
    lines = [
        f"### evalspec diff: `{_md_cell(diff.suite)}`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Baseline | `{_md_cell(diff.baseline_model)}` (`{diff.baseline_pass_rate * 100:.1f}%`) |",
        f"| Candidate | `{_md_cell(diff.candidate_model)}` (`{diff.candidate_pass_rate * 100:.1f}%`) |",
        f"| Pass rate delta | `{diff.pass_rate_delta * 100:+.1f}%` (mean trial `{diff.mean_trial_pass_rate_delta * 100:+.1f}%`) |",
        f"| p50 latency delta | `{diff.p50_latency_delta_ms:+.1f}ms` |",
        f"| Token / Cost delta | `{diff.total_tokens_delta:+d}` tokens · `{diff.total_cost_delta_usd:+.5f}` USD |",
        f"| Regressions / Partial | `{len(diff.regressions)}` / `{len(diff.partial_regressions)}` |",
        f"| Improvements / Partial | `{len(diff.improvements)}` / `{len(diff.partial_improvements)}` |",
        f"| Added / Removed | `{len(diff.added_cases)}` / `{len(diff.removed_cases)}` |",
    ]
    if diff.regressions:
        lines.append("\n**Regressions:** " + ", ".join(f"`{_md_cell(r)}`" for r in diff.regressions))
    if diff.partial_regressions:
        lines.append("\n**Partial regressions:** " + ", ".join(f"`{_md_cell(r)}`" for r in diff.partial_regressions))
    if diff.improvements:
        lines.append("\n**Improvements:** " + ", ".join(f"`{_md_cell(i)}`" for i in diff.improvements))
    if diff.added_cases:
        lines.append("\n**Added cases:** " + ", ".join(f"`{_md_cell(a)}`" for a in diff.added_cases))
    if diff.removed_cases:
        lines.append("\n**Removed cases:** " + ", ".join(f"`{_md_cell(r)}`" for r in diff.removed_cases))
    return "\n".join(lines) + "\n"
