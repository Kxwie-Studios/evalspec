import json
import xml.etree.ElementTree as ET

from .diff import DiffReport
from .models import MatrixResult, SuiteResult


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


def format_junit_xml(result: SuiteResult) -> str:
    failures = sum(1 for c in result.cases if not c.passed and not all(tr.error for tr in c.trials))
    errors = sum(1 for c in result.cases if not c.passed and all(tr.error for tr in c.trials))
    total_time_s = sum(tr.latency_ms for c in result.cases for tr in c.trials) / 1000.0
    suite_el = ET.Element(
        "testsuite",
        attrib={
            "name": result.suite,
            "tests": str(result.total_cases),
            "failures": str(failures),
            "errors": str(errors),
            "time": f"{total_time_s:.3f}",
        },
    )
    for case in result.cases:
        tc_el = ET.SubElement(
            suite_el,
            "testcase",
            attrib={
                "classname": f"{result.provider}.{result.model}",
                "name": case.id,
                "time": f"{case.avg_latency_ms / 1000.0:.3f}",
            },
        )
        if not case.passed:
            msgs = [
                f"trial #{tr.trial} {a.grader}: {a.detail}"
                for tr in case.trials
                for a in tr.assertions
                if not a.passed
            ]
            tag = "error" if all(tr.error for tr in case.trials) else "failure"
            fail_el = ET.SubElement(
                tc_el,
                tag,
                attrib={"message": msgs[0] if msgs else "case failed"},
            )
            fail_el.text = "\n".join(msgs)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suite_el, encoding="unicode") + "\n"


def format_sarif(result: SuiteResult, version: str = "2.2.0") -> str:
    results_list = []
    for case in result.cases:
        if case.passed:
            continue
        failed = [
            f"trial #{tr.trial} [{a.grader}] {a.detail}"
            for tr in case.trials
            for a in tr.assertions
            if not a.passed
        ]
        results_list.append(
            {
                "ruleId": f"evalspec/{case.id}",
                "level": "error",
                "message": {"text": "; ".join(failed) or f"Case '{case.id}' failed"},
                "properties": {
                    "suite": result.suite,
                    "provider": result.provider,
                    "model": result.model,
                    "pass_rate": round(case.pass_rate, 4),
                    "tags": case.tags,
                },
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "evalspec",
                        "version": version,
                    }
                },
                "results": results_list,
            }
        ],
    }
    return json.dumps(sarif, indent=2) + "\n"


def format_diff_text(diff: DiffReport) -> str:
    lines = [
        f"evalspec diff // {diff.suite}",
        f"baseline={diff.baseline_model} ({diff.baseline_pass_rate * 100:.1f}%) -> candidate={diff.candidate_model} ({diff.candidate_pass_rate * 100:.1f}%)",
        (
            f"delta={diff.pass_rate_delta * 100:+.1f}%  mean_trial={diff.mean_trial_pass_rate_delta * 100:+.1f}%  "
            f"ci95=[{diff.bootstrap_ci_low * 100:+.1f}%,{diff.bootstrap_ci_high * 100:+.1f}%]  "
            f"p50={diff.p50_latency_delta_ms:+.1f}ms  p95={diff.p95_latency_delta_ms:+.1f}ms  "
            f"tokens={diff.total_tokens_delta:+d}  cost={diff.total_cost_delta_usd:+.5f} USD  "
            f"mcnemar_p={diff.mcnemar_p_value:.4f}  boot_p={diff.bootstrap_p_value:.4f}"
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
    if diff.grader_regressions:
        parts = [f"{g}={cnt}" for g, cnt in diff.grader_regressions.items()]
        lines.append("Grader regressions: " + ", ".join(parts))
    return "\n".join(lines) + "\n"


def format_diff_markdown(diff: DiffReport) -> str:
    lines = [
        f"### evalspec diff: `{_md_cell(diff.suite)}`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Baseline | `{_md_cell(diff.baseline_model)}` (`{diff.baseline_pass_rate * 100:.1f}%`) |",
        f"| Candidate | `{_md_cell(diff.candidate_model)}` (`{diff.candidate_pass_rate * 100:.1f}%`) |",
        f"| Pass rate delta | `{diff.pass_rate_delta * 100:+.1f}%` (mean trial `{diff.mean_trial_pass_rate_delta * 100:+.1f}%`, 95% CI `[{diff.bootstrap_ci_low * 100:+.1f}%, {diff.bootstrap_ci_high * 100:+.1f}%]`, McNemar p=`{diff.mcnemar_p_value:.4f}`, boot p=`{diff.bootstrap_p_value:.4f}`) |",
        f"| Latency delta | p50 `{diff.p50_latency_delta_ms:+.1f}ms` · p95 `{diff.p95_latency_delta_ms:+.1f}ms` |",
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


def format_matrix_text(matrix: MatrixResult) -> str:
    ranked = sorted(
        matrix.entries,
        key=lambda e: (-e.result.pass_rate, -e.result.mean_trial_pass_rate, e.result.total_cost_usd, e.result.p50_latency_ms),
    )
    col_w = max(24, max((len(e.label) for e in ranked), default=24) + 2)
    lines = [
        f"evalspec matrix // {matrix.suite}  (trials={matrix.trials_per_case})",
        "",
        f"{'TARGET':<{col_w}} {'PASS^K':<10} {'MEAN':<9} {'P50':<10} {'TOKENS':<9} COST",
    ]
    for e in ranked:
        r = e.result
        lines.append(
            f"{e.label:<{col_w}} {r.pass_rate * 100:>6.1f}%   {r.mean_trial_pass_rate * 100:>5.1f}%   {r.p50_latency_ms:>7.1f}ms  {r.total_tokens:<9} ${r.total_cost_usd:.5f}"
        )
    return "\n".join(lines) + "\n"


def format_matrix_markdown(matrix: MatrixResult) -> str:
    ranked = sorted(
        matrix.entries,
        key=lambda e: (-e.result.pass_rate, -e.result.mean_trial_pass_rate, e.result.total_cost_usd, e.result.p50_latency_ms),
    )
    lines = [
        f"### evalspec matrix: `{_md_cell(matrix.suite)}`",
        "",
        "| Target | Pass^k | Mean Trial | p50 Latency | Tokens | Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in ranked:
        r = e.result
        lines.append(
            f"| `{_md_cell(e.label)}` | `{r.pass_rate * 100:.1f}%` ({r.passed_cases}/{r.total_cases}) | `{r.mean_trial_pass_rate * 100:.1f}%` | `{r.p50_latency_ms:.1f}ms` | `{r.total_tokens}` | `${r.total_cost_usd:.5f}` |"
        )
    return "\n".join(lines) + "\n"
