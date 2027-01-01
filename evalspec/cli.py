import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .cache import ResponseCache
from .cassette import CassetteStore, RateLimiter, RecordingProvider, ReplayProvider
from .diff import diff_runs
from .html_report import render_diff_html, render_matrix_html, render_run_html
from .models import TrialResult
from .pricing import load_pricing_file
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatProvider,
    OpenAIResponsesProvider,
    Provider,
)
from .report import (
    format_diff_markdown,
    format_diff_text,
    format_junit_xml,
    format_matrix_markdown,
    format_matrix_text,
    format_run_markdown,
    format_run_text,
    format_sarif,
)
from .runner import load_suite, run_matrix, run_suite, validate_suite

_PROVIDER_CHOICES = ["mock", "replay", "openai", "openai-responses", "ollama", "anthropic", "gemini"]

_STARTER_SUITE = {
    "name": "starter-eval",
    "description": "Starter evalspec suite",
    "system": "You are a concise, accurate engineering assistant.",
    "cases": [
        {
            "id": "json-triage",
            "prompt": "Return JSON with keys status ('ok') and confidence (0..1).",
            "tags": ["structured"],
            "mock_response": {"content": '{"status": "ok", "confidence": 0.95}'},
            "assertions": [
                {"type": "json_valid"},
                {
                    "type": "json_schema",
                    "required": ["status", "confidence"],
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string", "enum": ["ok", "error"]},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                },
            ],
        }
    ],
}

_STARTER_CI = """name: EvalSpec Gate

on:
  pull_request:
  push:
    branches: [main]

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install .
      - run: evalspec run eval_suite.json --provider mock --trials 3 --min-pass-rate 1.0 --fail-on-error --junit results/junit.xml --html results/report.html --github-summary
"""


def _write_text_safe(path_str: str, content: str) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _build_provider(
    provider_name: str,
    model: str,
    base_url: str,
    api_key_env: str | None,
    temperature: float | None,
    timeout_s: float,
    max_retries: int,
    fixtures_path: str = "",
    max_tokens: int | None = None,
    custom_rates: dict[str, tuple[float, float]] | None = None,
    cassette_store: CassetteStore | None = None,
    replay_strict: bool = True,
    stream: bool = False,
) -> Provider:
    if provider_name == "mock":
        fixtures = None
        if fixtures_path:
            fixtures = json.loads(Path(fixtures_path).read_text(encoding="utf-8"))
        return MockProvider(fixtures=fixtures, model=model or "mock-v1", custom_rates=custom_rates)
    if provider_name == "replay":
        if cassette_store is None:
            raise ValueError("--cassette is required for provider 'replay'")
        return ReplayProvider(
            cassette_store,
            model=model or "mock-v1",
            strict=replay_strict,
        )
    if provider_name == "openai":
        if not model:
            raise ValueError("--model is required for provider 'openai'")
        return OpenAICompatProvider(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env if api_key_env is not None else "OPENAI_API_KEY",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            custom_rates=custom_rates,
            stream=stream,
        )
    if provider_name == "openai-responses":
        if not model:
            raise ValueError("--model is required for provider 'openai-responses'")
        return OpenAIResponsesProvider(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env if api_key_env is not None else "OPENAI_API_KEY",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            custom_rates=custom_rates,
        )
    if provider_name == "ollama":
        if not model:
            raise ValueError("--model is required for provider 'ollama'")
        return OllamaProvider(
            model=model,
            base_url=base_url or "http://localhost:11434",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            custom_rates=custom_rates,
            stream=stream,
        )
    if provider_name == "anthropic":
        if not model:
            raise ValueError("--model is required for provider 'anthropic'")
        return AnthropicProvider(
            model=model,
            base_url=base_url or "https://api.anthropic.com",
            api_key_env=api_key_env if api_key_env is not None else "ANTHROPIC_API_KEY",
            temperature=temperature,
            max_tokens=max_tokens or 2048,
            timeout_s=timeout_s,
            max_retries=max_retries,
            custom_rates=custom_rates,
            stream=stream,
        )
    if provider_name == "gemini":
        if not model:
            raise ValueError("--model is required for provider 'gemini'")
        return GeminiProvider(
            model=model,
            base_url=base_url or "https://generativelanguage.googleapis.com",
            api_key_env=api_key_env if api_key_env is not None else "GEMINI_API_KEY",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            custom_rates=custom_rates,
            stream=stream,
        )
    raise ValueError(f"unknown provider: {provider_name}")


def _write_github_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        p = Path(summary_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(markdown)
            if not markdown.endswith("\n"):
                fh.write("\n")


def _default_env_for(provider_name: str) -> str:
    return {
        "openai": "OPENAI_API_KEY",
        "openai-responses": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider_name, "")


def _make_progress_cb(enabled: bool):
    if not enabled or not sys.stderr.isatty():
        return None
    stats = {"pass": 0, "fail": 0}

    def _cb(case_id: str, trial: int, done: int, total: int, tr: TrialResult) -> None:
        if tr.passed:
            stats["pass"] += 1
            tag = "\x1b[32mPASS\x1b[0m"
        else:
            stats["fail"] += 1
            tag = "\x1b[31mFAIL\x1b[0m"
        bar_w = 20
        filled = int((done / max(1, total)) * bar_w)
        bar = "#" * filled + "-" * (bar_w - filled)
        sys.stderr.write(
            f"\r[{bar}] {done}/{total}  pass={stats['pass']} fail={stats['fail']}  {tag} {case_id}#{trial} ({tr.latency_ms:.0f}ms)\x1b[K"
        )
        if done >= total:
            sys.stderr.write("\n")
        sys.stderr.flush()

    return _cb


def _execute_run(args: argparse.Namespace) -> int:
    api_key_env = _default_env_for(args.provider) if args.api_key_env is None else args.api_key_env
    cache_obj: ResponseCache | None = None
    record_store: CassetteStore | None = None
    replay_store: CassetteStore | None = None
    try:
        custom_rates = load_pricing_file(args.pricing) if args.pricing else None
        suite = load_suite(args.suite)
        if args.provider == "replay":
            if not args.cassette:
                raise ValueError("--cassette is required when --provider replay")
            replay_store = CassetteStore(args.cassette)
        provider = _build_provider(
            provider_name=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=api_key_env,
            temperature=args.temperature,
            timeout_s=args.timeout,
            max_retries=args.max_retries,
            fixtures_path=args.fixtures,
            max_tokens=args.max_tokens,
            custom_rates=custom_rates,
            cassette_store=replay_store,
            replay_strict=not args.non_strict,
            stream=bool(getattr(args, "stream", False)),
        )
        if args.record:
            record_store = CassetteStore(args.record)
            provider = RecordingProvider(provider, record_store)
        judge_provider: Provider | None = None
        if args.judge_provider:
            j_env = _default_env_for(args.judge_provider) if args.judge_api_key_env is None else args.judge_api_key_env
            judge_provider = _build_provider(
                provider_name=args.judge_provider,
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key_env=j_env,
                temperature=args.judge_temperature,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
                fixtures_path=args.judge_fixtures,
                custom_rates=custom_rates,
            )
        if args.cache:
            cache_obj = ResponseCache(args.cache)
        limiter = RateLimiter(args.max_rpm) if args.max_rpm and args.max_rpm > 0 else None
        result = run_suite(
            suite,
            provider,
            trials=args.trials,
            workers=args.workers,
            tag_filter=args.tag or None,
            cache=cache_obj,
            judge_provider=judge_provider,
            rate_limiter=limiter,
            checkpoint_path=args.checkpoint or None,
            progress_cb=_make_progress_cb(not args.no_progress),
        )
        if record_store is not None:
            record_store.save()
        if replay_store is not None and args.update_cassette:
            replay_store.save()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    finally:
        if cache_obj is not None:
            cache_obj.close()

    if args.out:
        _write_text_safe(args.out, json.dumps(result.to_dict(), indent=2) + "\n")
    if args.html:
        _write_text_safe(args.html, render_run_html(result))
    if args.junit:
        _write_text_safe(args.junit, format_junit_xml(result))
    if args.sarif:
        _write_text_safe(args.sarif, format_sarif(result, version=__version__))

    md = format_run_markdown(result)
    if args.github_summary:
        _write_github_summary(md)
    print(md if args.markdown else format_run_text(result), end="")

    if args.fail_on_error and result.error_trials > 0:
        return 1
    if args.min_pass_rate is not None and result.pass_rate < args.min_pass_rate:
        return 1
    if args.min_mean_pass_rate is not None and result.mean_trial_pass_rate < args.min_mean_pass_rate:
        return 1
    if args.max_p95_latency_ms is not None and result.p95_latency_ms > args.max_p95_latency_ms:
        return 1
    if args.max_cost_usd is not None and result.total_cost_usd > args.max_cost_usd:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalspec", description="Deterministic LLM & agent evaluation harness")
    parser.add_argument("-V", "--version", action="version", version=f"evalspec {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="Scaffold a starter evaluation suite and optional CI workflow")
    init_p.add_argument("--out", default="eval_suite.json", help="Destination suite file path")
    init_p.add_argument("--ci", action="store_true", help="Also generate .github/workflows/evalspec.yml")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing files")

    run_p = sub.add_parser("run", help="Execute an evaluation suite")
    run_p.add_argument("suite", help="Path to evaluation suite JSON or TOML file")
    run_p.add_argument("--provider", choices=_PROVIDER_CHOICES, default="mock")
    run_p.add_argument("--model", default="")
    run_p.add_argument("--base-url", default="")
    run_p.add_argument("--api-key-env", default=None)
    run_p.add_argument("--fixtures", default="", help="Optional mock response fixtures JSON")
    run_p.add_argument("--record", default="", help="Record exchanges to deterministic cassette JSON")
    run_p.add_argument("--cassette", default="", help="Cassette JSON file for --provider replay")
    run_p.add_argument("--non-strict", action="store_true", help="Return empty response on cassette miss")
    run_p.add_argument("--update-cassette", action="store_true", help="Persist cassette updates")
    run_p.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omitted when unset)")
    run_p.add_argument("--max-tokens", type=int, default=None, help="Optional output token cap")
    run_p.add_argument("--stream", action="store_true", help="Stream provider responses via SSE and record TTFT / tokens/sec")
    run_p.add_argument("--max-rpm", type=float, default=0.0, help="Rate limit requests per minute")
    run_p.add_argument("--pricing", default="", help="Optional custom model pricing JSON")
    run_p.add_argument("--timeout", type=float, default=60.0)
    run_p.add_argument("--max-retries", type=int, default=3)
    run_p.add_argument("--trials", type=int, default=1)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--tag", default="", help="Only run cases with this tag")
    run_p.add_argument("--cache", default="", help="Optional SQLite response cache path")
    run_p.add_argument("--checkpoint", default="", help="JSONL checkpoint file for crash resume")
    run_p.add_argument("--watch", action="store_true", help="Re-run whenever suite file changes")
    run_p.add_argument("--watch-interval", type=float, default=1.0)
    run_p.add_argument("--no-progress", action="store_true", help="Disable TTY progress output")
    run_p.add_argument("--judge-provider", choices=_PROVIDER_CHOICES, default="")
    run_p.add_argument("--judge-model", default="")
    run_p.add_argument("--judge-base-url", default="")
    run_p.add_argument("--judge-api-key-env", default=None)
    run_p.add_argument("--judge-temperature", type=float, default=None)
    run_p.add_argument("--judge-fixtures", default="")
    run_p.add_argument("--min-pass-rate", type=float, default=None)
    run_p.add_argument("--min-mean-pass-rate", type=float, default=None)
    run_p.add_argument("--max-p95-latency-ms", type=float, default=None)
    run_p.add_argument("--max-cost-usd", type=float, default=None)
    run_p.add_argument("--fail-on-error", action="store_true", help="Exit 1 if any trial hits a provider error")
    run_p.add_argument("--out", default="", help="Write JSON results to path")
    run_p.add_argument("--html", default="", help="Write standalone interactive HTML dashboard to path")
    run_p.add_argument("--junit", default="", help="Write JUnit XML report to path")
    run_p.add_argument("--sarif", default="", help="Write SARIF 2.1.0 report to path")
    run_p.add_argument("--markdown", action="store_true")
    run_p.add_argument("--github-summary", action="store_true", help="Append Markdown report to $GITHUB_STEP_SUMMARY")

    mat_p = sub.add_parser("matrix", help="Run one suite across multiple provider:model targets and prompt variants")
    mat_p.add_argument("suite", help="Path to evaluation suite JSON or TOML file")
    mat_p.add_argument("--target", action="append", required=True, help="Target spec: provider:model[@fixtures_path]")
    mat_p.add_argument("--system-file", action="append", default=[], help="Prompt variant: [label=]path/to/system.txt")
    mat_p.add_argument("--base-url", default="")
    mat_p.add_argument("--temperature", type=float, default=None)
    mat_p.add_argument("--max-tokens", type=int, default=None)
    mat_p.add_argument("--max-rpm", type=float, default=0.0)
    mat_p.add_argument("--judge-provider", choices=_PROVIDER_CHOICES, default="")
    mat_p.add_argument("--judge-model", default="")
    mat_p.add_argument("--judge-base-url", default="")
    mat_p.add_argument("--judge-api-key-env", default=None)
    mat_p.add_argument("--judge-temperature", type=float, default=None)
    mat_p.add_argument("--judge-fixtures", default="")
    mat_p.add_argument("--trials", type=int, default=1)
    mat_p.add_argument("--workers", type=int, default=4)
    mat_p.add_argument("--tag", default="")
    mat_p.add_argument("--cache", default="")
    mat_p.add_argument("--pricing", default="")
    mat_p.add_argument("--out", default="")
    mat_p.add_argument("--html", default="")
    mat_p.add_argument("--markdown", action="store_true")
    mat_p.add_argument("--github-summary", action="store_true")

    diff_p = sub.add_parser("diff", help="Compare baseline and candidate JSON result files")
    diff_p.add_argument("baseline", help="Baseline JSON report path")
    diff_p.add_argument("candidate", help="Candidate JSON report path")
    diff_p.add_argument("--fail-on-regression", action="store_true")
    diff_p.add_argument("--fail-on-partial-regression", action="store_true")
    diff_p.add_argument("--min-confidence", type=float, default=None, help="Only fail when statistical confidence >= threshold")
    diff_p.add_argument("--out", default="", help="Write structured diff JSON to path")
    diff_p.add_argument("--html", default="", help="Write standalone interactive HTML diff report to path")
    diff_p.add_argument("--markdown", action="store_true")
    diff_p.add_argument("--github-summary", action="store_true")

    val_p = sub.add_parser("validate", help="Validate an evaluation suite JSON or TOML file")
    val_p.add_argument("suite", help="Path to evaluation suite JSON or TOML file")

    args = parser.parse_args(argv)

    if args.command == "init":
        out_path = Path(args.out)
        if out_path.exists() and not args.force:
            print(f"error: {out_path} already exists (use --force to overwrite)", file=sys.stderr)
            return 1
        _write_text_safe(str(out_path), json.dumps(_STARTER_SUITE, indent=2) + "\n")
        print(f"created {out_path}")
        if args.ci:
            ci_path = Path(".github/workflows/evalspec.yml")
            if not ci_path.exists() or args.force:
                _write_text_safe(str(ci_path), _STARTER_CI)
                print(f"created {ci_path}")
        return 0

    if args.command == "validate":
        errors = validate_suite(args.suite)
        if errors:
            for err in errors:
                print(f"error: {err}", file=sys.stderr)
            return 1
        print(f"ok: {args.suite}")
        return 0

    if args.command == "diff":
        try:
            base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            report = diff_runs(base, cand)
        except (OSError, ValueError, json.JSONDecodeError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        if args.out:
            _write_text_safe(args.out, json.dumps(asdict(report), indent=2) + "\n")
        md = format_diff_markdown(report)
        if args.html:
            _write_text_safe(args.html, render_diff_html(base, cand, report))
        if args.github_summary:
            _write_github_summary(md)
        print(md if args.markdown else format_diff_text(report), end="")
        sig_ok = True
        if args.min_confidence is not None:
            best_p = min(report.mcnemar_p_value, report.bootstrap_p_value)
            sig_ok = (1.0 - best_p) >= args.min_confidence
        if args.fail_on_regression and report.regressions and sig_ok:
            return 1
        if args.fail_on_partial_regression and (report.regressions or report.partial_regressions) and sig_ok:
            return 1
        return 0

    if args.command == "matrix":
        cache_obj: ResponseCache | None = None
        try:
            custom_rates = load_pricing_file(args.pricing) if args.pricing else None
            suite = load_suite(args.suite)
            prompt_variants: list[tuple[str | None, str | None]] = []
            if args.system_file:
                for sf in args.system_file:
                    if "=" in sf:
                        plabel, ppath = sf.split("=", 1)
                    else:
                        ppath = sf
                        plabel = Path(ppath).stem
                    prompt_variants.append((plabel.strip(), Path(ppath.strip()).read_text(encoding="utf-8")))
            else:
                prompt_variants.append((None, None))

            targets: list[tuple[str, Provider, str | None]] = []
            for spec in args.target:
                fixture_path = ""
                core = spec
                if "@" in core:
                    core, fixture_path = core.split("@", 1)
                if ":" not in core:
                    raise ValueError(f"invalid --target {spec!r}; expected provider:model[@fixtures.json]")
                pname, model = core.split(":", 1)
                for plabel, sys_text in prompt_variants:
                    prov = _build_provider(
                        provider_name=pname.strip(),
                        model=model.strip(),
                        base_url=args.base_url,
                        api_key_env=_default_env_for(pname.strip()),
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        timeout_s=60.0,
                        max_retries=3,
                        fixtures_path=fixture_path.strip(),
                        custom_rates=custom_rates,
                    )
                    lbl = f"{core.strip()} [{plabel}]" if plabel else core.strip()
                    targets.append((lbl, prov, sys_text))

            judge_provider: Provider | None = None
            if args.judge_provider:
                j_env = _default_env_for(args.judge_provider) if args.judge_api_key_env is None else args.judge_api_key_env
                judge_provider = _build_provider(
                    provider_name=args.judge_provider,
                    model=args.judge_model,
                    base_url=args.judge_base_url,
                    api_key_env=j_env,
                    temperature=args.judge_temperature,
                    timeout_s=60.0,
                    max_retries=3,
                    fixtures_path=args.judge_fixtures,
                    custom_rates=custom_rates,
                )
            if args.cache:
                cache_obj = ResponseCache(args.cache)
            limiter = RateLimiter(args.max_rpm) if args.max_rpm and args.max_rpm > 0 else None
            mat = run_matrix(
                suite,
                targets,
                trials=args.trials,
                workers=args.workers,
                tag_filter=args.tag or None,
                cache=cache_obj,
                judge_provider=judge_provider,
                rate_limiter=limiter,
            )
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        finally:
            if cache_obj is not None:
                cache_obj.close()

        if args.out:
            _write_text_safe(args.out, json.dumps(mat.to_dict(), indent=2) + "\n")
        if args.html:
            _write_text_safe(args.html, render_matrix_html(mat))
        md = format_matrix_markdown(mat)
        if args.github_summary:
            _write_github_summary(md)
        print(md if args.markdown else format_matrix_text(mat), end="")
        return 0

    if args.watch:
        suite_p = Path(args.suite)
        last_mtime = -1.0
        rc = 0
        try:
            while True:
                mtime = suite_p.stat().st_mtime if suite_p.exists() else 0.0
                if mtime != last_mtime:
                    last_mtime = mtime
                    rc = _execute_run(args)
                time.sleep(max(0.2, float(args.watch_interval)))
        except KeyboardInterrupt:
            return rc

    return _execute_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
