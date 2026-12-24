import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .cache import ResponseCache
from .diff import diff_runs
from .html_report import render_diff_html, render_run_html
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatProvider,
    Provider,
)
from .report import (
    format_diff_markdown,
    format_diff_text,
    format_run_markdown,
    format_run_text,
)
from .runner import load_suite, run_suite, validate_suite


def _build_provider(
    provider_name: str,
    model: str,
    base_url: str,
    api_key_env: str,
    temperature: float | None,
    timeout_s: float,
    max_retries: int,
    fixtures_path: str = "",
) -> Provider:
    if provider_name == "mock":
        fixtures = None
        if fixtures_path:
            fixtures = json.loads(Path(fixtures_path).read_text(encoding="utf-8"))
        return MockProvider(fixtures=fixtures, model=model or "mock-v1")
    if provider_name == "openai":
        if not model:
            raise ValueError("--model is required for provider 'openai'")
        return OpenAICompatProvider(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env if api_key_env is not None else "OPENAI_API_KEY",
            temperature=temperature,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    if provider_name == "ollama":
        if not model:
            raise ValueError("--model is required for provider 'ollama'")
        return OllamaProvider(
            model=model,
            base_url=base_url or "http://localhost:11434",
            temperature=temperature,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    if provider_name == "anthropic":
        if not model:
            raise ValueError("--model is required for provider 'anthropic'")
        return AnthropicProvider(
            model=model,
            base_url=base_url or "https://api.anthropic.com",
            api_key_env=api_key_env or "ANTHROPIC_API_KEY",
            temperature=temperature,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    if provider_name == "gemini":
        if not model:
            raise ValueError("--model is required for provider 'gemini'")
        return GeminiProvider(
            model=model,
            base_url=base_url or "https://generativelanguage.googleapis.com",
            api_key_env=api_key_env or "GEMINI_API_KEY",
            temperature=temperature,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    raise ValueError(f"unknown provider: {provider_name}")


def _write_github_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(markdown)
            if not markdown.endswith("\n"):
                fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalspec", description="Deterministic LLM & agent evaluation harness")
    parser.add_argument("-V", "--version", action="version", version=f"evalspec {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute an evaluation suite")
    run_p.add_argument("suite", help="Path to evaluation suite JSON file")
    run_p.add_argument("--provider", choices=["mock", "openai", "ollama", "anthropic", "gemini"], default="mock")
    run_p.add_argument("--model", default="")
    run_p.add_argument("--base-url", default="")
    run_p.add_argument("--api-key-env", default=None)
    run_p.add_argument("--fixtures", default="", help="Optional mock response fixtures JSON")
    run_p.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omitted when unset)")
    run_p.add_argument("--timeout", type=float, default=60.0)
    run_p.add_argument("--max-retries", type=int, default=3)
    run_p.add_argument("--trials", type=int, default=1)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--tag", default="", help="Only run cases with this tag")
    run_p.add_argument("--cache", default="", help="Optional SQLite response cache path")
    run_p.add_argument("--judge-provider", choices=["mock", "openai", "ollama", "anthropic", "gemini"], default="")
    run_p.add_argument("--judge-model", default="")
    run_p.add_argument("--judge-base-url", default="")
    run_p.add_argument("--judge-api-key-env", default=None)
    run_p.add_argument("--min-pass-rate", type=float, default=None)
    run_p.add_argument("--max-cost-usd", type=float, default=None)
    run_p.add_argument("--out", default="", help="Write JSON results to path")
    run_p.add_argument("--html", default="", help="Write standalone interactive HTML dashboard to path")
    run_p.add_argument("--markdown", action="store_true")
    run_p.add_argument("--github-summary", action="store_true", help="Append Markdown report to $GITHUB_STEP_SUMMARY")

    diff_p = sub.add_parser("diff", help="Compare baseline and candidate JSON result files")
    diff_p.add_argument("baseline", help="Baseline JSON report path")
    diff_p.add_argument("candidate", help="Candidate JSON report path")
    diff_p.add_argument("--fail-on-regression", action="store_true")
    diff_p.add_argument("--fail-on-partial-regression", action="store_true")
    diff_p.add_argument("--html", default="", help="Write standalone interactive HTML diff dashboard to path")
    diff_p.add_argument("--markdown", action="store_true")
    diff_p.add_argument("--github-summary", action="store_true")

    val_p = sub.add_parser("validate", help="Validate an evaluation suite JSON file")
    val_p.add_argument("suite", help="Path to evaluation suite JSON file")

    args = parser.parse_args(argv)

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
        except (OSError, json.JSONDecodeError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        report = diff_runs(base, cand)
        md = format_diff_markdown(report)
        if args.html:
            Path(args.html).write_text(render_diff_html(base, cand, report), encoding="utf-8")
        if args.github_summary:
            _write_github_summary(md)
        print(md if args.markdown else format_diff_text(report), end="")
        if args.fail_on_regression and report.regressions:
            return 1
        if args.fail_on_partial_regression and (report.regressions or report.partial_regressions):
            return 1
        return 0

    default_env = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(args.provider, "")
    api_key_env = default_env if args.api_key_env is None else args.api_key_env

    cache_obj: ResponseCache | None = None
    try:
        suite = load_suite(args.suite)
        provider = _build_provider(
            provider_name=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=api_key_env,
            temperature=args.temperature,
            timeout_s=args.timeout,
            max_retries=args.max_retries,
            fixtures_path=args.fixtures,
        )
        judge_provider: Provider | None = None
        if args.judge_provider:
            j_default_env = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gemini": "GEMINI_API_KEY",
            }.get(args.judge_provider, "")
            j_env = j_default_env if args.judge_api_key_env is None else args.judge_api_key_env
            judge_provider = _build_provider(
                provider_name=args.judge_provider,
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key_env=j_env,
                temperature=0.0,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
            )
        if args.cache:
            cache_obj = ResponseCache(args.cache)
        result = run_suite(
            suite,
            provider,
            trials=args.trials,
            workers=args.workers,
            tag_filter=args.tag or None,
            cache=cache_obj,
            judge_provider=judge_provider,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    finally:
        if cache_obj is not None:
            cache_obj.close()

    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.html:
        Path(args.html).write_text(render_run_html(result), encoding="utf-8")

    md = format_run_markdown(result)
    if args.github_summary:
        _write_github_summary(md)
    print(md if args.markdown else format_run_text(result), end="")

    if args.min_pass_rate is not None and result.pass_rate < args.min_pass_rate:
        return 1
    if args.max_cost_usd is not None and result.total_cost_usd > args.max_cost_usd:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
