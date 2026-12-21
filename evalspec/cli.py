import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .diff import diff_runs
from .providers import MockProvider, OllamaProvider, OpenAICompatProvider, Provider
from .report import (
    format_diff_markdown,
    format_diff_text,
    format_run_markdown,
    format_run_text,
)
from .runner import load_suite, run_suite, validate_suite


def _build_provider(args: argparse.Namespace) -> Provider:
    if args.provider == "mock":
        fixtures = None
        if args.fixtures:
            fixtures = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
        return MockProvider(fixtures=fixtures, model=args.model or "mock-v1")
    if args.provider == "openai":
        if not args.model:
            raise ValueError("--model is required for provider 'openai'")
        return OpenAICompatProvider(
            model=args.model,
            base_url=args.base_url or "https://api.openai.com/v1",
            api_key_env=args.api_key_env,
            temperature=args.temperature,
        )
    if args.provider == "ollama":
        if not args.model:
            raise ValueError("--model is required for provider 'ollama'")
        return OllamaProvider(
            model=args.model,
            base_url=args.base_url or "http://localhost:11434",
            temperature=args.temperature,
        )
    raise ValueError(f"unknown provider: {args.provider}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalspec", description="Deterministic LLM & agent evaluation harness")
    parser.add_argument("-V", "--version", action="version", version=f"evalspec {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute an evaluation suite")
    run_p.add_argument("suite", help="Path to evaluation suite JSON file")
    run_p.add_argument("--provider", choices=["mock", "openai", "ollama"], default="mock")
    run_p.add_argument("--model", default="")
    run_p.add_argument("--base-url", default="")
    run_p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run_p.add_argument("--fixtures", default="", help="Optional mock response fixtures JSON")
    run_p.add_argument("--temperature", type=float, default=0.0)
    run_p.add_argument("--trials", type=int, default=1)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--tag", default="", help="Only run cases with this tag")
    run_p.add_argument("--min-pass-rate", type=float, default=None)
    run_p.add_argument("--out", default="", help="Write JSON results to path")
    run_p.add_argument("--markdown", action="store_true")

    diff_p = sub.add_parser("diff", help="Compare baseline and candidate JSON result files")
    diff_p.add_argument("baseline", help="Baseline JSON report path")
    diff_p.add_argument("candidate", help="Candidate JSON report path")
    diff_p.add_argument("--fail-on-regression", action="store_true")
    diff_p.add_argument("--markdown", action="store_true")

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
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        report = diff_runs(base, cand)
        print(format_diff_markdown(report) if args.markdown else format_diff_text(report), end="")
        if args.fail_on_regression and report.regressions:
            return 1
        return 0

    try:
        suite = load_suite(args.suite)
        provider = _build_provider(args)
        result = run_suite(
            suite,
            provider,
            trials=args.trials,
            workers=args.workers,
            tag_filter=args.tag or None,
        )
    except (OSError, ValueError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")

    print(format_run_markdown(result) if args.markdown else format_run_text(result), end="")

    if args.min_pass_rate is not None and result.pass_rate < args.min_pass_rate:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
