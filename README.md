<div align="center">
  <img src="./logo.svg" width="80" height="80" alt="evalspec logo" />
  <h1>evalspec</h1>
  <p><strong>Zero-dependency LLM and agent evaluation runner in Python</strong></p>
  <p>
    <a href="https://github.com/Kxwie-Studios/evalspec/releases/latest"><img src="https://img.shields.io/github/v/release/Kxwie-Studios/evalspec?style=flat-square" alt="Release" /></a>
    <a href="https://github.com/Kxwie-Studios/evalspec/actions"><img src="https://img.shields.io/github/actions/workflow/status/Kxwie-Studios/evalspec/ci.yml?branch=main&style=flat-square" alt="CI" /></a>
    <a href="#requirements"><img src="https://img.shields.io/badge/Python-3.11%2B-informational?style=flat-square" alt="Python 3.11+" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="License: MIT" /></a>
  </p>
  <p>
    Stdlib-only Python 3.11+ CLI, single-file <code>.pyz</code> zipapp, and library for running LLM and multi-turn agent evaluations in CI. Talks natively to OpenAI-compatible APIs, Anthropic, Gemini, Ollama, and offline mocks with SQLite caching, USD cost caps, regression diffing, and single-file HTML reports.
  </p>
  <p>
    <a href="https://github.com/Kxwie-Studios/evalspec/releases/latest">Releases</a> ·
    <a href="./CHANGELOG.md">Changelog</a> ·
    <a href="./SECURITY.md">Security</a> ·
    <a href="https://github.com/Kxwie-Studios/pe-lens">pe-lens</a>
  </p>
</div>

## Features

- **Zero external dependencies**: Pure Python 3.11+ standard library (`urllib`, `sqlite3`, `tomllib`, `csv`, `xml.etree`, `concurrent.futures`).
- **6 Provider Adapters**: `openai` (Chat Completions), `openai-responses` (`/v1/responses` with reasoning tokens), `anthropic` (Messages API with HTTP 529 retry), `gemini` (`generateContent` with merged parallel tool calls, `thought` filtering, and `thoughtSignature`), `ollama` (multi-turn `/api/chat` with tool calls), and `mock` (offline deterministic CI replay), all with jittered exponential backoff and HTTP-date `Retry-After`.
- **Recursive JSON Schema & Rubric Graders**: `exact`, `contains`, `not_contains`, `regex`, `json_valid`, recursive Draft 2020-12 `json_schema`, `json_path`, `tool_calls`, `max_latency_ms`, `max_tokens`, `max_cost_usd`, and cached/cost-tracked `llm_judge`.
- **Multi-Turn Traces & Matrix Runs**: Record turn-by-turn agent tool loops (`max_turns` + `mock_tools`), compare models side-by-side with `evalspec matrix`, and scaffold suites + CI workflows with `evalspec init --ci`.
- **Interactive HTML Dashboards & CI Exports**: Single-file dark/light HTML reports for `run` (turn-by-turn traces + live filter), `diff` (all-trial side-by-side comparison + McNemar p-value), and `matrix` (Pareto cost-vs-accuracy chart), plus `--junit`, `--sarif`, `--github-summary`, `.toml`/`.json` suites, and `--min-confidence` / `--fail-on-error` gates.

## Requirements

- Python 3.11 or newer

## Usage

Run directly from source, via the release `evalspec-2.1.0.pyz` zipapp, or install in editable mode:

```bash
pip install -e .
```

### Validate & run a suite

```bash
# Offline deterministic run with JSON + interactive HTML dashboard
python -m evalspec validate examples/re_triage_suite.json
python -m evalspec run examples/re_triage_suite.json --provider mock --out baseline.json --html report.html

# Native Anthropic or Gemini with SQLite cache and cost budget gate
export ANTHROPIC_API_KEY="sk-ant-..."
python -m evalspec run examples/re_triage_suite.json --provider anthropic --model claude-sonnet-4 --trials 3 --cache .evalcache.db --max-cost-usd 0.50 --out candidate.json

export GEMINI_API_KEY="..."
python -m evalspec run examples/re_triage_suite.json --provider gemini --model gemini-2.5-flash --html report.html

# Local Ollama model
python -m evalspec run examples/re_triage_suite.json --provider ollama --model qwen2.5:14b --trials 3 --out candidate.json
```

### Diff two runs or compare a model matrix

```bash
python -m evalspec diff baseline.json candidate.json --fail-on-regression --min-confidence 0.95 --html diff.html --markdown --github-summary
python -m evalspec matrix examples/re_triage_suite.json --target mock:gpt-4.1-mini --target mock:gpt-4.1-nano --html matrix.html
python -m evalspec init --ci
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT (see [LICENSE](LICENSE)).
