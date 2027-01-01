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
    Stdlib-only Python 3.11+ CLI, single-file <code>.pyz</code> zipapp, and library for running LLM and multi-turn agent evaluations in CI. Talks natively to OpenAI, Anthropic, Gemini, Ollama, recorded cassettes, and offline mocks with accurate cached/reasoning token accounting, paired bootstrap regression diffing, and standalone workbench HTML reports.
  </p>
  <p>
    <a href="https://github.com/Kxwie-Studios/evalspec/releases/latest">Releases</a> ·
    <a href="./CHANGELOG.md">Changelog</a> ·
    <a href="./SECURITY.md">Security</a> ·
    <a href="https://github.com/Kxwie-Studios/pe-lens">pe-lens</a>
  </p>
</div>

## What it does

- **Zero external dependencies**: Pure Python 3.11+ standard library (`urllib`, `sqlite3`, `tomllib`, `csv`, `xml.etree`, `subprocess`, `concurrent.futures`).
- **7 provider adapters + SSE streaming & cassette replay**: `openai`, `openai-responses`, `anthropic` (exact `0.10x` cache-read / `1.25x` cache-write billing and HTTP 529 retry), `gemini` (`thought` filtering, `thoughtSignature`, reasoning token accounting), `ollama`, `mock`, and `replay` (deterministic git-diffable JSON cassettes recorded via `--record`). Passing `--stream` captures `ttft_ms`, `tokens_per_sec`, and suite `p50_ttft_ms`.
- **Live MCP & command tools + composite graders**: Connect stdio JSON-RPC 2.0 `mcp_servers` (auto-discovering `tools/list` schemas and recording `tool_interactions` into cassettes) or sandboxed argv-only `command_tools` alongside `mock_tools`. Grade with `exact`, `contains`, `not_contains`, `regex`, `json_valid`, recursive Draft 2020-12 `json_schema`, `json_path`, `tool_calls` (with `arg_schemas`, `min_calls`, `max_calls`, `strict_order`), `max_turns`, `max_latency_ms`, `max_ttft_ms`, `max_tokens`, `max_cost_usd`, `any_of`, `all_of`, timeout-bounded `command`, and cached `llm_judge` (supporting pairwise `reference`/`swap_order` A/B comparison and `samples: N` majority voting).
- **Reusable GitHub Action (`action.yml`), checkpointing & prompt matrix**: Drop `uses: Kxwie-Studios/evalspec@v2.3.0` into CI workflows, resume interrupted runs via `--checkpoint`, throttle calls with `--max-rpm`, watch suites live with `--watch`, and compare model x prompt combinations with `evalspec matrix --target ... --system-file ...`.
- **Workbench HTML reports & statistical diffing**: Single-file dark/light workbench HTML for `run` (per-trial heatmap + turn waterfall), `diff` (inline output/tool diff, paired bootstrap 95% CI, McNemar p-value, p95 latency delta, per-grader regression attribution, `--out diff.json`), and `matrix` (Pareto plot + clickable heatmap), alongside `--junit`, `--sarif`, and `--github-summary`.

## Requirements

- Python 3.11 or newer

## Usage

Run directly from source, via the release `evalspec-2.3.0.pyz` zipapp, or install in editable mode:

```bash
pip install -e .
```

### Validate, record, and run a suite

```bash
python -m evalspec validate examples/re_triage_suite.json
python -m evalspec run examples/re_triage_suite.json --provider mock --trials 3 --record tests.cassette.json --out baseline.json --html report.html
python -m evalspec run examples/re_triage_suite.json --provider replay --cassette tests.cassette.json --min-pass-rate 1.0
```

### Diff runs and compare model/prompt matrices

```bash
python -m evalspec diff baseline.json candidate.json --fail-on-regression --min-confidence 0.95 --out diff.json --html diff.html --markdown
python -m evalspec matrix examples/re_triage_suite.json --target mock:gpt-4.1-mini --target mock:gpt-4.1-nano --system-file v1=prompts/v1.txt --system-file v2=prompts/v2.txt --html matrix.html
python -m evalspec init --ci
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT, see [LICENSE](LICENSE).
