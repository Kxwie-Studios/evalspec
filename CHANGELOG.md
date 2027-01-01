# Changelog

## v2.3.0

### Added
- **SSE Streaming, TTFT & Throughput Telemetry (`evalspec/providers.py`, `--stream`, `max_ttft_ms`)**: Added stdlib SSE/NDJSON streaming support across OpenAI, Anthropic, Gemini, and Ollama recording per-trial `ttft_ms`, `tokens_per_sec`, and suite `p50_ttft_ms`, plus a `max_ttft_ms` latency grader.
- **Live Stdio MCP Server & Sandboxed CLI Command Tools (`evalspec/tools.py`, `evalspec/cassette.py`)**: Added `McpStdioClient` (JSON-RPC 2.0 `initialize`, `tools/list`, `tools/call`) and allowlisted `command_tools` (argv-only, no shell) for live multi-turn agent evaluations, with deterministic `tool_interactions` cassette recording and offline replay.
- **Pairwise Position-Swapped & Majority-Vote `llm_judge` (`evalspec/graders.py`)**: Upgraded `llm_judge` with pairwise A/B `reference`/`baseline` comparison (`swap_order: true` to mitigate position bias), multi-sample majority voting (`samples: N`), and structured JSON `response_format` enforcement.
- **Reusable GitHub Action (`action.yml`)**: Added a composite GitHub Action running `evalspec` with zero external dependencies and exporting `pass-rate`, `json-path`, and `html-path` outputs.

## v2.2.0

### Added
- **Deterministic Cassette Record & Replay (`evalspec/cassette.py`, `--record`, `--provider replay --cassette`)**: records normalized provider exchanges into sorted, git-diffable JSON cassettes (never storing credentials/headers) for offline deterministic CI replay with `--non-strict` and `--update-cassette` controls.
- **Paired Bootstrap CI, p95 Latency Delta & Grader Attribution (`evalspec/diff.py`, `diff --out`)**: adds deterministic paired bootstrap 95% confidence intervals and p-values over trial deltas (preventing McNemar small-suite bypasses when `n < 6`), tracks `p95_latency_delta_ms`, attributes regressions to newly failing graders (`grader_regressions`), and writes structured diff JSON via `--out`.
- **Expanded Agent & Composite Graders (`evalspec/graders.py`)**: adds `tool_calls` `arg_schemas`, `min_calls`, `max_calls`, and `strict_order`; `max_turns`; `any_of` and `all_of` composite assertions; timeout-bounded `command` verifier; and stateful/arg-matched `mock_tools` rules (`when`/`default` and `sequence`) directly in JSON/TOML suites.
- **Prompt Matrix Variants, Rate Limiter, Checkpointing & Watch Mode**: exposes `--system-file [label=]path` prompt variants plus `--judge-provider`, `--temperature`, `--max-tokens`, `--base-url`, and `--max-rpm` in `evalspec matrix`, adds thread-safe token-bucket `--max-rpm`, JSONL `--checkpoint` resume, `--watch` re-run mode, and TTY-aware live stderr progress output.
- **Workbench HTML Report Overhaul (`evalspec/html_report.py`)**: replaces card grids with a flat desktop workbench shell featuring a hairline metric strip, master-detail Run view with per-trial heatmap squares and multi-turn latency/token waterfall, inline line-diff + tool-call diff in Diff view, and non-overlapping Pareto chart + clickable `(case, target)` heatmap cells in Matrix view.

### Fixed
- Fixed Anthropic cached-token cost accounting (`cached_included_in_prompt=False`, `0.10x` cache read, `1.25x` `cache_creation_input_tokens`) and OpenAI `0.50x` cached-read pricing in `evalspec/pricing.py` and `evalspec/providers.py`.
- Included `reasoning_tokens` (such as Gemini `thoughtsTokenCount`) in `TrialResult.total_tokens`, `SuiteResult.total_tokens`, and the `max_tokens` grader.

## v2.1.0

### Added
- Added `openai-responses` (`/v1/responses`), `evalspec matrix`, `evalspec init --ci`, TOML suite support, recursive Draft 2020-12 `json_schema`, JUnit XML and SARIF 2.1.0 exports, Anthropic HTTP 529 retry, Gemini `thought` filtering and `thoughtSignature` forwarding, and multi-turn traces.

## v2.0.0

### Added
- **Standalone Interactive HTML Dashboards (`--html`)**: zero-dependency dark/light single-file HTML dashboards for both `evalspec run` (KPIs, latency/pass-rate SVG chart, tag/status filters, expandable trial outputs, tool-call pills, assertion details) and `evalspec diff` (side-by-side baseline vs candidate regression inspection).
- **Native Anthropic & Gemini Providers (`--provider anthropic|gemini`)**: zero-dependency HTTP adapters for Anthropic Messages API and Google Gemini `generateContent` API with tool-use and multi-turn conversation translation.
- **Multi-Turn Agent Tool Loops (`mock_tools`, `max_turns`)**: executes multi-turn tool-call loops against deterministic mock tool outputs and grades full cross-turn tool trajectories.
- **USD Cost Accounting (`evalspec/pricing.py`, `max_cost_usd`, `--max-cost-usd`)**: per-trial and suite token cost estimation across OpenAI, Anthropic, and Gemini models with CI budget gating.
- **JSONL & CSV Datasets (`evalspec/datasets.py`)**: supports external `.jsonl` and `.csv` dataset files with `{{variable}}` `case_template` expansion.
- **Rubric Judge Grader (`llm_judge`) & SQLite Response Cache (`--cache`)**: model-graded rubric assertions (`--judge-provider`) and thread-safe WAL SQLite response caching for fast re-runs.
- **GitHub Actions Integration (`--github-summary`)**: appends Markdown run/diff summaries directly to `$GITHUB_STEP_SUMMARY`.

### Fixed
- Added exponential-backoff HTTP retries on `429`/`5xx`/network faults and per-trial error isolation so a transient provider error fails only that trial instead of crashing the suite.
- Made `--temperature` optional (`None` omits the field for reasoning models like `o3`/`o4-mini`), allowed keyless localhost OpenAI-compatible endpoints, validated `http`/`https` URLs, handled `"usage": null` / empty `choices`, and wrapped `OllamaProvider` and `diff` file I/O errors cleanly.
- Eliminated Python `bool == int` type confusion across `json_schema` (`min`/`max`/`enum`), `json_path`, and `tool_calls` argument matching; caught invalid `regex` patterns in both `validate` and `grade_assertion`; escaped `|` and newlines in Markdown tables.
- Switched concurrency to `(case, trial)` granularity, used linear interpolation for `p50`/`p95` latency, reported distinct `pass^k`, `mean_trial_pass_rate`, and `pass@k`, persisted full trial outputs/tool calls/tokens/errors in JSON, and tracked `added_cases`, `removed_cases`, and `partial_regressions` in `diff`.

## v1.0.0

- Initial Python 3.11+ release with zero mandatory external dependencies.
- Added declarative JSON eval suite runner (`evalspec run`), suite validator (`evalspec validate`), and baseline-vs-candidate regression differ (`evalspec diff`).
- Added deterministic graders: `exact`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `json_path`, `tool_calls`, `max_latency_ms`, and `max_tokens`.
- Added OpenAI-compatible HTTP provider, local Ollama provider, and deterministic offline `mock` provider for CI.
- Added multi-trial `pass@k` scoring, p50/p95 latency summaries, CI pass-rate / regression exit-code gating, Markdown output, and an example reverse-engineering triage suite.
