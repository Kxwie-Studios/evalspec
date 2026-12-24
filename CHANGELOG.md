# Changelog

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
