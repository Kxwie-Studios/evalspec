# evalspec

**LLM & agent evaluation harness** in Python.

[![CI](https://img.shields.io/github/actions/workflow/status/Kxwie-Studios/evalspec/ci.yml?branch=main&style=flat-square)](https://github.com/Kxwie-Studios/evalspec/actions)
[![Release](https://img.shields.io/github/v/release/Kxwie-Studios/evalspec?style=flat-square)](https://github.com/Kxwie-Studios/evalspec/releases/latest)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-informational?style=flat-square)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](./LICENSE)

Zero-dependency Python 3.11+ CLI and library for running deterministic LLM and agent evaluations in CI. Supports declarative JSON test suites, structured JSON/schema/path assertions, agent tool-call trajectory checks, multi-trial `pass@k` reliability scoring, OpenAI-compatible and local Ollama providers, and baseline-vs-candidate regression diffing.

See [Releases](https://github.com/Kxwie-Studios/evalspec/releases/latest), [CHANGELOG.md](./CHANGELOG.md), and [SECURITY.md](./SECURITY.md). Includes an example reverse-engineering triage suite paired with [pe-lens](https://github.com/Kxwie-Studios/pe-lens).

## Features

- **Zero mandatory dependencies**: Pure Python 3.11+ standard library (`urllib`, `concurrent.futures`, `dataclasses`).
- **Deterministic graders**: `exact`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `json_path`, `tool_calls` (required/ordered/forbidden tools and argument assertions), `max_latency_ms`, and `max_tokens`.
- **Multi-trial reliability**: Run `--trials K` per case to compute `pass@k` and mean pass rates across non-deterministic model outputs.
- **Provider adapters**: Built-in `openai` (any OpenAI-compatible endpoint: OpenAI, OpenRouter, vLLM, LM Studio), `ollama` (local inference), and `mock` (offline deterministic CI replay).
- **Regression gating**: Compare saved JSON runs with `evalspec diff baseline.json candidate.json --fail-on-regression` to catch regressions in CI.

## Requirements

- Python 3.11 or newer

## Usage

Run directly without installation or install in editable mode:

```bash
pip install -e .
```

### Validate & run a suite

```bash
# Offline deterministic run against the included reverse-engineering triage suite
python -m evalspec validate examples/re_triage_suite.json
python -m evalspec run examples/re_triage_suite.json --provider mock --out baseline.json

# Run against a local Ollama model
python -m evalspec run examples/re_triage_suite.json --provider ollama --model qwen2.5:14b --trials 3 --out candidate.json

# Run against an OpenAI-compatible API
export OPENAI_API_KEY="sk-..."
python -m evalspec run examples/re_triage_suite.json --provider openai --model gpt-4.1-mini --min-pass-rate 0.9 --out candidate.json
```

### Diff two runs for regressions

```bash
python -m evalspec diff baseline.json candidate.json --fail-on-regression --markdown
```

## Suite Format

```json
{
  "name": "re-triage",
  "system": "You are a binary analysis assistant. Return strict JSON.",
  "cases": [
    {
      "id": "packed-pe-verdict",
      "prompt": "Classify a PE32+ binary with RWX .upx0 (entropy 7.81), 1 TLS callback, and 2 imports.",
      "assertions": [
        { "type": "json_valid" },
        { "type": "json_schema", "required": ["verdict", "confidence"], "properties": { "verdict": { "enum": ["packed-or-obfuscated", "hardened", "clean"] } } },
        { "type": "json_path", "path": "verdict", "equals": "packed-or-obfuscated" },
        { "type": "max_latency_ms", "limit": 5000 }
      ]
    }
  ]
}
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
