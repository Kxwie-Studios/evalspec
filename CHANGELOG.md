# Changelog

## v1.0.0

- Initial Python 3.11+ release with zero mandatory external dependencies.
- Added declarative JSON eval suite runner (`evalspec run`), suite validator (`evalspec validate`), and baseline-vs-candidate regression differ (`evalspec diff`).
- Added deterministic graders: `exact`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `json_path`, `tool_calls`, `max_latency_ms`, and `max_tokens`.
- Added OpenAI-compatible HTTP provider, local Ollama provider, and deterministic offline `mock` provider for CI.
- Added multi-trial `pass@k` scoring, p50/p95 latency summaries, CI pass-rate / regression exit-code gating, Markdown output, and an example reverse-engineering triage suite.
