import json
import tempfile
import unittest
from pathlib import Path

from evalspec import diff_runs, load_suite, run_suite, validate_suite
from evalspec.cli import main
from evalspec.graders import grade_assertion
from evalspec.models import EvalCase, EvalSuite, ProviderResponse, ToolCall
from evalspec.providers import MockProvider, Provider


class FlakyProvider(Provider):
    def __init__(self) -> None:
        self.name = "flaky"
        self.model = "flaky-v1"
        self.calls = 0

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        self.calls += 1
        content = "OK" if self.calls % 2 == 0 else "NOPE"
        return ProviderResponse(content=content, latency_ms=10.0, prompt_tokens=5, completion_tokens=2, model=self.model)


class EvalSpecTests(unittest.TestCase):
    def test_all_core_graders(self) -> None:
        resp = ProviderResponse(
            content='```json\n{"verdict": "hardened", "score": 42, "nested": {"ok": true}}\n```',
            tool_calls=[
                ToolCall("pe_lens_scan", {"path": "a.exe", "json": True}),
                ToolCall("summarize", {"format": "json"}),
            ],
            latency_ms=45.0,
            prompt_tokens=30,
            completion_tokens=20,
            model="test",
        )

        self.assertTrue(grade_assertion({"type": "json_valid"}, resp).passed)
        self.assertTrue(
            grade_assertion(
                {
                    "type": "json_schema",
                    "required": ["verdict", "score"],
                    "properties": {
                        "verdict": {"type": "string", "enum": ["clean", "hardened"]},
                        "score": {"type": "integer", "min": 0, "max": 100},
                    },
                },
                resp,
            ).passed
        )
        self.assertTrue(grade_assertion({"type": "json_path", "path": "nested.ok", "equals": True}, resp).passed)
        self.assertTrue(
            grade_assertion(
                {
                    "type": "tool_calls",
                    "required": ["pe_lens_scan", "summarize"],
                    "forbidden": ["exec_binary"],
                    "ordered": True,
                    "args": {"pe_lens_scan": {"path": "a.exe"}},
                },
                resp,
            ).passed
        )
        self.assertTrue(grade_assertion({"type": "max_latency_ms", "limit": 100}, resp).passed)
        self.assertTrue(grade_assertion({"type": "max_tokens", "limit": 60}, resp).passed)
        self.assertFalse(grade_assertion({"type": "max_tokens", "limit": 10}, resp).passed)
        self.assertFalse(grade_assertion({"type": "not_contains", "value": "hardened"}, resp).passed)

    def test_exact_and_regex_graders(self) -> None:
        resp = ProviderResponse(content="  hello world  ")
        self.assertTrue(grade_assertion({"type": "exact", "value": "hello world"}, resp).passed)
        self.assertTrue(grade_assertion({"type": "exact", "value": "HELLO WORLD", "case_sensitive": False}, resp).passed)
        self.assertTrue(grade_assertion({"type": "regex", "pattern": r"hello\s+world"}, resp).passed)

    def test_example_re_triage_suite_runs_cleanly(self) -> None:
        suite_path = Path(__file__).resolve().parent.parent / "examples" / "re_triage_suite.json"
        self.assertEqual(validate_suite(suite_path), [])
        suite = load_suite(suite_path)
        result = run_suite(suite, MockProvider(), trials=2, workers=2)
        self.assertEqual(result.total_cases, 4)
        self.assertEqual(result.passed_cases, 4)
        self.assertEqual(result.pass_rate, 1.0)
        self.assertEqual(result.pass_at_k_rate, 1.0)

    def test_pass_at_k_distinguishes_flaky_trials(self) -> None:
        suite = EvalSuite(
            name="flaky",
            cases=[EvalCase(id="c1", prompt="ping", assertions=[{"type": "exact", "value": "OK"}])],
        )
        result = run_suite(suite, FlakyProvider(), trials=2, workers=1)
        self.assertFalse(result.cases[0].passed)
        self.assertEqual(result.cases[0].pass_rate, 0.5)
        self.assertTrue(result.cases[0].pass_at_k)
        self.assertEqual(result.pass_rate, 0.0)
        self.assertEqual(result.pass_at_k_rate, 1.0)

    def test_diff_detects_regressions_and_improvements(self) -> None:
        baseline = {
            "suite": "s",
            "model": "v1",
            "pass_rate": 0.5,
            "p50_latency_ms": 100.0,
            "cases": [
                {"id": "a", "passed": True},
                {"id": "b", "passed": False},
            ],
        }
        candidate = {
            "suite": "s",
            "model": "v2",
            "pass_rate": 0.5,
            "p50_latency_ms": 80.0,
            "cases": [
                {"id": "a", "passed": False},
                {"id": "b", "passed": True},
            ],
        }
        diff = diff_runs(baseline, candidate)
        self.assertEqual(diff.regressions, ["a"])
        self.assertEqual(diff.improvements, ["b"])
        self.assertEqual(diff.p50_latency_delta_ms, -20.0)

    def test_cli_run_and_diff_exit_codes(self) -> None:
        suite_path = Path(__file__).resolve().parent.parent / "examples" / "re_triage_suite.json"
        with tempfile.TemporaryDirectory() as tmp:
            base_out = Path(tmp) / "base.json"
            cand_out = Path(tmp) / "cand.json"
            bad_fixtures = Path(tmp) / "bad.json"
            bad_fixtures.write_text(json.dumps({"packed-pe-json": {"content": "not json"}}), encoding="utf-8")

            rc_ok = main(["run", str(suite_path), "--provider", "mock", "--out", str(base_out), "--min-pass-rate", "1.0"])
            self.assertEqual(rc_ok, 0)

            rc_fail = main(
                [
                    "run",
                    str(suite_path),
                    "--provider",
                    "mock",
                    "--fixtures",
                    str(bad_fixtures),
                    "--out",
                    str(cand_out),
                    "--min-pass-rate",
                    "1.0",
                ]
            )
            self.assertEqual(rc_fail, 1)

            rc_reg = main(["diff", str(base_out), str(cand_out), "--fail-on-regression"])
            self.assertEqual(rc_reg, 1)


if __name__ == "__main__":
    unittest.main()
