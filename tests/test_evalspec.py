import http.server
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from evalspec import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatProvider,
    OpenAIResponsesProvider,
    Provider,
    ResponseCache,
    diff_runs,
    estimate_cost_usd,
    format_junit_xml,
    format_sarif,
    load_suite,
    render_diff_html,
    render_matrix_html,
    render_run_html,
    run_matrix,
    run_suite,
    validate_suite,
)
from evalspec.cli import main
from evalspec.graders import grade_assertion
from evalspec.models import EvalCase, EvalSuite, ProviderResponse, ToolCall
from evalspec.report import format_run_markdown


class FlakyProvider(Provider):
    def __init__(self) -> None:
        self.name = "flaky"
        self.model = "flaky-v1"
        self.calls = 0

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        self.calls += 1
        content = "OK" if self.calls % 2 == 0 else "NOPE"
        return ProviderResponse(content=content, latency_ms=10.0 * self.calls, prompt_tokens=5, completion_tokens=2, model=self.model)


class FailingProvider(Provider):
    def __init__(self) -> None:
        self.name = "broken"
        self.model = "broken-v1"

    def complete(self, case: EvalCase, system_prompt: str | None) -> ProviderResponse:
        raise RuntimeError("upstream 503 overloaded")


class _StubHandler(http.server.BaseHTTPRequestHandler):
    routes: dict[str, Any] = {}
    calls: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        body = json.loads(raw) if raw else {}
        self.calls.append({"path": self.path, "headers": dict(self.headers), "body": body})
        handler = self.routes.get(self.path)
        if handler is None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"not found"}')
            return
        status, resp_payload = handler(body, dict(self.headers))
        encoded = json.dumps(resp_payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        return


class EvalSpecTests(unittest.TestCase):
    def test_all_core_graders_and_strict_bool_int_semantics(self) -> None:
        resp = ProviderResponse(
            content='```json\n{"verdict": "hardened", "score": 42, "flag": true, "nested": {"ok": true, "count": 1}}\n```',
            tool_calls=[
                ToolCall("pe_lens_scan", {"path": "a.exe", "json": True}),
                ToolCall("summarize", {"format": "json"}),
            ],
            latency_ms=45.0,
            prompt_tokens=30,
            completion_tokens=20,
            model="gpt-4.1-mini",
            cost_usd=0.000044,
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
        self.assertFalse(
            grade_assertion(
                {"type": "json_schema", "properties": {"flag": {"min": 0, "max": 5}}},
                resp,
            ).passed
        )
        self.assertFalse(
            grade_assertion(
                {"type": "json_schema", "properties": {"flag": {"enum": [1, 2]}}},
                resp,
            ).passed
        )
        self.assertTrue(grade_assertion({"type": "json_path", "path": "nested.ok", "equals": True}, resp).passed)
        self.assertFalse(grade_assertion({"type": "json_path", "path": "nested.ok", "equals": 1}, resp).passed)
        self.assertFalse(grade_assertion({"type": "json_path", "path": "nested.count", "equals": True}, resp).passed)
        self.assertTrue(
            grade_assertion(
                {
                    "type": "tool_calls",
                    "required": ["pe_lens_scan", "summarize"],
                    "forbidden": ["exec_binary"],
                    "ordered": True,
                    "args": {"pe_lens_scan": {"path": "a.exe", "json": True}},
                },
                resp,
            ).passed
        )
        self.assertFalse(
            grade_assertion(
                {"type": "tool_calls", "args": {"pe_lens_scan": {"json": 1}}},
                resp,
            ).passed
        )
        self.assertTrue(grade_assertion({"type": "max_latency_ms", "limit": 100}, resp).passed)
        self.assertTrue(grade_assertion({"type": "max_tokens", "limit": 60}, resp).passed)
        self.assertFalse(grade_assertion({"type": "max_tokens", "limit": 10}, resp).passed)
        self.assertTrue(grade_assertion({"type": "max_cost_usd", "limit": 0.01}, resp).passed)
        self.assertFalse(grade_assertion({"type": "max_cost_usd", "limit": 0.00001}, resp).passed)
        self.assertFalse(grade_assertion({"type": "not_contains", "value": "hardened"}, resp).passed)
        bad_re = grade_assertion({"type": "regex", "pattern": "[unclosed"}, resp)
        self.assertFalse(bad_re.passed)
        self.assertIn("invalid regex", bad_re.detail)

    def test_exact_regex_and_llm_judge_graders(self) -> None:
        resp = ProviderResponse(content="  hello world  ")
        self.assertTrue(grade_assertion({"type": "exact", "value": "hello world"}, resp).passed)
        self.assertTrue(grade_assertion({"type": "exact", "value": "HELLO WORLD", "case_sensitive": False}, resp).passed)
        self.assertTrue(grade_assertion({"type": "regex", "pattern": r"hello\s+world"}, resp).passed)

        judge = MockProvider(
            fixtures={"judge:c1": {"content": '{"pass": true, "score": 0.92, "reason": "accurate summary"}'}}
        )
        case = EvalCase(id="c1", prompt="greet", assertions=[])
        res = grade_assertion(
            {"type": "llm_judge", "rubric": "Must greet cleanly", "min_score": 0.8},
            resp,
            judge_provider=judge,
            case=case,
        )
        self.assertTrue(res.passed)
        self.assertAlmostEqual(res.score or 0.0, 0.92, places=2)
        self.assertFalse(grade_assertion({"type": "llm_judge", "rubric": "Must greet"}, resp).passed)

    def test_example_re_triage_suite_runs_cleanly_including_multiturn(self) -> None:
        suite_path = Path(__file__).resolve().parent.parent / "examples" / "re_triage_suite.json"
        self.assertEqual(validate_suite(suite_path), [])
        suite = load_suite(suite_path)
        result = run_suite(suite, MockProvider(model="gpt-4.1-mini"), trials=2, workers=3)
        self.assertEqual(result.total_cases, 5)
        self.assertEqual(result.passed_cases, 5)
        self.assertEqual(result.pass_rate, 1.0)
        self.assertEqual(result.mean_trial_pass_rate, 1.0)
        self.assertEqual(result.pass_at_k_rate, 1.0)
        self.assertGreater(result.total_cost_usd, 0.0)
        mt_case = next(c for c in result.cases if c.id == "agent-multiturn-pe-verify")
        self.assertEqual(mt_case.trials[0].turns, 2)
        self.assertEqual(mt_case.trials[0].tool_calls[0].name, "pe_lens_scan")
        self.assertIn('"verdict": "clean"', mt_case.trials[0].output)

    def test_pass_at_k_linear_percentile_and_error_isolation(self) -> None:
        suite = EvalSuite(
            name="flaky",
            cases=[EvalCase(id="c1", prompt="ping", assertions=[{"type": "exact", "value": "OK"}])],
        )
        result = run_suite(suite, FlakyProvider(), trials=2, workers=1)
        self.assertFalse(result.cases[0].passed)
        self.assertEqual(result.cases[0].pass_rate, 0.5)
        self.assertTrue(result.cases[0].pass_at_k)
        self.assertEqual(result.pass_rate, 0.0)
        self.assertEqual(result.mean_trial_pass_rate, 0.5)
        self.assertEqual(result.pass_at_k_rate, 1.0)
        self.assertAlmostEqual(result.p50_latency_ms, 15.0, places=2)

        err_result = run_suite(suite, FailingProvider(), trials=1, workers=1)
        self.assertEqual(err_result.passed_cases, 0)
        self.assertEqual(err_result.error_trials, 1)
        self.assertIn("503", err_result.cases[0].trials[0].error or "")

        empty_override = MockProvider(fixtures={"c1": {}})
        c_with_mock = EvalCase(
            id="c1",
            prompt="p",
            assertions=[{"type": "exact", "value": "OK"}],
            mock_response={"content": "OK"},
        )
        self.assertEqual(empty_override.complete(c_with_mock, None).content, "")

    def test_datasets_cache_and_markdown_escaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl = tmp_dir / "rows.jsonl"
            jsonl.write_text(
                json.dumps({"id": "j1", "topic": "PE32+", "mock_content": "PE32+ header"}) + "\n",
                encoding="utf-8",
            )
            suite_file = tmp_dir / "suite.json"
            suite_file.write_text(
                json.dumps(
                    {
                        "name": "ds-suite",
                        "dataset": "rows.jsonl",
                        "case_template": {
                            "id": "{{id}}",
                            "prompt": "Explain {{topic}}",
                            "assertions": [{"type": "contains", "value": "{{topic}}"}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(validate_suite(suite_file), [])
            suite = load_suite(suite_file)
            self.assertEqual(len(suite.cases), 1)
            self.assertEqual(suite.cases[0].prompt, "Explain PE32+")

            csv_file = tmp_dir / "rows.csv"
            csv_file.write_text(
                "id,prompt,expected,tags,mock_content\ncsv1,Say hi|bye,hi|bye,\"tag1,tag2\",hi|bye\n",
                encoding="utf-8",
            )
            csv_suite_file = tmp_dir / "csv_suite.json"
            csv_suite_file.write_text(json.dumps({"name": "csv-suite", "dataset": "rows.csv"}), encoding="utf-8")
            csv_suite = load_suite(csv_suite_file)
            cache_db = tmp_dir / "cache.sqlite"
            with ResponseCache(cache_db) as cache:
                r1 = run_suite(csv_suite, MockProvider(), trials=1, workers=1, cache=cache)
                self.assertEqual(r1.cached_trials, 0)
                r2 = run_suite(csv_suite, MockProvider(), trials=1, workers=1, cache=cache)
                self.assertEqual(r2.cached_trials, 1)
                self.assertEqual(r2.passed_cases, 1)

            pipe_case = EvalCase(
                id="pipe|id",
                prompt="p",
                assertions=[{"type": "regex", "pattern": "foo|bar"}],
                mock_response={"content": "nope"},
            )
            pipe_res = run_suite(EvalSuite(name="pipe|suite", cases=[pipe_case]), MockProvider())
            md = format_run_markdown(pipe_res)
            self.assertIn(r"foo\|bar", md)
            self.assertIn(r"pipe\|id", md)

    def test_diff_detects_regressions_partial_added_removed_and_html(self) -> None:
        baseline = {
            "suite": "s",
            "model": "v1",
            "pass_rate": 0.5,
            "mean_trial_pass_rate": 0.625,
            "p50_latency_ms": 100.0,
            "total_tokens": 100,
            "total_cost_usd": 0.002,
            "cases": [
                {"id": "a", "passed": True, "pass_rate": 1.0, "avg_latency_ms": 50.0, "total_tokens": 40},
                {"id": "b", "passed": False, "pass_rate": 0.0, "avg_latency_ms": 50.0, "total_tokens": 30},
                {"id": "flaky", "passed": False, "pass_rate": 0.75, "avg_latency_ms": 50.0, "total_tokens": 20},
                {"id": "old", "passed": True, "pass_rate": 1.0, "avg_latency_ms": 10.0, "total_tokens": 10},
            ],
        }
        candidate = {
            "suite": "s",
            "model": "v2",
            "pass_rate": 0.5,
            "mean_trial_pass_rate": 0.5625,
            "p50_latency_ms": 80.0,
            "total_tokens": 120,
            "total_cost_usd": 0.003,
            "cases": [
                {"id": "a", "passed": False, "pass_rate": 0.0, "avg_latency_ms": 40.0, "total_tokens": 45},
                {"id": "b", "passed": True, "pass_rate": 1.0, "avg_latency_ms": 40.0, "total_tokens": 35},
                {"id": "flaky", "passed": False, "pass_rate": 0.25, "avg_latency_ms": 40.0, "total_tokens": 25},
                {"id": "new_case", "passed": True, "pass_rate": 1.0, "avg_latency_ms": 15.0, "total_tokens": 15},
            ],
        }
        diff = diff_runs(baseline, candidate)
        self.assertEqual(diff.regressions, ["a"])
        self.assertEqual(diff.improvements, ["b"])
        self.assertEqual(diff.partial_regressions, ["flaky"])
        self.assertEqual(diff.added_cases, ["new_case"])
        self.assertEqual(diff.removed_cases, ["old"])
        self.assertEqual(diff.p50_latency_delta_ms, -20.0)
        self.assertEqual(diff.total_tokens_delta, 20)

        diff_html = render_diff_html(baseline, candidate, diff)
        self.assertIn("evalspec", diff_html)
        self.assertIn("new_case", diff_html)

    def test_http_providers_retries_null_usage_anthropic_and_gemini(self) -> None:
        attempts = {"openai": 0}

        def openai_route(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            attempts["openai"] += 1
            if attempts["openai"] == 1:
                return 429, {"error": "rate_limit"}
            self.assertNotIn("temperature", body)
            return 200, {
                "model": "gpt-4.1-mini",
                "choices": [{"message": {"content": "hello openai", "tool_calls": None}}],
                "usage": None,
            }

        def ollama_route(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "model": "qwen2.5:14b",
                "message": {"content": "hello ollama", "tool_calls": []},
                "prompt_eval_count": 20,
                "eval_count": 10,
            }

        def anthropic_route(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "model": "claude-sonnet-4-20250514",
                "content": [
                    {"type": "text", "text": "hello claude"},
                    {"type": "tool_use", "id": "tu_1", "name": "scan", "input": {"path": "x.exe"}},
                ],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }

        def gemini_route(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "hello gemini"},
                                {"functionCall": {"name": "scan", "args": {"path": "y.exe"}}},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 40},
            }

        _StubHandler.calls = []
        _StubHandler.routes = {
            "/v1/chat/completions": openai_route,
            "/api/chat": ollama_route,
            "/v1/messages": anthropic_route,
            "/v1beta/models/gemini-2.5-flash:generateContent": gemini_route,
        }
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            case = EvalCase(id="h1", prompt="hi", assertions=[])
            oa = OpenAICompatProvider(
                model="gpt-4.1-mini",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key_env="UNSET_LOCAL_KEY",
                temperature=None,
                retry_base_s=0.01,
            )
            r_oa = oa.complete(case, None)
            self.assertEqual(r_oa.content, "hello openai")
            self.assertEqual(attempts["openai"], 2)

            ol = OllamaProvider(model="qwen2.5:14b", base_url=f"http://127.0.0.1:{port}")
            r_ol = ol.complete(case, None)
            self.assertEqual(r_ol.content, "hello ollama")
            self.assertEqual(r_ol.prompt_tokens, 20)

            an = AnthropicProvider(model="claude-sonnet-4", base_url=f"http://127.0.0.1:{port}", api_key_env="")
            r_an = an.complete(case, "sys")
            self.assertEqual(r_an.content, "hello claude")
            self.assertEqual(r_an.tool_calls[0].name, "scan")
            self.assertGreater(r_an.cost_usd, 0.0)

            gm = GeminiProvider(model="gemini-2.5-flash", base_url=f"http://127.0.0.1:{port}", api_key_env="")
            r_gm = gm.complete(case, "sys")
            self.assertEqual(r_gm.content, "hello gemini")
            self.assertEqual(r_gm.tool_calls[0].arguments["path"], "y.exe")
            self.assertGreater(r_gm.cost_usd, 0.0)
        finally:
            server.shutdown()
            server.server_close()

        with self.assertRaises(ValueError):
            OpenAICompatProvider(model="m", base_url="file:///etc/passwd", api_key_env="")

        self.assertGreater(estimate_cost_usd("gpt-4.1", 1000, 1000), 0.0)

    def test_cli_run_html_diff_github_summary_and_exit_codes(self) -> None:
        suite_path = Path(__file__).resolve().parent.parent / "examples" / "re_triage_suite.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_out = tmp_dir / "base.json"
            cand_out = tmp_dir / "cand.json"
            run_html = tmp_dir / "run.html"
            diff_html = tmp_dir / "diff.html"
            gh_summary = tmp_dir / "gh_summary.md"
            bad_fixtures = tmp_dir / "bad.json"
            bad_fixtures.write_text(json.dumps({"packed-pe-json": {"content": "not json"}}), encoding="utf-8")

            prev_gh = os.environ.get("GITHUB_STEP_SUMMARY")
            os.environ["GITHUB_STEP_SUMMARY"] = str(gh_summary)
            try:
                rc_ok = main(
                    [
                        "run",
                        str(suite_path),
                        "--provider",
                        "mock",
                        "--out",
                        str(base_out),
                        "--html",
                        str(run_html),
                        "--min-pass-rate",
                        "1.0",
                        "--github-summary",
                    ]
                )
                self.assertEqual(rc_ok, 0)
                self.assertTrue(run_html.exists())
                self.assertIn("evalspec", run_html.read_text(encoding="utf-8"))
                self.assertIn("### evalspec:", gh_summary.read_text(encoding="utf-8"))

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

                rc_reg = main(
                    [
                        "diff",
                        str(base_out),
                        str(cand_out),
                        "--fail-on-regression",
                        "--html",
                        str(diff_html),
                    ]
                )
                self.assertEqual(rc_reg, 1)
                self.assertTrue(diff_html.exists())

                rc_missing = main(["diff", str(tmp_dir / "missing.json"), str(cand_out)])
                self.assertEqual(rc_missing, 1)
            finally:
                if prev_gh is None:
                    os.environ.pop("GITHUB_STEP_SUMMARY", None)
                else:
                    os.environ["GITHUB_STEP_SUMMARY"] = prev_gh

    def test_v21_security_html_multiturn_providers_schema_matrix_and_ci_exports(self) -> None:
        xss_suite = EvalSuite(
            name='</title><script>alert(1)</script>__MODE____PAYLOAD_JSON__',
            cases=[
                EvalCase(
                    id="c1",
                    prompt="p",
                    assertions=[{"type": "contains", "value": "ok"}],
                    mock_response={"content": "<!-- ok </script> -->"},
                )
            ],
        )
        xss_res = run_suite(xss_suite, MockProvider())
        html_doc = render_run_html(xss_res)
        self.assertNotIn("</title><script>", html_doc)
        self.assertNotIn("<!-- ok", html_doc)
        self.assertIn("&lt;/title&gt;&lt;script&gt;", html_doc)
        self.assertIn('id="results-body"', html_doc)

        prose_resp = ProviderResponse(
            content='Here is my analysis:\n{"status": "ok", "items": [{"code": "A12"}], "extra": 1}\nDone.'
        )
        self.assertTrue(grade_assertion({"type": "json_valid"}, prose_resp).passed)
        self.assertFalse(
            grade_assertion(
                {
                    "type": "json_schema",
                    "required": ["status", "items"],
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string", "enum": ["ok"]},
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "required": ["code"],
                                "properties": {"code": {"type": "string", "pattern": "^[A-Z][0-9]+$"}},
                            },
                        },
                    },
                },
                prose_resp,
            ).passed
        )
        self.assertFalse(
            grade_assertion(
                {"type": "json_schema", "properties": {"extra": {"minLength": 2}}},
                prose_resp,
            ).passed
        )

        judge = MockProvider(
            model="gpt-4.1-mini",
            fixtures={"judge:j1": {"content": '{"pass": true, "score": 0.9, "reason": "good"}', "prompt_tokens": 100, "completion_tokens": 50}},
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_db = tmp_dir / "c.db"
            j_suite = EvalSuite(
                name="judge-spend",
                cases=[
                    EvalCase(
                        id="j1",
                        prompt="hi",
                        assertions=[{"type": "llm_judge", "rubric": "be nice", "min_score": 0.8}],
                        mock_response={"content": "hello", "prompt_tokens": 10, "completion_tokens": 10},
                    )
                ],
            )
            with ResponseCache(cache_db) as cache:
                jr = run_suite(j_suite, MockProvider(model="gpt-4.1-mini"), cache=cache, judge_provider=judge)
                self.assertEqual(jr.passed_cases, 1)
                self.assertGreater(jr.judge_cost_usd, 0.0)
                self.assertGreater(jr.total_cost_usd, jr.judge_cost_usd)

            toml_suite = tmp_dir / "suite.toml"
            toml_suite.write_text(
                'name = "toml-test"\n\n[[cases]]\nid = "t1"\nprompt = "say hi"\n\n[cases.mock_response]\ncontent = "hi"\n\n[[cases.assertions]]\ntype = "exact"\nvalue = "hi"\n',
                encoding="utf-8",
            )
            self.assertEqual(validate_suite(toml_suite), [])
            loaded_toml = load_suite(toml_suite)
            self.assertEqual(loaded_toml.name, "toml-test")

            null_tools_suite = tmp_dir / "null_tools.json"
            null_tools_suite.write_text(
                json.dumps({
                    "name": "nt",
                    "cases": [{
                        "id": "n1",
                        "prompt": "hi",
                        "mock_tools": None,
                        "mock_response": {"content": "hi"},
                        "assertions": [{"type": "exact", "value": "hi"}],
                    }],
                }),
                encoding="utf-8",
            )
            self.assertEqual(validate_suite(null_tools_suite), [])
            self.assertEqual(load_suite(null_tools_suite).cases[0].mock_tools, {})

            d_rep = diff_runs(
                {"suite": "s", "cases": [{"id": "f", "passed": False, "pass_rate": 0.75}]},
                {"suite": "s", "cases": [{"id": "f", "passed": False, "pass_rate": 0.25}]},
            )
            self.assertEqual(d_rep.partial_regressions, ["f"])
            self.assertEqual(d_rep.unchanged_fail, 0)

            mat = run_matrix(loaded_toml, [("mock:v1", MockProvider(model="gpt-4.1-mini"), None), ("mock:v2", MockProvider(model="gpt-4.1-nano"), None)])
            self.assertEqual(len(mat.entries), 2)
            self.assertIn("Pareto", render_matrix_html(mat))
            self.assertIn("<testsuite", format_junit_xml(jr))
            self.assertIn('"version": "2.1.0"', format_sarif(jr))

            rc_init = main(["init", "--out", str(tmp_dir / "nested" / "starter.json")])
            self.assertEqual(rc_init, 0)
            self.assertTrue((tmp_dir / "nested" / "starter.json").exists())

            rc_mat = main([
                "matrix",
                str(toml_suite),
                "--target", "mock:gpt-4.1-mini",
                "--target", "mock:gpt-4.1-nano",
                "--html", str(tmp_dir / "deep" / "matrix.html"),
            ])
            self.assertEqual(rc_mat, 0)
            self.assertTrue((tmp_dir / "deep" / "matrix.html").exists())

        seen_ollama_bodies: list[dict[str, Any]] = []
        seen_gemini_bodies: list[dict[str, Any]] = []
        anth_hits = {"n": 0}

        def ollama_mt(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen_ollama_bodies.append(body)
            if len(seen_ollama_bodies) == 1:
                return 200, {
                    "model": "qwen2.5",
                    "message": {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "abc"}}}]},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                }
            return 200, {"model": "qwen2.5", "message": {"content": "done"}, "prompt_eval_count": 15, "eval_count": 5}

        def gemini_mt(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen_gemini_bodies.append(body)
            if len(seen_gemini_bodies) == 1:
                return 200, {
                    "modelVersion": "gemini-2.5-flash",
                    "candidates": [{
                        "content": {
                            "parts": [
                                {"text": "secret reasoning", "thought": True},
                                {"functionCall": {"name": "t1", "args": {"x": 1}}, "thoughtSignature": "sigA"},
                                {"functionCall": {"name": "t2", "args": {"x": 2}}, "thoughtSignature": "sigB"},
                            ]
                        }
                    }],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 10, "thoughtsTokenCount": 25, "cachedContentTokenCount": 10},
                }
            return 200, {
                "modelVersion": "gemini-2.5-flash",
                "candidates": [{"content": {"parts": [{"text": "internal thought", "thought": True}, {"text": '{"ok": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 8, "thoughtsTokenCount": 12},
            }

        def anth_529(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            anth_hits["n"] += 1
            if anth_hits["n"] == 1:
                return 529, {"error": "overloaded"}
            return 200, {"model": "claude-sonnet-4-6", "content": [{"type": "text", "text": "recovered"}], "usage": {"input_tokens": 10, "output_tokens": 5}}

        def openai_resp_route(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "model": "gpt-5-mini",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "responses ok"}]}],
                "usage": {"input_tokens": 50, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 10}, "output_tokens_details": {"reasoning_tokens": 8}},
            }

        _StubHandler.calls = []
        _StubHandler.routes = {
            "/api/chat": ollama_mt,
            "/v1beta/models/gemini-2.5-flash:generateContent": gemini_mt,
            "/v1/messages": anth_529,
            "/v1/responses": openai_resp_route,
        }
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            mt_suite = EvalSuite(
                name="mt",
                cases=[
                    EvalCase(
                        id="ol1",
                        prompt="run",
                        max_turns=2,
                        mock_tools={"lookup": {"res": 1}, "t1": {"a": 1}, "t2": {"b": 2}},
                        assertions=[{"type": "contains", "value": "done"}],
                    )
                ],
            )
            ol_res = run_suite(mt_suite, OllamaProvider(model="qwen2.5", base_url=f"http://127.0.0.1:{port}"), workers=1)
            self.assertEqual(ol_res.passed_cases, 1)
            self.assertEqual(len(seen_ollama_bodies), 2)
            turn2_msgs = seen_ollama_bodies[1]["messages"]
            self.assertTrue(any(m.get("role") == "assistant" and m.get("tool_calls") for m in turn2_msgs))
            self.assertTrue(any(m.get("role") == "tool" and m.get("tool_name") == "lookup" for m in turn2_msgs))

            gm_suite = EvalSuite(
                name="gm",
                cases=[
                    EvalCase(
                        id="gm1",
                        prompt="run",
                        max_turns=2,
                        mock_tools={"t1": {"a": 1}, "t2": {"b": 2}},
                        assertions=[{"type": "json_valid"}],
                    )
                ],
            )
            gm_res = run_suite(gm_suite, GeminiProvider(model="gemini-2.5-flash", base_url=f"http://127.0.0.1:{port}", api_key_env=""), workers=1)
            self.assertEqual(gm_res.passed_cases, 1)
            self.assertEqual(gm_res.cases[0].trials[0].output, '{"ok": true}')
            self.assertEqual(gm_res.cases[0].trials[0].reasoning_tokens, 37)
            self.assertEqual(len(gm_res.cases[0].trials[0].trace), 2)
            gm_t2 = seen_gemini_bodies[1]["contents"]
            self.assertEqual(gm_t2[-1]["role"], "user")
            self.assertEqual(len(gm_t2[-1]["parts"]), 2)
            self.assertEqual(gm_t2[-2]["parts"][0].get("thoughtSignature"), "sigA")

            an_p = AnthropicProvider(model="claude-sonnet-4-6", base_url=f"http://127.0.0.1:{port}", api_key_env="", retry_base_s=0.01)
            self.assertEqual(an_p.complete(EvalCase(id="a", prompt="hi", assertions=[]), None).content, "recovered")
            self.assertEqual(anth_hits["n"], 2)

            oar = OpenAIResponsesProvider(model="gpt-5-mini", base_url=f"http://127.0.0.1:{port}/v1", api_key_env="")
            r_oar = oar.complete(EvalCase(id="r", prompt="hi", assertions=[]), None)
            self.assertEqual(r_oar.content, "responses ok")
            self.assertEqual(r_oar.reasoning_tokens, 8)
            self.assertGreater(r_oar.cost_usd, 0.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v22_anthropic_cache_billing_reasoning_tokens_bootstrap_cassette_and_graders(self) -> None:
        anth_cost = estimate_cost_usd(
            "claude-sonnet-4-6",
            1000,
            500,
            cached_tokens=100_000,
            cached_included_in_prompt=False,
            cache_read_multiplier=0.10,
            cache_creation_tokens=10_000,
            cache_write_multiplier=1.25,
        )
        expected_anth = (1000 * 3.0 + 100_000 * 0.3 + 10_000 * 3.75 + 500 * 15.0) / 1_000_000.0
        self.assertAlmostEqual(anth_cost, expected_anth, places=8)

        oa_cost = estimate_cost_usd(
            "gpt-4o",
            2000,
            100,
            cached_tokens=1000,
            cached_included_in_prompt=True,
            cache_read_multiplier=0.50,
        )
        expected_oa = (1000 * 2.5 + 1000 * 1.25 + 100 * 10.0) / 1_000_000.0
        self.assertAlmostEqual(oa_cost, expected_oa, places=8)

        r_reason = ProviderResponse(
            content="final",
            prompt_tokens=10,
            completion_tokens=10,
            reasoning_tokens=100,
            turns=2,
            tool_calls=[
                ToolCall("lookup", {"id": 42, "mode": "fast"}),
                ToolCall("summarize", {"style": "brief"}),
            ],
        )
        self.assertFalse(grade_assertion({"type": "max_tokens", "limit": 50}, r_reason).passed)
        self.assertTrue(grade_assertion({"type": "max_tokens", "limit": 120}, r_reason).passed)
        self.assertTrue(grade_assertion({"type": "max_turns", "limit": 2}, r_reason).passed)
        self.assertFalse(grade_assertion({"type": "max_turns", "limit": 1}, r_reason).passed)
        self.assertTrue(
            grade_assertion(
                {
                    "type": "tool_calls",
                    "required": ["lookup", "summarize"],
                    "strict_order": True,
                    "min_calls": 2,
                    "max_calls": 2,
                    "arg_schemas": {
                        "lookup": {
                            "required": ["id"],
                            "properties": {"id": {"type": "integer", "minimum": 1}},
                        }
                    },
                },
                r_reason,
            ).passed
        )
        self.assertFalse(
            grade_assertion(
                {
                    "type": "tool_calls",
                    "required": ["lookup"],
                    "strict_order": True,
                },
                r_reason,
            ).passed
        )
        self.assertTrue(
            grade_assertion(
                {
                    "type": "any_of",
                    "assertions": [
                        {"type": "exact", "value": "nope"},
                        {"type": "exact", "value": "final"},
                    ],
                },
                r_reason,
            ).passed
        )
        self.assertTrue(
            grade_assertion(
                {
                    "type": "all_of",
                    "assertions": [
                        {"type": "contains", "value": "fin"},
                        {"type": "max_turns", "limit": 3},
                    ],
                },
                r_reason,
            ).passed
        )
        import sys as _sys
        cmd_res = grade_assertion(
            {
                "type": "command",
                "cmd": [_sys.executable, "-c", "import sys; s=sys.stdin.read(); print(s.upper()); sys.exit(0 if s=='final' else 1)"],
                "stdout_contains": "FINAL",
                "timeout_s": 5.0,
            },
            r_reason,
        )
        self.assertTrue(cmd_res.passed, cmd_res.detail)

        stateful_suite = EvalSuite(
            name="stateful-tools",
            cases=[
                EvalCase(
                    id="st1",
                    prompt="run tools",
                    max_turns=3,
                    mock_response={
                        "turns": [
                            {"content": "", "tool_calls": [{"name": "kv", "arguments": {"key": "alpha"}}], "reasoning_tokens": 20},
                            {"content": "", "tool_calls": [{"name": "kv", "arguments": {"key": "beta"}}], "reasoning_tokens": 15},
                            {"content": "done", "prompt_tokens": 5, "completion_tokens": 5, "reasoning_tokens": 5},
                        ]
                    },
                    mock_tools={
                        "kv": [
                            {"when": {"key": "alpha"}, "response": {"val": 1}},
                            {"when": {"key": "beta"}, "response": {"val": 2}},
                            {"default": {"val": 0}},
                        ]
                    },
                    assertions=[{"type": "exact", "value": "done"}, {"type": "max_turns", "limit": 3}],
                )
            ],
        )
        st_res = run_suite(stateful_suite, MockProvider(), workers=1)
        self.assertEqual(st_res.passed_cases, 1)
        self.assertEqual(st_res.cases[0].trials[0].reasoning_tokens, 40)
        self.assertGreaterEqual(st_res.cases[0].trials[0].total_tokens, 40)
        self.assertIn('"val": 1', st_res.cases[0].trials[0].trace[0]["tool_results"][0]["output"])
        self.assertIn('"val": 2', st_res.cases[0].trials[0].trace[1]["tool_results"][0]["output"])

        b_small = {
            "suite": "small",
            "model": "v1",
            "pass_rate": 1.0,
            "mean_trial_pass_rate": 1.0,
            "p50_latency_ms": 10.0,
            "p95_latency_ms": 15.0,
            "cases": [
                {"id": f"c{i}", "passed": True, "pass_rate": 1.0, "trials": [{"passed": True, "assertions": [{"grader": "json_schema", "passed": True}]} for _ in range(4)]}
                for i in range(4)
            ],
        }
        c_small = {
            "suite": "small",
            "model": "v2",
            "pass_rate": 0.0,
            "mean_trial_pass_rate": 0.0,
            "p50_latency_ms": 20.0,
            "p95_latency_ms": 35.0,
            "cases": [
                {"id": f"c{i}", "passed": False, "pass_rate": 0.0, "trials": [{"passed": False, "assertions": [{"grader": "json_schema", "passed": False}]} for _ in range(4)]}
                for i in range(4)
            ],
        }
        d_small = diff_runs(b_small, c_small)
        self.assertEqual(d_small.p95_latency_delta_ms, 20.0)
        self.assertLess(d_small.bootstrap_p_value, 0.05)
        self.assertLess(d_small.bootstrap_ci_high, 0.0)
        self.assertEqual(d_small.grader_regressions.get("json_schema"), 4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            suite_p = Path(__file__).resolve().parent.parent / "examples" / "re_triage_suite.json"
            cassette_p = tmp_dir / "rec.cassette.json"
            ckpt_p = tmp_dir / "run.ckpt.jsonl"
            diff_json_p = tmp_dir / "diff.json"
            b_p = tmp_dir / "b.json"
            c_p = tmp_dir / "c.json"
            sys_a = tmp_dir / "concise.txt"
            sys_b = tmp_dir / "strict.txt"
            sys_a.write_text("Be concise.", encoding="utf-8")
            sys_b.write_text("Be strict.", encoding="utf-8")
            b_p.write_text(json.dumps(b_small), encoding="utf-8")
            c_p.write_text(json.dumps(c_small), encoding="utf-8")

            self.assertEqual(main(["run", str(suite_p), "--provider", "mock", "--record", str(cassette_p), "--checkpoint", str(ckpt_p), "--no-progress"]), 0)
            self.assertTrue(cassette_p.exists())
            self.assertTrue(ckpt_p.exists())
            self.assertEqual(main(["run", str(suite_p), "--provider", "replay", "--cassette", str(cassette_p), "--no-progress"]), 0)
            self.assertEqual(main(["run", str(suite_p), "--provider", "mock", "--checkpoint", str(ckpt_p), "--no-progress"]), 0)
            self.assertEqual(main(["diff", str(b_p), str(c_p), "--out", str(diff_json_p), "--fail-on-regression", "--min-confidence", "0.95"]), 1)
            self.assertTrue(diff_json_p.exists())
            diff_obj = json.loads(diff_json_p.read_text(encoding="utf-8"))
            self.assertEqual(diff_obj["p95_latency_delta_ms"], 20.0)
            self.assertEqual(
                main([
                    "matrix",
                    str(suite_p),
                    "--target", "mock:gpt-4.1-mini",
                    "--system-file", f"concise={sys_a}",
                    "--system-file", f"strict={sys_b}",
                    "--out", str(tmp_dir / "mat.json"),
                ]),
                0,
            )
            mat_obj = json.loads((tmp_dir / "mat.json").read_text(encoding="utf-8"))
            self.assertEqual(len(mat_obj["entries"]), 2)
            self.assertIn("[concise]", mat_obj["entries"][0]["label"])

    def test_v23_sse_streaming_mcp_command_tools_and_pairwise_judge(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import sys
        import threading
        from evalspec.graders import grade_assertion
        from evalspec.models import EvalCase, EvalSuite, ProviderResponse
        from evalspec.providers import (
            AnthropicProvider,
            GeminiProvider,
            MockProvider,
            OllamaProvider,
            OpenAICompatProvider,
        )
        from evalspec.runner import run_suite

        class _SseHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path.endswith("/chat/completions"):
                    chunks = [
                        b'data: {"model":"gpt-4o-mini","choices":[{"delta":{"content":"Hel"}}]}\n\n',
                        b'data: {"model":"gpt-4o-mini","choices":[{"delta":{"content":"lo!"}}],"usage":{"prompt_tokens":10,"completion_tokens":6}}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(c)
                        self.wfile.flush()
                elif self.path.endswith("/v1/messages"):
                    chunks = [
                        b'data: {"type":"message_start","message":{"model":"claude-3-5-haiku","usage":{"input_tokens":12}}}\n\n',
                        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi "}}\n\n',
                        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Claude"}}\n\n',
                        b'data: {"type":"message_delta","usage":{"output_tokens":5}}\n\n',
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(c)
                        self.wfile.flush()
                elif "streamGenerateContent" in self.path:
                    chunks = [
                        b'data: {"modelVersion":"gemini-2.5-flash","candidates":[{"content":{"parts":[{"text":"Gem"}]}}]}\n\n',
                        b'data: {"candidates":[{"content":{"parts":[{"text":"ini"}]}}],"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4}}\n\n',
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(c)
                        self.wfile.flush()
                elif self.path.endswith("/api/chat"):
                    chunks = [
                        b'{"model":"llama3","message":{"content":"Oll"}}\n',
                        b'{"model":"llama3","message":{"content":"ama"},"prompt_eval_count":9,"eval_count":3,"done":true}\n',
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(c)
                        self.wfile.flush()
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = HTTPServer(("127.0.0.1", 0), _SseHandler)
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            c = EvalCase(id="s1", prompt="hi", assertions=[{"type": "max_ttft_ms", "limit": 5000}])
            oa = OpenAICompatProvider("gpt-4o-mini", base_url=base, api_key_env="", stream=True)
            r_oa = oa.complete(c, None)
            self.assertEqual(r_oa.content, "Hello!")
            self.assertIsNotNone(r_oa.ttft_ms)
            self.assertIsNotNone(r_oa.tokens_per_sec)
            self.assertTrue(grade_assertion({"type": "max_ttft_ms", "limit": 5000}, r_oa).passed)

            an = AnthropicProvider("claude-3-5-haiku", base_url=base, api_key_env="", stream=True)
            r_an = an.complete(c, None)
            self.assertEqual(r_an.content, "Hi Claude")
            self.assertIsNotNone(r_an.ttft_ms)

            gm = GeminiProvider("gemini-2.5-flash", base_url=base, api_key_env="", stream=True)
            r_gm = gm.complete(c, None)
            self.assertEqual(r_gm.content, "Gemini")
            self.assertIsNotNone(r_gm.ttft_ms)

            ol = OllamaProvider("llama3", base_url=base, stream=True)
            r_ol = ol.complete(c, None)
            self.assertEqual(r_ol.content, "Ollama")
            self.assertIsNotNone(r_ol.ttft_ms)
        finally:
            srv.shutdown()
            srv.server_close()

        mcp_script = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line: continue\n"
            "    req = json.loads(line)\n"
            "    m = req.get('method')\n"
            "    rid = req.get('id')\n"
            "    if rid is None: continue\n"
            "    if m == 'initialize':\n"
            "        res = {'protocolVersion':'2024-11-05','capabilities':{'tools':{}},'serverInfo':{'name':'mini','version':'1'}}\n"
            "    elif m == 'tools/list':\n"
            "        res = {'tools':[{'name':'mcp_add','description':'add','inputSchema':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}}}}]}\n"
            "    elif m == 'tools/call':\n"
            "        args = req['params']['arguments']\n"
            "        res = {'content':[{'type':'text','text':str(int(args['a'])+int(args['b']))}]}\n"
            "    else:\n"
            "        res = {}\n"
            "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':rid,'result':res})+'\\n')\n"
            "    sys.stdout.flush()\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cassette_p = tmp_dir / "tools.cassette.json"
            suite_p = tmp_dir / "tools_suite.json"
            suite_doc = {
                "name": "v23-tools",
                "mcp_servers": [{"name": "mini", "cmd": [sys.executable, "-c", mcp_script]}],
                "command_tools": {
                    "cli_echo": {
                        "cmd": [sys.executable, "-c", "import sys; print('ECHO:' + sys.argv[1])", "{{msg}}"],
                        "stdin_json": False,
                    }
                },
                "cases": [
                    {
                        "id": "mcp-and-cmd",
                        "prompt": "Use mcp_add and cli_echo",
                        "max_turns": 3,
                        "mock_response": {
                            "turns": [
                                {"content": "", "tool_calls": [{"id": "c1", "name": "mcp_add", "arguments": {"a": 17, "b": 25}}]},
                                {"content": "", "tool_calls": [{"id": "c2", "name": "cli_echo", "arguments": {"msg": "ok42"}}]},
                                {"content": "sum=42 echo=ok42"},
                            ]
                        },
                        "assertions": [
                            {"type": "contains", "value": "42"},
                            {"type": "tool_calls", "required": ["mcp_add", "cli_echo"], "strict_order": True},
                        ],
                    }
                ],
            }
            suite_p.write_text(json.dumps(suite_doc), encoding="utf-8")
            self.assertEqual(
                main(["run", str(suite_p), "--provider", "mock", "--record", str(cassette_p), "--out", str(tmp_dir / "out1.json"), "--no-progress"]),
                0,
            )
            out1 = json.loads((tmp_dir / "out1.json").read_text(encoding="utf-8"))
            trace = out1["cases"][0]["trials"][0]["trace"]
            self.assertEqual(trace[0]["tool_results"][0]["output"], "42")
            self.assertEqual(trace[1]["tool_results"][0]["output"], "ECHO:ok42")

            cass_doc = json.loads(cassette_p.read_text(encoding="utf-8"))
            self.assertIn("tool_interactions", cass_doc)
            self.assertEqual(len(cass_doc["tool_interactions"]), 2)

            self.assertEqual(
                main(["run", str(suite_p), "--provider", "replay", "--cassette", str(cassette_p), "--out", str(tmp_dir / "out2.json"), "--no-progress"]),
                0,
            )
            out2 = json.loads((tmp_dir / "out2.json").read_text(encoding="utf-8"))
            self.assertEqual(out2["cases"][0]["trials"][0]["trace"][0]["tool_results"][0]["output"], "42")

        judge = MockProvider(model="mock-judge")
        cand = ProviderResponse(content="Detailed verified answer")
        pair_pass = grade_assertion(
            {
                "type": "llm_judge",
                "rubric": "Pick the clearer technical answer",
                "reference": "Short vague answer",
                "swap_order": True,
                "min_score": 0.75,
                "mock_judge_response": [
                    {"content": '{"winner":"A","reason":"candidate wins first"}'},
                    {"content": '{"winner":"B","reason":"candidate wins swapped"}'},
                ],
            },
            cand,
            judge_provider=judge,
        )
        self.assertTrue(pair_pass.passed)
        self.assertEqual(pair_pass.score, 1.0)

        pair_bias = grade_assertion(
            {
                "type": "llm_judge",
                "rubric": "Pick the clearer technical answer",
                "reference": "Short vague answer",
                "swap_order": True,
                "min_score": 0.75,
                "mock_judge_response": [
                    {"content": '{"winner":"A","reason":"pos bias"}'},
                    {"content": '{"winner":"A","reason":"pos bias"}'},
                ],
            },
            cand,
            judge_provider=judge,
        )
        self.assertFalse(pair_bias.passed)
        self.assertEqual(pair_bias.score, 0.5)

        vote_pass = grade_assertion(
            {
                "type": "llm_judge",
                "rubric": "Must be concise and accurate",
                "samples": 3,
                "min_score": 0.7,
                "mock_judge_response": [
                    {"content": '{"pass":true,"score":0.9,"reason":"good"}'},
                    {"content": '{"pass":false,"score":0.5,"reason":"strict"}'},
                    {"content": '{"pass":true,"score":0.85,"reason":"accurate"}'},
                ],
            },
            cand,
            judge_provider=judge,
        )
        self.assertTrue(vote_pass.passed)
        self.assertIn("votes=2/3", vote_pass.detail)


if __name__ == "__main__":
    unittest.main()
