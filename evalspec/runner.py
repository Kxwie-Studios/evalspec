import json
import math
import re
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .cache import ResponseCache, make_cache_key
from .datasets import expand_dataset_cases
from .graders import KNOWN_GRADERS, grade_assertion
from .models import (
    AssertionResult,
    CaseResult,
    EvalCase,
    EvalSuite,
    MatrixEntry,
    MatrixResult,
    ProviderResponse,
    SuiteResult,
    ToolCall,
    TrialResult,
)
from .providers import Provider


def _load_structured_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        return tomllib.loads(text)
    return json.loads(text)


def _resolve_raw_suite(path: str | Path) -> tuple[dict[str, Any], str | None]:
    suite_path = Path(path)
    raw = _load_structured_file(suite_path)
    if not isinstance(raw, dict):
        return raw, None
    dataset_ref = raw.get("dataset")
    if isinstance(dataset_ref, str) and dataset_ref.strip():
        ds_path = Path(dataset_ref)
        if not ds_path.is_absolute():
            ds_path = suite_path.parent / ds_path
        expanded = expand_dataset_cases(ds_path, raw.get("case_template"))
        merged = dict(raw)
        existing = raw.get("cases") if isinstance(raw.get("cases"), list) else []
        merged["cases"] = [*existing, *expanded]
        return merged, str(dataset_ref)
    return raw, None


def load_suite(path: str | Path) -> EvalSuite:
    raw, dataset_source = _resolve_raw_suite(path)
    errors = validate_suite_data(raw)
    if errors:
        raise ValueError("; ".join(errors))

    cases = [
        EvalCase(
            id=str(item["id"]),
            prompt=str(item["prompt"]),
            assertions=list(item["assertions"]),
            system=item.get("system"),
            tools=list(item.get("tools") or []),
            tags=[str(t) for t in (item.get("tags") or [])],
            mock_response=item.get("mock_response"),
            mock_tools=dict(item.get("mock_tools") or {}),
            max_turns=max(1, int(item.get("max_turns", 1))),
            response_format=item.get("response_format") if isinstance(item.get("response_format"), dict) else None,
        )
        for item in raw["cases"]
    ]
    return EvalSuite(
        name=str(raw["name"]),
        cases=cases,
        system=raw.get("system"),
        description=str(raw.get("description", "")),
        dataset_source=dataset_source,
    )


def validate_suite(path: str | Path) -> list[str]:
    try:
        raw, _ = _resolve_raw_suite(path)
    except (OSError, ValueError, json.JSONDecodeError, tomllib.TOMLDecodeError) as err:
        return [str(err)]
    return validate_suite_data(raw)


def _validate_schema_spec(schema: Any, ctx: str, errors: list[str]) -> None:
    if not isinstance(schema, dict):
        errors.append(f"{ctx} schema must be an object")
        return
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            errors.append(f"{ctx} 'required' must be a list of strings")
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            errors.append(f"{ctx} 'properties' must be an object")
        else:
            for k, sub in props.items():
                _validate_schema_spec(sub, f"{ctx}.properties.{k}", errors)
    if "items" in schema:
        _validate_schema_spec(schema["items"], f"{ctx}.items", errors)
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], (bool, dict)):
        errors.append(f"{ctx} 'additionalProperties' must be a bool or schema object")
    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            errors.append(f"{ctx} 'pattern' must be a string")
        else:
            try:
                re.compile(schema["pattern"])
            except re.error as err:
                errors.append(f"{ctx} invalid schema pattern: {err}")


def validate_suite_data(raw: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["suite root must be a JSON/TOML object"]
    if not isinstance(raw.get("name"), str) or not raw["name"].strip():
        errors.append("missing non-empty 'name'")
    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("missing non-empty 'cases' array")
        return errors

    seen_ids: set[str] = set()
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"case[{idx}] must be an object")
            continue
        cid = case.get("id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"case[{idx}] missing valid 'id'")
        elif cid in seen_ids:
            errors.append(f"duplicate case id '{cid}'")
        else:
            seen_ids.add(cid)
        label = cid or str(idx)
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            errors.append(f"case '{label}' missing non-empty 'prompt'")
        if "tags" in case and case["tags"] is not None:
            tags = case["tags"]
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                errors.append(f"case '{label}' 'tags' must be a list of strings")
        if "tools" in case and case["tools"] is not None:
            tools = case["tools"]
            if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
                errors.append(f"case '{label}' 'tools' must be a list of objects")
        if "mock_response" in case and case["mock_response"] is not None and not isinstance(case["mock_response"], dict):
            errors.append(f"case '{label}' 'mock_response' must be an object or null")
        if "mock_tools" in case and case["mock_tools"] is not None and not isinstance(case["mock_tools"], dict):
            errors.append(f"case '{label}' 'mock_tools' must be an object or null")
        if "response_format" in case and case["response_format"] is not None and not isinstance(case["response_format"], dict):
            errors.append(f"case '{label}' 'response_format' must be an object or null")
        if "max_turns" in case:
            mt = case["max_turns"]
            if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
                errors.append(f"case '{label}' 'max_turns' must be a positive integer")

        assertions = case.get("assertions")
        if not isinstance(assertions, list) or not assertions:
            errors.append(f"case '{label}' missing non-empty 'assertions'")
            continue
        for a_idx, assertion in enumerate(assertions):
            if not isinstance(assertion, dict):
                errors.append(f"case '{label}' assertion[{a_idx}] must be an object")
                continue
            gtype = assertion.get("type")
            if gtype not in KNOWN_GRADERS:
                errors.append(f"case '{label}' assertion[{a_idx}] unknown grader '{gtype}'")
                continue
            if gtype == "regex":
                pat = assertion.get("pattern")
                if not isinstance(pat, str) or not pat:
                    errors.append(f"case '{label}' assertion[{a_idx}] regex requires non-empty 'pattern'")
                else:
                    try:
                        re.compile(pat)
                    except re.error as err:
                        errors.append(f"case '{label}' assertion[{a_idx}] invalid regex: {err}")
            elif gtype == "json_schema":
                schema_obj = assertion.get("schema") if "schema" in assertion else {
                    k: v for k, v in assertion.items() if k != "type"
                }
                _validate_schema_spec(schema_obj, f"case '{label}' assertion[{a_idx}]", errors)
            elif gtype == "json_path":
                jp = assertion.get("path")
                if not isinstance(jp, str) or not jp.strip():
                    errors.append(f"case '{label}' assertion[{a_idx}] json_path requires non-empty 'path'")
            elif gtype == "tool_calls":
                for field_name in ("required", "forbidden"):
                    if field_name in assertion:
                        val = assertion[field_name]
                        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                            errors.append(f"case '{label}' assertion[{a_idx}] '{field_name}' must be a list of strings")
                if "args" in assertion:
                    ac = assertion["args"]
                    if not isinstance(ac, dict) or not all(isinstance(v, dict) for v in ac.values()):
                        errors.append(f"case '{label}' assertion[{a_idx}] 'args' must map tool name to argument object")
            elif gtype in ("max_latency_ms", "max_tokens", "max_cost_usd"):
                lim = assertion.get("limit")
                if isinstance(lim, bool) or not isinstance(lim, (int, float)) or lim < 0:
                    errors.append(f"case '{label}' assertion[{a_idx}] {gtype} requires non-negative numeric 'limit'")
            elif gtype == "llm_judge":
                rubric = assertion.get("rubric")
                if not isinstance(rubric, str) or not rubric.strip():
                    errors.append(f"case '{label}' assertion[{a_idx}] llm_judge requires non-empty 'rubric'")
    return errors


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _resolve_mock_tool(tool_name: str, arguments: dict[str, Any], mock_tools: dict[str, Any]) -> str:
    if tool_name not in mock_tools:
        return json.dumps({"error": f"mock tool '{tool_name}' is not configured"})
    handler = mock_tools[tool_name]
    result = handler(arguments) if callable(handler) else handler
    return result if isinstance(result, str) else json.dumps(result)


def _invoke_provider(
    case: EvalCase,
    suite: EvalSuite,
    provider: Provider,
    trial: int,
    cache: ResponseCache | None,
) -> ProviderResponse:
    sys_msg = case.system or suite.system
    initial_messages: list[dict[str, Any]] = [{"role": "user", "content": case.prompt}]
    cache_key: str | None = None
    if cache is not None:
        mock_sig = None
        if provider.name == "mock":
            fixtures = getattr(provider, "_fixtures", None)
            mock_sig = fixtures.get(case.id) if isinstance(fixtures, dict) and case.id in fixtures else case.mock_response
        cache_key = make_cache_key(
            provider=provider.name,
            model=provider.model,
            temperature=getattr(provider, "temperature", None),
            system_prompt=sys_msg,
            messages=initial_messages,
            tools=case.tools,
            trial=trial,
            max_turns=case.max_turns,
            mock_tools=case.mock_tools,
            max_tokens=getattr(provider, "max_tokens", None),
            base_url=getattr(provider, "base_url", ""),
            response_format=case.response_format,
            mock_signature=mock_sig,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    if case.max_turns > 1 and provider.supports_multi_turn():
        messages = list(initial_messages)
        all_calls: list[ToolCall] = []
        trace: list[dict[str, Any]] = []
        total_latency = 0.0
        total_pt = 0
        total_ct = 0
        total_cached = 0
        total_reasoning = 0
        total_cost = 0.0
        turns = 0
        last_content = ""
        last_model = provider.model

        for turn_idx in range(case.max_turns):
            resp = provider.complete_messages(messages, case.tools, sys_msg, case=case)
            turns += 1
            total_latency += resp.latency_ms
            total_pt += resp.prompt_tokens
            total_ct += resp.completion_tokens
            total_cached += resp.cached_tokens
            total_reasoning += resp.reasoning_tokens
            total_cost += resp.cost_usd
            last_content = resp.content
            last_model = resp.model or last_model
            all_calls.extend(resp.tool_calls)

            turn_entry: dict[str, Any] = {
                "turn": turns,
                "latency_ms": round(resp.latency_ms, 2),
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "content": resp.content,
                "tool_calls": [
                    {"id": tc.id or f"call_{turn_idx}_{idx}", "name": tc.name, "arguments": tc.arguments}
                    for idx, tc in enumerate(resp.tool_calls)
                ],
                "tool_results": [],
            }

            if not resp.tool_calls or turn_idx == case.max_turns - 1:
                trace.append(turn_entry)
                break

            wire_calls = []
            tool_msgs = []
            for call_idx, tc in enumerate(resp.tool_calls):
                cid = tc.id or f"call_{turn_idx}_{call_idx}"
                call_dict: dict[str, Any] = {"id": cid, "name": tc.name, "arguments": tc.arguments}
                if tc.thought_signature:
                    call_dict["thought_signature"] = tc.thought_signature
                wire_calls.append(call_dict)
                tool_out = _resolve_mock_tool(tc.name, tc.arguments, case.mock_tools)
                turn_entry["tool_results"].append({"tool_call_id": cid, "name": tc.name, "output": tool_out})
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": tc.name,
                        "content": tool_out,
                    }
                )
            trace.append(turn_entry)
            messages.append({"role": "assistant", "content": resp.content, "tool_calls": wire_calls})
            messages.extend(tool_msgs)

        combined = ProviderResponse(
            content=last_content,
            tool_calls=all_calls,
            latency_ms=total_latency,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            model=last_model,
            cost_usd=total_cost,
            turns=turns,
            cached=False,
            cached_tokens=total_cached,
            reasoning_tokens=total_reasoning,
            trace=trace,
        )
    else:
        single = provider.complete(case, suite.system)
        trace = single.trace or [
            {
                "turn": 1,
                "latency_ms": round(single.latency_ms, 2),
                "prompt_tokens": single.prompt_tokens,
                "completion_tokens": single.completion_tokens,
                "content": single.content,
                "tool_calls": [
                    {"id": tc.id or f"call_0_{idx}", "name": tc.name, "arguments": tc.arguments}
                    for idx, tc in enumerate(single.tool_calls)
                ],
                "tool_results": [],
            }
        ]
        combined = ProviderResponse(
            content=single.content,
            tool_calls=single.tool_calls,
            latency_ms=single.latency_ms,
            prompt_tokens=single.prompt_tokens,
            completion_tokens=single.completion_tokens,
            model=single.model,
            cost_usd=single.cost_usd,
            turns=single.turns,
            cached=single.cached,
            cached_tokens=single.cached_tokens,
            reasoning_tokens=single.reasoning_tokens,
            trace=trace,
        )

    if cache is not None and cache_key is not None:
        cache.put(cache_key, provider.name, combined)
    return combined


def _run_trial(
    case: EvalCase,
    suite: EvalSuite,
    provider: Provider,
    trial: int,
    cache: ResponseCache | None,
    judge_provider: Provider | None,
) -> TrialResult:
    try:
        resp = _invoke_provider(case, suite, provider, trial, cache)
    except Exception as err:
        err_msg = str(err)
        return TrialResult(
            trial=trial,
            passed=False,
            latency_ms=0.0,
            total_tokens=0,
            assertions=[AssertionResult("provider", False, err_msg)],
            output_preview=f"ERROR: {err_msg}"[:120],
            output="",
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            tool_calls=[],
            turns=0,
            cached=False,
            error=err_msg,
        )

    assertions = [
        grade_assertion(spec, resp, judge_provider=judge_provider, case=case, cache=cache)
        for spec in case.assertions
    ]
    passed = all(a.passed for a in assertions)
    preview = resp.content.replace("\n", " ").strip()[:120]
    judge_toks = sum(a.judge_tokens for a in assertions)
    judge_cost = sum(a.judge_cost_usd for a in assertions)
    total_toks = resp.prompt_tokens + resp.completion_tokens + judge_toks
    return TrialResult(
        trial=trial,
        passed=passed,
        latency_ms=resp.latency_ms,
        total_tokens=total_toks,
        assertions=assertions,
        output_preview=preview,
        output=resp.content,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        cost_usd=resp.cost_usd + judge_cost,
        tool_calls=list(resp.tool_calls),
        turns=resp.turns,
        cached=resp.cached,
        error=None,
        cached_tokens=resp.cached_tokens,
        reasoning_tokens=resp.reasoning_tokens,
        judge_tokens=judge_toks,
        judge_cost_usd=judge_cost,
        trace=list(resp.trace),
    )


def run_suite(
    suite: EvalSuite,
    provider: Provider,
    trials: int = 1,
    workers: int = 4,
    tag_filter: str | None = None,
    cache: ResponseCache | None = None,
    judge_provider: Provider | None = None,
) -> SuiteResult:
    trials = max(1, trials)
    selected = [
        c for c in suite.cases if not tag_filter or tag_filter in c.tags
    ]
    if not selected:
        raise ValueError(f"no cases matched tag '{tag_filter}'")

    tasks = [(c_idx, t_num) for c_idx in range(len(selected)) for t_num in range(1, trials + 1)]
    buckets: list[list[TrialResult | None]] = [[None] * trials for _ in selected]

    max_workers = max(1, min(workers, len(tasks)))
    if max_workers == 1:
        for c_idx, t_num in tasks:
            buckets[c_idx][t_num - 1] = _run_trial(
                selected[c_idx], suite, provider, t_num, cache, judge_provider
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                (
                    c_idx,
                    t_num,
                    pool.submit(
                        _run_trial,
                        selected[c_idx],
                        suite,
                        provider,
                        t_num,
                        cache,
                        judge_provider,
                    ),
                )
                for c_idx, t_num in tasks
            ]
            for c_idx, t_num, fut in futs:
                buckets[c_idx][t_num - 1] = fut.result()

    results: list[CaseResult] = []
    for case, raw_trials in zip(selected, buckets):
        trial_results = [tr for tr in raw_trials if tr is not None]
        passed_trials = sum(1 for tr in trial_results if tr.passed)
        pass_rate = passed_trials / len(trial_results)
        avg_latency = sum(tr.latency_ms for tr in trial_results) / len(trial_results)
        pt = sum(tr.prompt_tokens for tr in trial_results)
        ct = sum(tr.completion_tokens for tr in trial_results)
        jt = sum(tr.judge_tokens for tr in trial_results)
        jc = sum(tr.judge_cost_usd for tr in trial_results)
        total_toks = sum(tr.total_tokens for tr in trial_results)
        total_cost = sum(tr.cost_usd for tr in trial_results)
        results.append(
            CaseResult(
                id=case.id,
                passed=passed_trials == len(trial_results),
                pass_rate=pass_rate,
                pass_at_k=passed_trials > 0,
                avg_latency_ms=avg_latency,
                total_tokens=total_toks,
                trials=trial_results,
                tags=case.tags,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_cost_usd=total_cost,
                judge_tokens=jt,
                judge_cost_usd=jc,
            )
        )

    all_trials = [tr for c in results for tr in c.trials]
    all_latencies = [tr.latency_ms for tr in all_trials if tr.error is None]
    passed_cases = sum(1 for c in results if c.passed)
    pass_at_k_cases = sum(1 for c in results if c.pass_at_k)
    mean_trial_rate = sum(c.pass_rate for c in results) / len(results)
    prompt_tokens = sum(c.prompt_tokens for c in results)
    completion_tokens = sum(c.completion_tokens for c in results)
    judge_tokens = sum(c.judge_tokens for c in results)
    judge_cost = sum(c.judge_cost_usd for c in results)
    total_tokens = sum(c.total_tokens for c in results)
    total_cost = sum(c.total_cost_usd for c in results)
    cached_trials = sum(1 for tr in all_trials if tr.cached)
    error_trials = sum(1 for tr in all_trials if tr.error is not None)

    return SuiteResult(
        suite=suite.name,
        provider=provider.name,
        model=provider.model,
        trials_per_case=trials,
        total_cases=len(results),
        passed_cases=passed_cases,
        pass_rate=passed_cases / len(results),
        pass_at_k_rate=pass_at_k_cases / len(results),
        p50_latency_ms=_percentile(all_latencies, 50.0),
        p95_latency_ms=_percentile(all_latencies, 95.0),
        total_tokens=total_tokens,
        cases=results,
        mean_trial_pass_rate=mean_trial_rate,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_cost_usd=total_cost,
        cached_trials=cached_trials,
        error_trials=error_trials,
        judge_tokens=judge_tokens,
        judge_cost_usd=judge_cost,
    )


def run_matrix(
    suite: EvalSuite,
    targets: list[tuple[str, Provider, str | None]],
    trials: int = 1,
    workers: int = 4,
    tag_filter: str | None = None,
    cache: ResponseCache | None = None,
    judge_provider: Provider | None = None,
) -> MatrixResult:
    entries: list[MatrixEntry] = []
    for label, provider, system_override in targets:
        active_suite = (
            EvalSuite(
                name=suite.name,
                cases=suite.cases,
                system=system_override,
                description=suite.description,
                dataset_source=suite.dataset_source,
            )
            if system_override is not None
            else suite
        )
        res = run_suite(
            active_suite,
            provider,
            trials=trials,
            workers=workers,
            tag_filter=tag_filter,
            cache=cache,
            judge_provider=judge_provider,
        )
        entries.append(MatrixEntry(label=label, result=res))
    return MatrixResult(suite=suite.name, trials_per_case=max(1, trials), entries=entries)
