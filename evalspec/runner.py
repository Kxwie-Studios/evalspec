import json
import math
import re
import threading
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .cache import ResponseCache, make_cache_key
from .cassette import RateLimiter
from .datasets import expand_dataset_cases
from .graders import KNOWN_GRADERS, _strict_equals, grade_assertion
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
from .tools import LiveToolRuntime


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
            command_tools=dict(item.get("command_tools") or {}),
            mcp_servers=list(item.get("mcp_servers") or []),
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
        mcp_servers=list(raw.get("mcp_servers") or []),
        command_tools=dict(raw.get("command_tools") or {}),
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


def _validate_assertion_spec(assertion: Any, ctx: str, errors: list[str]) -> None:
    if not isinstance(assertion, dict):
        errors.append(f"{ctx} must be an object")
        return
    gtype = assertion.get("type")
    if gtype not in KNOWN_GRADERS:
        errors.append(f"{ctx} unknown grader '{gtype}'")
        return
    if gtype == "regex":
        pat = assertion.get("pattern")
        if not isinstance(pat, str) or not pat:
            errors.append(f"{ctx} regex requires non-empty 'pattern'")
        else:
            try:
                re.compile(pat)
            except re.error as err:
                errors.append(f"{ctx} invalid regex: {err}")
    elif gtype == "json_schema":
        schema_obj = assertion.get("schema") if "schema" in assertion else {
            k: v for k, v in assertion.items() if k != "type"
        }
        _validate_schema_spec(schema_obj, ctx, errors)
    elif gtype == "json_path":
        jp = assertion.get("path")
        if not isinstance(jp, str) or not jp.strip():
            errors.append(f"{ctx} json_path requires non-empty 'path'")
    elif gtype == "tool_calls":
        for field_name in ("required", "forbidden"):
            if field_name in assertion:
                val = assertion[field_name]
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    errors.append(f"{ctx} '{field_name}' must be a list of strings")
        if "args" in assertion:
            ac = assertion["args"]
            if not isinstance(ac, dict) or not all(isinstance(v, dict) for v in ac.values()):
                errors.append(f"{ctx} 'args' must map tool name to argument object")
        if "arg_schemas" in assertion:
            asc = assertion["arg_schemas"]
            if not isinstance(asc, dict):
                errors.append(f"{ctx} 'arg_schemas' must map tool name to schema object")
            else:
                for tname, sub_schema in asc.items():
                    _validate_schema_spec(sub_schema, f"{ctx}.arg_schemas.{tname}", errors)
        for bound_field in ("min_calls", "max_calls"):
            if bound_field in assertion:
                bv = assertion[bound_field]
                if isinstance(bv, bool) or not isinstance(bv, int) or bv < 0:
                    errors.append(f"{ctx} '{bound_field}' must be a non-negative integer")
    elif gtype in ("max_latency_ms", "max_ttft_ms", "max_tokens", "max_cost_usd"):
        lim = assertion.get("limit")
        if isinstance(lim, bool) or not isinstance(lim, (int, float)) or lim < 0:
            errors.append(f"{ctx} {gtype} requires non-negative numeric 'limit'")
    elif gtype == "max_turns":
        lim = assertion.get("limit")
        if isinstance(lim, bool) or not isinstance(lim, int) or lim < 1:
            errors.append(f"{ctx} max_turns requires positive integer 'limit'")
    elif gtype in ("any_of", "all_of"):
        subs = assertion.get("assertions")
        if not isinstance(subs, list) or not subs:
            errors.append(f"{ctx} {gtype} requires non-empty 'assertions'")
        else:
            for s_idx, sub in enumerate(subs):
                _validate_assertion_spec(sub, f"{ctx}.{gtype}[{s_idx}]", errors)
    elif gtype == "command":
        cmd = assertion.get("cmd")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            errors.append(f"{ctx} command requires non-empty string list 'cmd'")
    elif gtype == "llm_judge":
        rubric = assertion.get("rubric")
        if not isinstance(rubric, str) or not rubric.strip():
            errors.append(f"{ctx} llm_judge requires non-empty 'rubric'")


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
            _validate_assertion_spec(assertion, f"case '{label}' assertion[{a_idx}]", errors)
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


def _match_mock_rules(rules: list[Any], arguments: dict[str, Any], default_val: Any = None) -> Any:
    fallback = default_val
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if "default" in rule and "when" not in rule:
            fallback = rule["default"]
            continue
        when = rule.get("when")
        if isinstance(when, dict) and all(
            k in arguments and _strict_equals(arguments[k], v) for k, v in when.items()
        ):
            return rule.get("response")
    if fallback is not None:
        return fallback
    return {"error": "no mock_tools rule matched arguments"}


def _resolve_mock_tool(
    tool_name: str,
    arguments: dict[str, Any],
    mock_tools: dict[str, Any],
    call_counts: dict[str, int] | None = None,
) -> str:
    if tool_name not in mock_tools:
        return json.dumps({"error": f"mock tool '{tool_name}' is not configured"})
    idx = 0
    if call_counts is not None:
        idx = call_counts.get(tool_name, 0)
        call_counts[tool_name] = idx + 1
    handler = mock_tools[tool_name]
    if callable(handler):
        result = handler(arguments)
    elif isinstance(handler, list):
        result = _match_mock_rules(handler, arguments)
    elif isinstance(handler, dict) and isinstance(handler.get("sequence"), list) and handler["sequence"]:
        seq = handler["sequence"]
        result = seq[min(idx, len(seq) - 1)]
    elif isinstance(handler, dict) and isinstance(handler.get("cases"), list):
        result = _match_mock_rules(handler["cases"], arguments, handler.get("default"))
    else:
        result = handler
    return result if isinstance(result, str) else json.dumps(result)


def _invoke_provider(
    case: EvalCase,
    suite: EvalSuite,
    provider: Provider,
    trial: int,
    cache: ResponseCache | None,
    rate_limiter: RateLimiter | None = None,
    tool_runtime: LiveToolRuntime | None = None,
) -> ProviderResponse:
    sys_msg = case.system or suite.system
    initial_messages: list[dict[str, Any]] = [{"role": "user", "content": case.prompt}]
    effective_tools = list(case.tools)
    if tool_runtime is not None and tool_runtime.discovered_tools:
        known_names = {
            str((t.get("function") or t).get("name", ""))
            for t in effective_tools
            if isinstance(t, dict)
        }
        for dt in tool_runtime.discovered_tools:
            dname = str((dt.get("function") or dt).get("name", ""))
            if dname and dname not in known_names:
                effective_tools.append(dt)
                known_names.add(dname)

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
            tools=effective_tools,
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
        call_counts: dict[str, int] = {}
        total_latency = 0.0
        first_ttft: float | None = None
        last_tps: float | None = None
        total_pt = 0
        total_ct = 0
        total_cached = 0
        total_cache_create = 0
        total_reasoning = 0
        total_cost = 0.0
        turns = 0
        last_content = ""
        last_model = provider.model

        for turn_idx in range(case.max_turns):
            if rate_limiter is not None:
                rate_limiter.acquire()
            resp = provider.complete_messages(messages, effective_tools, sys_msg, case=case)
            turns += 1
            total_latency += resp.latency_ms
            if first_ttft is None and resp.ttft_ms is not None:
                first_ttft = resp.ttft_ms
            if resp.tokens_per_sec is not None:
                last_tps = resp.tokens_per_sec
            total_pt += resp.prompt_tokens
            total_ct += resp.completion_tokens
            total_cached += resp.cached_tokens
            total_cache_create += resp.cache_creation_tokens
            total_reasoning += resp.reasoning_tokens
            total_cost += resp.cost_usd
            last_content = resp.content
            last_model = resp.model or last_model
            all_calls.extend(resp.tool_calls)

            turn_entry: dict[str, Any] = {
                "turn": turns,
                "latency_ms": round(resp.latency_ms, 2),
                **({"ttft_ms": round(resp.ttft_ms, 2)} if resp.ttft_ms is not None else {}),
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "reasoning_tokens": resp.reasoning_tokens,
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
                live_out: str | None = None
                if tool_runtime is not None and tool_runtime.can_handle(tc.name):
                    live_out = tool_runtime.call(tc.name, tc.arguments)
                if live_out is not None:
                    tool_out = live_out
                else:
                    tool_out = _resolve_mock_tool(tc.name, tc.arguments, case.mock_tools, call_counts)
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
            cache_creation_tokens=total_cache_create,
            reasoning_tokens=total_reasoning,
            ttft_ms=first_ttft,
            tokens_per_sec=last_tps,
            trace=trace,
        )
    else:
        if rate_limiter is not None:
            rate_limiter.acquire()
        if effective_tools != case.tools and provider.supports_multi_turn():
            single = provider.complete_messages(initial_messages, effective_tools, sys_msg, case=case)
        else:
            single = provider.complete(case, suite.system)
        trace = single.trace or [
            {
                "turn": 1,
                "latency_ms": round(single.latency_ms, 2),
                **({"ttft_ms": round(single.ttft_ms, 2)} if single.ttft_ms is not None else {}),
                "prompt_tokens": single.prompt_tokens,
                "completion_tokens": single.completion_tokens,
                "reasoning_tokens": single.reasoning_tokens,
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
            cache_creation_tokens=single.cache_creation_tokens,
            reasoning_tokens=single.reasoning_tokens,
            ttft_ms=single.ttft_ms,
            tokens_per_sec=single.tokens_per_sec,
            trace=trace,
        )

    if cache is not None and cache_key is not None:
        cache.put(cache_key, provider.name, combined)
    return combined


def _trial_to_dict(tr: TrialResult) -> dict[str, Any]:
    return {
        "trial": tr.trial,
        "passed": tr.passed,
        "latency_ms": tr.latency_ms,
        "total_tokens": tr.total_tokens,
        "assertions": [
            {
                "grader": a.grader,
                "passed": a.passed,
                "detail": a.detail,
                "score": a.score,
                "judge_tokens": a.judge_tokens,
                "judge_cost_usd": a.judge_cost_usd,
            }
            for a in tr.assertions
        ],
        "output_preview": tr.output_preview,
        "output": tr.output,
        "prompt_tokens": tr.prompt_tokens,
        "completion_tokens": tr.completion_tokens,
        "cost_usd": tr.cost_usd,
        "tool_calls": [
            {"name": tc.name, "arguments": tc.arguments, "id": tc.id, "thought_signature": tc.thought_signature}
            for tc in tr.tool_calls
        ],
        "turns": tr.turns,
        "cached": tr.cached,
        "error": tr.error,
        "cached_tokens": tr.cached_tokens,
        "cache_creation_tokens": tr.cache_creation_tokens,
        "reasoning_tokens": tr.reasoning_tokens,
        "judge_tokens": tr.judge_tokens,
        "judge_cost_usd": tr.judge_cost_usd,
        "ttft_ms": tr.ttft_ms,
        "tokens_per_sec": tr.tokens_per_sec,
        "trace": tr.trace,
    }


def _trial_from_dict(d: dict[str, Any]) -> TrialResult:
    return TrialResult(
        trial=int(d["trial"]),
        passed=bool(d["passed"]),
        latency_ms=float(d["latency_ms"]),
        total_tokens=int(d["total_tokens"]),
        assertions=[
            AssertionResult(
                grader=str(a["grader"]),
                passed=bool(a["passed"]),
                detail=str(a["detail"]),
                score=a.get("score"),
                judge_tokens=int(a.get("judge_tokens", 0)),
                judge_cost_usd=float(a.get("judge_cost_usd", 0.0)),
            )
            for a in d.get("assertions", [])
        ],
        output_preview=str(d.get("output_preview", "")),
        output=str(d.get("output", "")),
        prompt_tokens=int(d.get("prompt_tokens", 0)),
        completion_tokens=int(d.get("completion_tokens", 0)),
        cost_usd=float(d.get("cost_usd", 0.0)),
        tool_calls=[
            ToolCall(
                name=str(tc["name"]),
                arguments=dict(tc.get("arguments") or {}),
                id=str(tc.get("id", "")),
                thought_signature=str(tc.get("thought_signature", "")),
            )
            for tc in d.get("tool_calls", [])
        ],
        turns=int(d.get("turns", 1)),
        cached=bool(d.get("cached", False)),
        error=d.get("error"),
        cached_tokens=int(d.get("cached_tokens", 0)),
        cache_creation_tokens=int(d.get("cache_creation_tokens", 0)),
        reasoning_tokens=int(d.get("reasoning_tokens", 0)),
        judge_tokens=int(d.get("judge_tokens", 0)),
        judge_cost_usd=float(d.get("judge_cost_usd", 0.0)),
        ttft_ms=float(d["ttft_ms"]) if d.get("ttft_ms") is not None else None,
        tokens_per_sec=float(d["tokens_per_sec"]) if d.get("tokens_per_sec") is not None else None,
        trace=list(d.get("trace", [])),
    )


def _load_checkpoints(path: Path) -> dict[tuple[str, int], TrialResult]:
    out: dict[tuple[str, int], TrialResult] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            cid = str(row["case_id"])
            tnum = int(row["trial"])
            out[(cid, tnum)] = _trial_from_dict(row["result"])
        except (KeyError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return out


def _run_trial(
    case: EvalCase,
    suite: EvalSuite,
    provider: Provider,
    trial: int,
    cache: ResponseCache | None,
    judge_provider: Provider | None,
    rate_limiter: RateLimiter | None = None,
    tool_runtime: LiveToolRuntime | None = None,
) -> TrialResult:
    try:
        resp = _invoke_provider(
            case,
            suite,
            provider,
            trial,
            cache,
            rate_limiter=rate_limiter,
            tool_runtime=tool_runtime,
        )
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
    total_toks = resp.prompt_tokens + resp.completion_tokens + resp.reasoning_tokens + judge_toks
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
        cache_creation_tokens=resp.cache_creation_tokens,
        reasoning_tokens=resp.reasoning_tokens,
        judge_tokens=judge_toks,
        judge_cost_usd=judge_cost,
        ttft_ms=resp.ttft_ms,
        tokens_per_sec=resp.tokens_per_sec,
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
    rate_limiter: RateLimiter | None = None,
    checkpoint_path: str | Path | None = None,
    progress_cb: Callable[[str, int, int, int, TrialResult], None] | None = None,
) -> SuiteResult:
    trials = max(1, trials)
    selected = [
        c for c in suite.cases if not tag_filter or tag_filter in c.tags
    ]
    if not selected:
        raise ValueError(f"no cases matched tag '{tag_filter}'")

    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    restored = _load_checkpoints(ckpt_file) if ckpt_file is not None else {}
    ckpt_lock = threading.Lock()
    prog_lock = threading.Lock()

    tasks = [(c_idx, t_num) for c_idx in range(len(selected)) for t_num in range(1, trials + 1)]
    total_tasks = len(tasks)
    completed = 0
    buckets: list[list[TrialResult | None]] = [[None] * trials for _ in selected]
    pending: list[tuple[int, int]] = []

    for c_idx, t_num in tasks:
        cid = selected[c_idx].id
        if (cid, t_num) in restored:
            tr = restored[(cid, t_num)]
            buckets[c_idx][t_num - 1] = tr
            completed += 1
            if progress_cb is not None:
                progress_cb(cid, t_num, completed, total_tasks, tr)
        else:
            pending.append((c_idx, t_num))

    cassette_store = getattr(provider, "_store", None)
    replay_only = provider.name == "replay"
    all_mcp_specs: list[dict[str, Any]] = list(suite.mcp_servers)
    all_cmd_tools: dict[str, Any] = dict(suite.command_tools)
    for c in selected:
        all_mcp_specs.extend(c.mcp_servers)
        all_cmd_tools.update(c.command_tools)

    with LiveToolRuntime(
        mcp_specs=all_mcp_specs,
        command_tools=all_cmd_tools,
        cassette_store=cassette_store,
        replay_only=replay_only,
    ) as tool_runtime:
        def _execute_one(c_idx: int, t_num: int) -> tuple[int, int, TrialResult]:
            nonlocal completed
            case = selected[c_idx]
            tr = _run_trial(
                case,
                suite,
                provider,
                t_num,
                cache,
                judge_provider,
                rate_limiter=rate_limiter,
                tool_runtime=tool_runtime,
            )
            if ckpt_file is not None:
                record = json.dumps({"case_id": case.id, "trial": t_num, "result": _trial_to_dict(tr)}, separators=(",", ":"))
                with ckpt_lock:
                    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                    with ckpt_file.open("a", encoding="utf-8") as fh:
                        fh.write(record + "\n")
            with prog_lock:
                completed += 1
                done_now = completed
            if progress_cb is not None:
                progress_cb(case.id, t_num, done_now, total_tasks, tr)
            return c_idx, t_num, tr

        max_workers = max(1, min(workers, len(pending))) if pending else 1
        if max_workers == 1:
            for c_idx, t_num in pending:
                _, _, tr = _execute_one(c_idx, t_num)
                buckets[c_idx][t_num - 1] = tr
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_execute_one, c_idx, t_num) for c_idx, t_num in pending]
                for fut in futs:
                    c_idx, t_num, tr = fut.result()
                    buckets[c_idx][t_num - 1] = tr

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
    all_ttfts = [tr.ttft_ms for tr in all_trials if tr.error is None and tr.ttft_ms is not None]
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
        p50_ttft_ms=_percentile(all_ttfts, 50.0) if all_ttfts else None,
    )


def run_matrix(
    suite: EvalSuite,
    targets: list[tuple[str, Provider, str | None]],
    trials: int = 1,
    workers: int = 4,
    tag_filter: str | None = None,
    cache: ResponseCache | None = None,
    judge_provider: Provider | None = None,
    rate_limiter: RateLimiter | None = None,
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
            rate_limiter=rate_limiter,
        )
        entries.append(MatrixEntry(label=label, result=res))
    return MatrixResult(suite=suite.name, trials_per_case=max(1, trials), entries=entries)
