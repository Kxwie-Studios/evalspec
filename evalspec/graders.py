import json
import re
import subprocess
from typing import Any

from .cache import ResponseCache, make_cache_key
from .models import AssertionResult, EvalCase, ProviderResponse

KNOWN_GRADERS = {
    "exact",
    "contains",
    "not_contains",
    "regex",
    "json_valid",
    "json_schema",
    "json_path",
    "tool_calls",
    "max_latency_ms",
    "max_ttft_ms",
    "max_tokens",
    "max_cost_usd",
    "max_turns",
    "any_of",
    "all_of",
    "command",
    "llm_judge",
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[bool, Any]:
    raw = text.strip()
    if not raw:
        return False, None
    try:
        return True, json.loads(raw)
    except json.JSONDecodeError:
        pass
    for match in _JSON_FENCE_RE.finditer(raw):
        try:
            return True, json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw, idx)
                return True, obj
            except json.JSONDecodeError:
                continue
    return False, None


def _strict_equals(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, bool) != isinstance(rhs, bool):
        return False
    if isinstance(lhs, dict) and isinstance(rhs, dict):
        if lhs.keys() != rhs.keys():
            return False
        return all(_strict_equals(lhs[k], rhs[k]) for k in lhs)
    if isinstance(lhs, list) and isinstance(rhs, list):
        if len(lhs) != len(rhs):
            return False
        return all(_strict_equals(a, b) for a, b in zip(lhs, rhs))
    return bool(lhs == rhs)


def _resolve_path(obj: Any, path: str) -> tuple[bool, Any]:
    current = obj
    for segment in path.split("."):
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif isinstance(current, list):
            try:
                idx = int(segment)
                current = current[idx]
            except (ValueError, IndexError):
                return False, None
        else:
            return False, None
    return True, current


def _matches_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_matches_type(value, t) for t in expected)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return False


def _validate_schema_node(val: Any, schema: dict[str, Any], path: str = "$") -> str | None:
    if "type" in schema and not _matches_type(val, schema["type"]):
        return f"{path}: expected type {schema['type']}"
    if "const" in schema and not _strict_equals(val, schema["const"]):
        return f"{path}: expected const {schema['const']!r}, got {val!r}"
    if "enum" in schema and not any(_strict_equals(val, cand) for cand in schema["enum"]):
        return f"{path}: value {val!r} not in {schema['enum']!r}"

    min_num = schema.get("minimum", schema.get("min"))
    if min_num is not None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"{path}: expected numeric value for minimum"
        if val < min_num:
            return f"{path}: value {val} < minimum {min_num}"

    max_num = schema.get("maximum", schema.get("max"))
    if max_num is not None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"{path}: expected numeric value for maximum"
        if val > max_num:
            return f"{path}: value {val} > maximum {max_num}"

    min_len = schema.get("minLength", schema.get("min_length"))
    if min_len is not None:
        if not isinstance(val, (str, list)):
            return f"{path}: expected string or array for minLength"
        if len(val) < int(min_len):
            return f"{path}: length {len(val)} < {min_len}"

    max_len = schema.get("maxLength", schema.get("max_length"))
    if max_len is not None:
        if not isinstance(val, (str, list)):
            return f"{path}: expected string or array for maxLength"
        if len(val) > int(max_len):
            return f"{path}: length {len(val)} > {max_len}"

    if "pattern" in schema:
        if not isinstance(val, str):
            return f"{path}: expected string for pattern"
        try:
            if re.search(str(schema["pattern"]), val) is None:
                return f"{path}: string did not match pattern /{schema['pattern']}/"
        except re.error as err:
            return f"{path}: invalid schema pattern: {err}"

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        if not any(_validate_schema_node(val, sub, path) is None for sub in schema["anyOf"] if isinstance(sub, dict)):
            return f"{path}: did not match anyOf branches"

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        hits = sum(1 for sub in schema["oneOf"] if isinstance(sub, dict) and _validate_schema_node(val, sub, path) is None)
        if hits != 1:
            return f"{path}: expected exactly 1 oneOf match, got {hits}"

    if isinstance(val, dict):
        required = schema.get("required", [])
        missing = [k for k in required if k not in val]
        if missing:
            return f"{path}: missing required keys: {', '.join(missing)}"
        props = schema.get("properties", {})
        if isinstance(props, dict):
            for key, sub_schema in props.items():
                if key in val and isinstance(sub_schema, dict):
                    err = _validate_schema_node(val[key], sub_schema, f"{path}.{key}")
                    if err:
                        return err
        add_props = schema.get("additionalProperties", True)
        if add_props is False:
            extra = [k for k in val if k not in props]
            if extra:
                return f"{path}: unexpected additionalProperties: {', '.join(extra)}"
        elif isinstance(add_props, dict):
            for key, extra_val in val.items():
                if key not in props:
                    err = _validate_schema_node(extra_val, add_props, f"{path}.{key}")
                    if err:
                        return err

    if isinstance(val, list):
        if "minItems" in schema and len(val) < int(schema["minItems"]):
            return f"{path}: array length {len(val)} < minItems {schema['minItems']}"
        if "maxItems" in schema and len(val) > int(schema["maxItems"]):
            return f"{path}: array length {len(val)} > maxItems {schema['maxItems']}"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(val):
                err = _validate_schema_node(item, items_schema, f"{path}[{idx}]")
                if err:
                    return err

    return None


def _invoke_judge_once(
    judge_provider: Any,
    judge_prompt: str,
    judge_sys: str,
    case: EvalCase | None,
    mock_resp: dict[str, Any] | None,
    trial_idx: int,
    cache: ResponseCache | None,
) -> tuple[ProviderResponse | None, str | None]:
    judge_case = EvalCase(
        id=f"judge:{case.id if case else 'inline'}",
        prompt=judge_prompt,
        assertions=[],
        mock_response=mock_resp,
        response_format={"type": "json_object"},
    )
    cache_key: str | None = None
    jresp: ProviderResponse | None = None
    if cache is not None:
        cache_key = make_cache_key(
            provider=f"judge:{judge_provider.name}",
            model=judge_provider.model,
            temperature=getattr(judge_provider, "temperature", None),
            system_prompt=judge_sys,
            messages=[{"role": "user", "content": judge_prompt}],
            tools=[],
            trial=trial_idx,
            base_url=getattr(judge_provider, "base_url", ""),
        )
        jresp = cache.get(cache_key)

    if jresp is None:
        try:
            jresp = judge_provider.complete(judge_case, judge_sys)
        except Exception as err:
            return None, f"judge provider failed: {err}"
        if cache is not None and cache_key is not None:
            cache.put(cache_key, f"judge:{judge_provider.name}", jresp)
    return jresp, None


def _grade_llm_judge_pairwise(
    spec: dict[str, Any],
    response: ProviderResponse,
    judge_provider: Any,
    case: EvalCase | None,
    cache: ResponseCache | None = None,
) -> AssertionResult:
    rubric = str(spec.get("rubric", "")).strip()
    reference = str(spec.get("reference", spec.get("baseline", "")))
    swap_order = bool(spec.get("swap_order", True))
    samples = max(1, int(spec.get("samples", 1)))
    min_score = float(spec.get("min_score", 0.5))
    prompt_text = case.prompt if case is not None else ""
    judge_sys = "You are a strict pairwise evaluation judge. Respond with valid JSON only."

    orderings = [("candidate_first", response.content, reference)]
    if swap_order:
        orderings.append(("reference_first", reference, response.content))

    mock_raw = spec.get("mock_judge_response")
    mock_list = mock_raw if isinstance(mock_raw, list) else None
    total_tokens = 0
    total_cost = 0.0
    points = 0.0
    votes = 0
    reasons: list[str] = []
    call_idx = 0

    for s_idx in range(samples):
        for order_tag, text_a, text_b in orderings:
            call_idx += 1
            judge_prompt = (
                "Compare Response A and Response B strictly against the rubric.\n"
                'Return JSON only: {"winner": "A"|"B"|"tie", "reason": "short explanation"}.\n\n'
                f"User prompt:\n{prompt_text}\n\n"
                f"Rubric:\n{rubric}\n\n"
                f"Response A:\n{text_a}\n\n"
                f"Response B:\n{text_b}"
            )
            mock_for_call = (
                mock_list[min(call_idx - 1, len(mock_list) - 1)]
                if mock_list
                else (mock_raw if isinstance(mock_raw, dict) else None)
            )
            jresp, err = _invoke_judge_once(
                judge_provider,
                judge_prompt,
                judge_sys,
                case,
                mock_for_call,
                s_idx + 1,
                cache,
            )
            if err or jresp is None:
                return AssertionResult(
                    "llm_judge",
                    False,
                    err or "judge failed",
                    judge_tokens=total_tokens,
                    judge_cost_usd=total_cost,
                )
            total_tokens += jresp.prompt_tokens + jresp.completion_tokens
            total_cost += jresp.cost_usd
            ok_json, parsed = extract_json(jresp.content)
            if not ok_json or not isinstance(parsed, dict):
                return AssertionResult(
                    "llm_judge",
                    False,
                    "pairwise judge output is not valid JSON object",
                    judge_tokens=total_tokens,
                    judge_cost_usd=total_cost,
                )
            winner = str(parsed.get("winner", "")).strip().upper()
            if winner not in ("A", "B", "TIE"):
                return AssertionResult(
                    "llm_judge",
                    False,
                    f"pairwise judge JSON missing valid 'winner' (got {winner!r})",
                    judge_tokens=total_tokens,
                    judge_cost_usd=total_cost,
                )
            cand_label = "A" if order_tag == "candidate_first" else "B"
            if winner == cand_label:
                points += 1.0
                verdict = "win"
            elif winner == "TIE":
                points += 0.5
                verdict = "tie"
            else:
                verdict = "loss"
            votes += 1
            r = str(parsed.get("reason", "")).strip()
            reasons.append(f"{order_tag}={verdict}" + (f"({r})" if r else ""))

    win_rate = points / max(1, votes)
    passed = win_rate >= min_score
    return AssertionResult(
        "llm_judge",
        passed,
        f"pairwise win_rate={win_rate:.2f} (min {min_score:.2f}, n={votes}): " + "; ".join(reasons[:4]),
        score=win_rate,
        judge_tokens=total_tokens,
        judge_cost_usd=total_cost,
    )


def _grade_llm_judge(
    spec: dict[str, Any],
    response: ProviderResponse,
    judge_provider: Any,
    case: EvalCase | None,
    cache: ResponseCache | None = None,
) -> AssertionResult:
    rubric = str(spec.get("rubric", "")).strip()
    if not rubric:
        return AssertionResult("llm_judge", False, "llm_judge requires a non-empty 'rubric'")
    if judge_provider is None:
        return AssertionResult("llm_judge", False, "no judge provider configured (pass --judge-provider)")
    if "reference" in spec or "baseline" in spec:
        return _grade_llm_judge_pairwise(spec, response, judge_provider, case, cache=cache)

    min_score = float(spec.get("min_score", 0.7))
    samples = max(1, int(spec.get("samples", 1)))
    prompt_text = case.prompt if case is not None else ""
    judge_prompt = (
        "Grade the candidate assistant response strictly against the rubric.\n"
        'Return JSON only: {"pass": true|false, "score": 0.0-1.0, "reason": "short explanation"}.\n\n'
        f"User prompt:\n{prompt_text}\n\n"
        f"Rubric:\n{rubric}\n\n"
        f"Candidate output:\n{response.content}"
    )
    judge_sys = "You are a strict evaluation judge. Respond with valid JSON only."
    mock_raw = spec.get("mock_judge_response")
    mock_list = mock_raw if isinstance(mock_raw, list) else None

    total_tokens = 0
    total_cost = 0.0
    scores: list[float] = []
    pass_votes = 0
    last_reason = ""

    for s_idx in range(samples):
        mock_for_call = (
            mock_list[min(s_idx, len(mock_list) - 1)]
            if mock_list
            else (mock_raw if isinstance(mock_raw, dict) else None)
        )
        jresp, err = _invoke_judge_once(
            judge_provider,
            judge_prompt,
            judge_sys,
            case,
            mock_for_call,
            s_idx + 1,
            cache,
        )
        if err or jresp is None:
            return AssertionResult(
                "llm_judge",
                False,
                err or "judge failed",
                judge_tokens=total_tokens,
                judge_cost_usd=total_cost,
            )
        total_tokens += jresp.prompt_tokens + jresp.completion_tokens
        total_cost += jresp.cost_usd
        ok_json, parsed = extract_json(jresp.content)
        if not ok_json or not isinstance(parsed, dict):
            return AssertionResult(
                "llm_judge",
                False,
                "judge output is not valid JSON object",
                judge_tokens=total_tokens,
                judge_cost_usd=total_cost,
            )
        raw_score = parsed.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raw_pass = parsed.get("pass")
            if not isinstance(raw_pass, bool):
                return AssertionResult(
                    "llm_judge",
                    False,
                    "judge JSON missing numeric 'score' or boolean 'pass'",
                    judge_tokens=total_tokens,
                    judge_cost_usd=total_cost,
                )
            score = 1.0 if raw_pass else 0.0
        else:
            score = max(0.0, min(1.0, float(raw_score)))
        explicit_pass = parsed.get("pass")
        sample_passed = score >= min_score and (explicit_pass is not False)
        if sample_passed:
            pass_votes += 1
        scores.append(score)
        last_reason = str(parsed.get("reason", "")).strip() or f"score={score:.2f}"

    avg_score = sum(scores) / len(scores)
    if samples == 1:
        passed = pass_votes == 1
        detail = f"score={avg_score:.2f} (min {min_score:.2f}): {last_reason}"
    else:
        majority = (samples // 2) + 1
        passed = pass_votes >= majority and avg_score >= min_score
        detail = f"score={avg_score:.2f} (votes={pass_votes}/{samples}, min {min_score:.2f}): {last_reason}"
    return AssertionResult(
        "llm_judge",
        passed,
        detail,
        score=avg_score,
        judge_tokens=total_tokens,
        judge_cost_usd=total_cost,
    )


def grade_assertion(
    spec: dict[str, Any],
    response: ProviderResponse,
    judge_provider: Any = None,
    case: EvalCase | None = None,
    cache: ResponseCache | None = None,
) -> AssertionResult:
    grader = str(spec.get("type", "")).strip()
    text = response.content

    if grader == "exact":
        expected = str(spec.get("value", ""))
        strip_ws = bool(spec.get("strip", True))
        case_sensitive = bool(spec.get("case_sensitive", True))
        lhs = text.strip() if strip_ws else text
        rhs = expected.strip() if strip_ws else expected
        if not case_sensitive:
            lhs, rhs = lhs.lower(), rhs.lower()
        ok = lhs == rhs
        return AssertionResult(grader, ok, "matched" if ok else f"expected {rhs!r}, got {lhs[:80]!r}")

    if grader == "contains":
        needle = str(spec.get("value", ""))
        ci = bool(spec.get("ignore_case", True))
        ok = (needle.lower() in text.lower()) if ci else (needle in text)
        return AssertionResult(grader, ok, f"found {needle!r}" if ok else f"missing {needle!r}")

    if grader == "not_contains":
        needle = str(spec.get("value", ""))
        ci = bool(spec.get("ignore_case", True))
        present = (needle.lower() in text.lower()) if ci else (needle in text)
        ok = not present
        return AssertionResult(grader, ok, f"absent {needle!r}" if ok else f"unexpectedly found {needle!r}")

    if grader == "regex":
        pattern = str(spec.get("pattern", ""))
        flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
        try:
            ok = re.search(pattern, text, flags) is not None
        except re.error as err:
            return AssertionResult(grader, False, f"invalid regex /{pattern}/: {err}")
        return AssertionResult(grader, ok, f"matched /{pattern}/" if ok else f"did not match /{pattern}/")

    if grader == "json_valid":
        ok, _ = extract_json(text)
        return AssertionResult(grader, ok, "valid JSON" if ok else "output is not valid JSON")

    if grader == "json_schema":
        ok, parsed = extract_json(text)
        if not ok:
            return AssertionResult(grader, False, "output is not valid JSON")
        root_schema = spec.get("schema") if isinstance(spec.get("schema"), dict) else {
            k: v for k, v in spec.items() if k != "type"
        }
        if "type" not in root_schema and ("required" in root_schema or "properties" in root_schema or "additionalProperties" in root_schema):
            root_schema = {"type": "object", **root_schema}
        err = _validate_schema_node(parsed, root_schema, "$")
        if err:
            return AssertionResult(grader, False, err)
        return AssertionResult(grader, True, "schema satisfied")

    if grader == "json_path":
        ok, parsed = extract_json(text)
        if not ok:
            return AssertionResult(grader, False, "output is not valid JSON")
        path = str(spec.get("path", ""))
        found, value = _resolve_path(parsed, path)
        if not found:
            return AssertionResult(grader, False, f"path '{path}' not found")
        if "equals" in spec:
            eq = _strict_equals(value, spec["equals"])
            return AssertionResult(
                grader,
                eq,
                f"{path} == {spec['equals']!r}" if eq else f"{path} expected {spec['equals']!r}, got {value!r}",
            )
        if "contains" in spec:
            target = spec["contains"]
            if isinstance(value, str):
                has = str(target).lower() in value.lower()
            elif isinstance(value, list):
                has = any(_strict_equals(item, target) for item in value)
            else:
                has = False
            return AssertionResult(
                grader,
                has,
                f"{path} contains {target!r}" if has else f"{path} missing {target!r}",
            )
        return AssertionResult(grader, True, f"path '{path}' exists")

    if grader == "tool_calls":
        called_names = [tc.name for tc in response.tool_calls]
        required = list(spec.get("required", []))
        forbidden = set(spec.get("forbidden", []))
        ordered = bool(spec.get("ordered", False))
        strict_order = bool(spec.get("strict_order", False))
        min_calls = spec.get("min_calls")
        max_calls = spec.get("max_calls")

        if min_calls is not None and len(called_names) < int(min_calls):
            return AssertionResult(grader, False, f"expected >= {int(min_calls)} tool calls, got {len(called_names)}")
        if max_calls is not None and len(called_names) > int(max_calls):
            return AssertionResult(grader, False, f"expected <= {int(max_calls)} tool calls, got {len(called_names)}")

        hit_forbidden = [n for n in called_names if n in forbidden]
        if hit_forbidden:
            return AssertionResult(grader, False, f"forbidden tool(s) called: {', '.join(hit_forbidden)}")

        if strict_order:
            if called_names != required:
                return AssertionResult(
                    grader,
                    False,
                    f"expected exact tool sequence {required}, got {called_names}",
                )
        elif ordered:
            idx = 0
            for name in called_names:
                if idx < len(required) and name == required[idx]:
                    idx += 1
            if idx < len(required):
                return AssertionResult(
                    grader,
                    False,
                    f"expected ordered tools {required}, got {called_names}",
                )
        else:
            missing = [r for r in required if r not in called_names]
            if missing:
                return AssertionResult(grader, False, f"missing tool call(s): {', '.join(missing)}")

        arg_checks = spec.get("args", {})
        for tool_name, expected_args in arg_checks.items():
            matching = [tc for tc in response.tool_calls if tc.name == tool_name]
            if not matching:
                return AssertionResult(grader, False, f"tool '{tool_name}' was never called")
            matched_one = any(
                all(
                    k in tc.arguments and _strict_equals(tc.arguments[k], v)
                    for k, v in expected_args.items()
                )
                for tc in matching
            )
            if not matched_one:
                return AssertionResult(
                    grader,
                    False,
                    f"tool '{tool_name}' did not match expected args {expected_args!r}",
                )

        arg_schemas = spec.get("arg_schemas", {})
        for tool_name, schema_spec in arg_schemas.items():
            matching = [tc for tc in response.tool_calls if tc.name == tool_name]
            if not matching:
                return AssertionResult(grader, False, f"tool '{tool_name}' was never called")
            if isinstance(schema_spec, dict):
                norm_schema = (
                    {"type": "object", **schema_spec}
                    if "type" not in schema_spec
                    and ("required" in schema_spec or "properties" in schema_spec or "additionalProperties" in schema_spec)
                    else schema_spec
                )
                errs = [_validate_schema_node(tc.arguments, norm_schema, f"${tool_name}") for tc in matching]
                if all(e is not None for e in errs):
                    return AssertionResult(grader, False, errs[0] or f"tool '{tool_name}' args failed schema")

        return AssertionResult(grader, True, f"tool trajectory valid ({len(called_names)} calls)")

    if grader == "max_latency_ms":
        limit = float(spec.get("limit", 0))
        ok = response.latency_ms <= limit
        return AssertionResult(
            grader,
            ok,
            f"{response.latency_ms:.1f}ms <= {limit:.1f}ms" if ok else f"{response.latency_ms:.1f}ms exceeded {limit:.1f}ms",
        )

    if grader == "max_ttft_ms":
        limit = float(spec.get("limit", 0))
        if response.ttft_ms is None:
            return AssertionResult(grader, False, "ttft_ms not recorded (enable --stream)")
        ok = response.ttft_ms <= limit
        return AssertionResult(
            grader,
            ok,
            f"ttft {response.ttft_ms:.1f}ms <= {limit:.1f}ms" if ok else f"ttft {response.ttft_ms:.1f}ms exceeded {limit:.1f}ms",
        )

    if grader == "max_tokens":
        limit = int(spec.get("limit", 0))
        total = response.prompt_tokens + response.completion_tokens + response.reasoning_tokens
        ok = total <= limit
        return AssertionResult(
            grader,
            ok,
            f"{total} tokens <= {limit}" if ok else f"{total} tokens exceeded {limit}",
        )

    if grader == "max_turns":
        limit = int(spec.get("limit", 1))
        ok = response.turns <= limit
        return AssertionResult(
            grader,
            ok,
            f"{response.turns} turns <= {limit}" if ok else f"{response.turns} turns exceeded {limit}",
        )

    if grader == "max_cost_usd":
        limit = float(spec.get("limit", 0.0))
        ok = response.cost_usd <= limit
        return AssertionResult(
            grader,
            ok,
            f"${response.cost_usd:.6f} <= ${limit:.6f}" if ok else f"${response.cost_usd:.6f} exceeded ${limit:.6f}",
        )

    if grader == "any_of":
        subs = spec.get("assertions") or []
        if not isinstance(subs, list) or not subs:
            return AssertionResult(grader, False, "any_of requires non-empty 'assertions'")
        sub_results = [
            grade_assertion(s, response, judge_provider=judge_provider, case=case, cache=cache)
            for s in subs
        ]
        ok = any(r.passed for r in sub_results)
        j_toks = sum(r.judge_tokens for r in sub_results)
        j_cost = sum(r.judge_cost_usd for r in sub_results)
        detail = (
            f"matched {next(r.grader for r in sub_results if r.passed)}"
            if ok
            else "none matched: " + "; ".join(f"{r.grader}: {r.detail}" for r in sub_results)
        )
        return AssertionResult(grader, ok, detail, judge_tokens=j_toks, judge_cost_usd=j_cost)

    if grader == "all_of":
        subs = spec.get("assertions") or []
        if not isinstance(subs, list) or not subs:
            return AssertionResult(grader, False, "all_of requires non-empty 'assertions'")
        sub_results = [
            grade_assertion(s, response, judge_provider=judge_provider, case=case, cache=cache)
            for s in subs
        ]
        failed = [r for r in sub_results if not r.passed]
        ok = not failed
        j_toks = sum(r.judge_tokens for r in sub_results)
        j_cost = sum(r.judge_cost_usd for r in sub_results)
        detail = (
            f"all {len(sub_results)} assertions passed"
            if ok
            else "; ".join(f"{r.grader}: {r.detail}" for r in failed)
        )
        return AssertionResult(grader, ok, detail, judge_tokens=j_toks, judge_cost_usd=j_cost)

    if grader == "command":
        cmd = spec.get("cmd")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            return AssertionResult(grader, False, "command grader requires non-empty string list 'cmd'")
        timeout_s = max(0.1, float(spec.get("timeout_s", 10.0)))
        expected_exit = int(spec.get("expected_exit", 0))
        try:
            proc = subprocess.run(
                cmd,
                input=text,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return AssertionResult(grader, False, f"command timed out after {timeout_s:.1f}s")
        except OSError as err:
            return AssertionResult(grader, False, f"command failed to start: {err}")
        if proc.returncode != expected_exit:
            snippet = (proc.stderr or proc.stdout or "").strip()[:120]
            return AssertionResult(
                grader,
                False,
                f"exit {proc.returncode} != {expected_exit}" + (f": {snippet}" if snippet else ""),
            )
        needle = spec.get("stdout_contains")
        if needle is not None and str(needle) not in (proc.stdout or ""):
            return AssertionResult(grader, False, f"stdout missing {needle!r}")
        return AssertionResult(grader, True, f"command exited {proc.returncode}")

    if grader == "llm_judge":
        return _grade_llm_judge(spec, response, judge_provider, case, cache=cache)

    return AssertionResult(grader or "unknown", False, f"unsupported grader type: {grader!r}")
