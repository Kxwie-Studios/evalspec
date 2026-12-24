import json
import re
from typing import Any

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
    "max_tokens",
    "max_cost_usd",
    "llm_judge",
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[bool, Any]:
    raw = text.strip()
    try:
        return True, json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = _JSON_FENCE_RE.search(raw)
    if match:
        try:
            return True, json.loads(match.group(1))
        except json.JSONDecodeError:
            return False, None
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


def _matches_type(value: Any, expected: str) -> bool:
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


def _grade_llm_judge(
    spec: dict[str, Any],
    response: ProviderResponse,
    judge_provider: Any,
    case: EvalCase | None,
) -> AssertionResult:
    rubric = str(spec.get("rubric", "")).strip()
    if not rubric:
        return AssertionResult("llm_judge", False, "llm_judge requires a non-empty 'rubric'")
    if judge_provider is None:
        return AssertionResult("llm_judge", False, "no judge provider configured (pass --judge-provider)")
    min_score = float(spec.get("min_score", 0.7))
    prompt_text = case.prompt if case is not None else ""
    judge_prompt = (
        "Grade the candidate assistant response strictly against the rubric.\n"
        "Return JSON only: {\"pass\": true|false, \"score\": 0.0-1.0, \"reason\": \"short explanation\"}.\n\n"
        f"User prompt:\n{prompt_text}\n\n"
        f"Rubric:\n{rubric}\n\n"
        f"Candidate output:\n{response.content}"
    )
    judge_case = EvalCase(
        id=f"judge:{case.id if case else 'inline'}",
        prompt=judge_prompt,
        assertions=[],
        mock_response=spec.get("mock_judge_response"),
    )
    try:
        jresp = judge_provider.complete(
            judge_case,
            "You are a strict evaluation judge. Respond with valid JSON only.",
        )
    except Exception as err:
        return AssertionResult("llm_judge", False, f"judge provider failed: {err}")

    ok_json, parsed = extract_json(jresp.content)
    if not ok_json or not isinstance(parsed, dict):
        return AssertionResult("llm_judge", False, "judge output is not valid JSON object")
    raw_score = parsed.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raw_pass = parsed.get("pass")
        if not isinstance(raw_pass, bool):
            return AssertionResult("llm_judge", False, "judge JSON missing numeric 'score' or boolean 'pass'")
        score = 1.0 if raw_pass else 0.0
    else:
        score = max(0.0, min(1.0, float(raw_score)))
    explicit_pass = parsed.get("pass")
    passed = score >= min_score and (explicit_pass is not False)
    reason = str(parsed.get("reason", "")).strip() or f"score={score:.2f}"
    return AssertionResult(
        "llm_judge",
        passed,
        f"score={score:.2f} (min {min_score:.2f}): {reason}",
        score=score,
    )


def grade_assertion(
    spec: dict[str, Any],
    response: ProviderResponse,
    judge_provider: Any = None,
    case: EvalCase | None = None,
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
        if not ok or not isinstance(parsed, dict):
            return AssertionResult(grader, False, "output is not a JSON object")
        required = spec.get("required", [])
        missing = [k for k in required if k not in parsed]
        if missing:
            return AssertionResult(grader, False, f"missing required keys: {', '.join(missing)}")
        props = spec.get("properties", {})
        for key, rules in props.items():
            if key not in parsed or not isinstance(rules, dict):
                continue
            val = parsed[key]
            if "type" in rules and not _matches_type(val, rules["type"]):
                return AssertionResult(grader, False, f"key '{key}' failed type {rules['type']}")
            if "enum" in rules and not any(_strict_equals(val, cand) for cand in rules["enum"]):
                return AssertionResult(grader, False, f"key '{key}' value {val!r} not in {rules['enum']!r}")
            if "min" in rules:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return AssertionResult(grader, False, f"key '{key}' expected numeric value for min")
                if val < rules["min"]:
                    return AssertionResult(grader, False, f"key '{key}' value {val} < min {rules['min']}")
            if "max" in rules:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return AssertionResult(grader, False, f"key '{key}' expected numeric value for max")
                if val > rules["max"]:
                    return AssertionResult(grader, False, f"key '{key}' value {val} > max {rules['max']}")
            if "min_length" in rules and isinstance(val, (str, list)) and len(val) < int(rules["min_length"]):
                return AssertionResult(grader, False, f"key '{key}' length {len(val)} < {rules['min_length']}")
            if "max_length" in rules and isinstance(val, (str, list)) and len(val) > int(rules["max_length"]):
                return AssertionResult(grader, False, f"key '{key}' length {len(val)} > {rules['max_length']}")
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

        hit_forbidden = [n for n in called_names if n in forbidden]
        if hit_forbidden:
            return AssertionResult(grader, False, f"forbidden tool(s) called: {', '.join(hit_forbidden)}")

        if ordered:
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
        return AssertionResult(grader, True, f"tool trajectory valid ({len(called_names)} calls)")

    if grader == "max_latency_ms":
        limit = float(spec.get("limit", 0))
        ok = response.latency_ms <= limit
        return AssertionResult(
            grader,
            ok,
            f"{response.latency_ms:.1f}ms <= {limit:.1f}ms" if ok else f"{response.latency_ms:.1f}ms exceeded {limit:.1f}ms",
        )

    if grader == "max_tokens":
        limit = int(spec.get("limit", 0))
        total = response.prompt_tokens + response.completion_tokens
        ok = total <= limit
        return AssertionResult(
            grader,
            ok,
            f"{total} tokens <= {limit}" if ok else f"{total} tokens exceeded {limit}",
        )

    if grader == "max_cost_usd":
        limit = float(spec.get("limit", 0.0))
        ok = response.cost_usd <= limit
        return AssertionResult(
            grader,
            ok,
            f"${response.cost_usd:.6f} <= ${limit:.6f}" if ok else f"${response.cost_usd:.6f} exceeded ${limit:.6f}",
        )

    if grader == "llm_judge":
        return _grade_llm_judge(spec, response, judge_provider, case)

    return AssertionResult(grader or "unknown", False, f"unsupported grader type: {grader!r}")
