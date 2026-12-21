import json
import re
from typing import Any

from .models import AssertionResult, ProviderResponse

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


def grade_assertion(spec: dict[str, Any], response: ProviderResponse) -> AssertionResult:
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
        ok = re.search(pattern, text, flags) is not None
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
            if key not in parsed:
                continue
            val = parsed[key]
            if "type" in rules and not _matches_type(val, rules["type"]):
                return AssertionResult(grader, False, f"key '{key}' failed type {rules['type']}")
            if "enum" in rules and val not in rules["enum"]:
                return AssertionResult(grader, False, f"key '{key}' value {val!r} not in {rules['enum']!r}")
            if "min" in rules and isinstance(val, (int, float)) and val < rules["min"]:
                return AssertionResult(grader, False, f"key '{key}' value {val} < min {rules['min']}")
            if "max" in rules and isinstance(val, (int, float)) and val > rules["max"]:
                return AssertionResult(grader, False, f"key '{key}' value {val} > max {rules['max']}")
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
            eq = value == spec["equals"]
            return AssertionResult(
                grader,
                eq,
                f"{path} == {spec['equals']!r}" if eq else f"{path} expected {spec['equals']!r}, got {value!r}",
            )
        if "contains" in spec:
            target = spec["contains"]
            has = (
                (str(target).lower() in value.lower())
                if isinstance(value, str)
                else (isinstance(value, list) and target in value)
            )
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
                all(tc.arguments.get(k) == v for k, v in expected_args.items())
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

    return AssertionResult(grader or "unknown", False, f"unsupported grader type: {grader!r}")
