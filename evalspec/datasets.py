import csv
import json
import re
from pathlib import Path
from typing import Any

_TEMPLATE_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")


def _render_value(value: Any, row: dict[str, Any]) -> Any:
    if isinstance(value, str):
        def _sub(match: re.Match[str]) -> str:
            key = match.group(1)
            val = row.get(key)
            return "" if val is None else str(val)
        return _TEMPLATE_RE.sub(_sub, value)
    if isinstance(value, list):
        return [_render_value(item, row) for item in value]
    if isinstance(value, dict):
        return {k: _render_value(v, row) for k, v in value.items()}
    return value


def load_dataset_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}:{idx}: JSONL row must be an object")
            rows.append(item)
        return rows
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            return [dict(row) for row in reader]
    raise ValueError(f"unsupported dataset extension '{suffix}' (expected .jsonl or .csv)")


def expand_dataset_cases(
    dataset_path: Path,
    case_template: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = load_dataset_rows(dataset_path)
    cases: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if case_template is not None:
            rendered = _render_value(case_template, row)
            if "id" not in rendered or not str(rendered["id"]).strip():
                rendered["id"] = str(row.get("id") or f"row-{idx}")
            if "mock_response" not in rendered and isinstance(row.get("mock_response"), dict):
                rendered["mock_response"] = row["mock_response"]
            elif "mock_response" not in rendered and row.get("mock_content") is not None:
                rendered["mock_response"] = {"content": str(row["mock_content"])}
            cases.append(rendered)
            continue

        cid = str(row.get("id") or f"row-{idx}")
        prompt = str(row.get("prompt") or "")
        assertions = row.get("assertions")
        if isinstance(assertions, str) and assertions.strip():
            assertions = json.loads(assertions)
        if not assertions:
            assertions = []
            if row.get("expected_exact") is not None and str(row["expected_exact"]) != "":
                assertions.append({"type": "exact", "value": str(row["expected_exact"])})
            if row.get("expected") is not None and str(row["expected"]) != "":
                assertions.append({"type": "contains", "value": str(row["expected"])})
            if row.get("expected_regex") is not None and str(row["expected_regex"]) != "":
                assertions.append({"type": "regex", "pattern": str(row["expected_regex"])})

        tags_raw = row.get("tags", [])
        if isinstance(tags_raw, str):
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
        elif isinstance(tags_raw, list):
            tags = [str(t) for t in tags_raw]
        else:
            tags = []

        mock_resp = row.get("mock_response")
        if isinstance(mock_resp, str) and mock_resp.strip():
            mock_resp = json.loads(mock_resp)
        elif mock_resp is None and row.get("mock_content") is not None:
            mock_resp = {"content": str(row["mock_content"])}

        cases.append(
            {
                "id": cid,
                "prompt": prompt,
                "assertions": assertions,
                "system": row.get("system") or None,
                "tags": tags,
                "mock_response": mock_resp,
                "tools": row.get("tools", []) if isinstance(row.get("tools"), list) else [],
                "mock_tools": row.get("mock_tools", {}) if isinstance(row.get("mock_tools"), dict) else {},
                "max_turns": int(row.get("max_turns") or 1),
            }
        )
    return cases
