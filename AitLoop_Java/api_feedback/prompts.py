"""Prompts and response parsing for TF-IDF H1/H2 diagnosis and repair."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from typing import Any, Dict, Iterable, Mapping, Set, Tuple

def _repair_json_object(text: str) -> Tuple[Dict[str, Any], str]:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            return {}, "response does not contain a JSON object"
        try:
            parsed = json.loads(value[start : end + 1])
        except json.JSONDecodeError as exc:
            return {}, f"invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return {}, "response JSON is not an object"
    return parsed, ""


def _decode_revised_code_from_broken_json(text: str) -> str:
    match = re.search(r'"revised_code"\s*:\s*"((?:\\.|[^"\\])*)"', str(text or ""), re.S)
    if not match:
        return ""
    try:
        return json.loads('"' + match.group(1) + '"')
    except json.JSONDecodeError:
        return ""


def _extract_target_function(code: str, expected_name: str) -> Tuple[str, str]:
    value = str(code or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:python|py)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    candidates = [value, textwrap.dedent(value).strip()]
    last_error = ""
    for candidate in candidates:
        try:
            tree = ast.parse(candidate)
        except SyntaxError as exc:
            last_error = str(exc).splitlines()[0]
            continue
        matches = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (not expected_name or node.name == expected_name)
        ]
        if len(matches) != 1:
            last_error = f"expected one function named {expected_name}, found {len(matches)}"
            continue
        node = matches[0]
        lines = candidate.splitlines()
        decorator_lines = [int(item.lineno) for item in node.decorator_list]
        start = min([int(node.lineno), *decorator_lines]) - 1
        extracted = textwrap.dedent("\n".join(lines[start:int(node.end_lineno)])).strip()
        try:
            parsed = ast.parse(extracted)
        except SyntaxError as exc:
            last_error = str(exc).splitlines()[0]
            continue
        functions = [item for item in parsed.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(functions) == 1 and (not expected_name or functions[0].name == expected_name):
            return extracted, ""
        last_error = "extracted target is not one top-level function"
    return "", f"revised_code is invalid Python: {last_error or 'unknown syntax error'}"


def parse_repair_response(text: str, expected_name: str) -> Tuple[Dict[str, Any], str]:
    parsed, error = _repair_json_object(text)
    if error:
        code = _decode_revised_code_from_broken_json(text)
        if not code:
            fenced = re.search(r"```(?:python|py)?\s*(.*?)```", str(text or ""), re.S)
            code = fenced.group(1) if fenced else ""
        if not code:
            return {}, error
        parsed = {"revised_code": code, "implemented_groups": [], "used_api_ids": [], "changes": []}
    code = parsed.get("revised_code", "")
    if not isinstance(code, str) or not code.strip():
        return {}, "revised_code must be a non-empty string"
    extracted, error = _extract_target_function(code, expected_name)
    if error:
        return {}, error
    parsed["revised_code"] = extracted
    for field in ("implemented_groups", "used_api_ids", "changes"):
        value = parsed.get(field, [])
        parsed[field] = [str(item) for item in value] if isinstance(value, list) else []
    return parsed, ""


EVIDENCE_DIAGNOSIS_SYSTEM_PROMPT = (
    "Diagnose a Python function that is already known to fail its tests, using the supplied H1 TF-IDF "
    "semantic API candidates and H2 API evidence. Apply a moderately permissive but evidence-grounded "
    "policy. For H1, keep a candidate when it plausibly covers all or part of a concrete responsibility "
    "implemented by the generated code, or when the generated code appears to copy the wrong existing "
    "algorithm. Exact behavioral equivalence is not required. Reject candidates supported only by a "
    "shared topic, a similar name, generic control flow, or a few common statements. For H2, propose a "
    "repair when a definition or usage example supports a concrete parameter, return-value, state, "
    "exception, ordering, or boundary concern. Do not invent facts or unreferenced APIs. Map every "
    "actionable issue to exact original-code lines, existing evidence references, and concrete repair "
    "suggestions. Return one JSON object and no Markdown."
)

DIAGNOSIS_FORMAT_RETRY_SYSTEM_PROMPT = (
    "Reformat the prior diagnosis as the required JSON object without changing its meaning. "
    "Return JSON only."
)

DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT = (
    "Repair the original generated Python function using only the diagnosis-selected H1/H2 evidence "
    "and suggestions. Implement the coherent, mutually compatible suggestions that best address the "
    "diagnosed behavior; do not mechanically combine conflicting suggestions. You may adapt arguments "
    "and preserve necessary surrounding logic. Do not use unselected APIs or invent APIs or behavior. "
    "Return the complete target function in one JSON object and no Markdown."
)

REPAIR_FORMAT_RETRY_SYSTEM_PROMPT = (
    "Reformat the prior repair response as the required JSON object without changing its code. "
    "Return JSON only."
)

EVIDENCE_FIRST_REPAIR_SYSTEM_PROMPT = DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT


def _json_object(text: str) -> Tuple[Dict[str, Any], str]:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            return {}, "response does not contain a JSON object"
        try:
            parsed = json.loads(value[start:end + 1])
        except json.JSONDecodeError as exc:
            return {}, f"invalid JSON: {exc}"
    return (parsed, "") if isinstance(parsed, dict) else ({}, "response JSON is not an object")


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _safe_target(target: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "name", "signature", "parameters", "required_parameters", "file_path", "module",
        "class", "parents", "decorators", "kind", "docstring", "repo", "version",
    )
    return {key: target.get(key) for key in keys if target.get(key) not in (None, "", [])}


def collect_evidence_refs(*sources: Any) -> Set[str]:
    refs: Set[str] = set()

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, str(child_key))
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, key)
        elif isinstance(value, (str, int)) and (
            key in {
                "api_id", "clone_id", "block_id", "call_id", "evidence_id", "generated_evidence_id",
                "definition_evidence_id", "caller_api_id", "target_api_id",
            }
            or key.endswith("_evidence_id")
            or key in {"api_ids", "candidate_api_ids", "evidence_refs"}
        ):
            if str(value).strip():
                refs.add(str(value).strip())

    for source in sources:
        visit(source)
    return refs


def _diagnosis_h1_view(h1_evidence: Mapping[str, Any]) -> Dict[str, Any]:
    """Hide lower-ranked source bodies while preserving compact candidate cards."""
    result = {
        str(key): value
        for key, value in h1_evidence.items()
        if key != "candidate_pool"
    }
    candidates = []
    for candidate in h1_evidence.get("candidate_pool", []) or []:
        if not isinstance(candidate, Mapping):
            continue
        card = dict(candidate)
        source = str(card.pop("source", "") or "")
        if bool(card.get("include_source_in_diagnosis")):
            lines = source.splitlines()
            kept = lines[:60]
            if len(lines) > len(kept):
                kept.append(f"# ... {len(lines) - len(kept)} more lines")
            card["source_excerpt"] = "\n".join(kept)
        candidates.append(card)
    result["candidate_pool"] = candidates
    return result


def build_evidence_diagnosis_prompt(
    original_code: str,
    target: Mapping[str, Any],
    h1_evidence: Mapping[str, Any],
    h2_evidence: Mapping[str, Any],
) -> str:
    return (
        "Use a moderately permissive H1/H2 diagnosis policy for this pretested failing function. For H1, "
        "a candidate is actionable when it has concrete functional overlap with an original-code span and "
        "supports a specific reuse or correction suggestion; exact equivalence is not required. Exclude "
        "candidates that are merely in the same domain or share generic syntax. For H2, require a concrete "
        "possible mismatch supported by a definition or usage example. Choose `repair` when at least one "
        "actionable issue remains after this screening. Choose `retain` when all candidates are clearly "
        "irrelevant or no actionable H2 concern exists.\n\n"
        "For H1 use one relation per issue: `full_reimplementation`, `partial_reimplementation`, "
        "`wrong_algorithm_clone`, `plausible_reimplementation`, or `irrelevant`. The first four may support "
        "repair; `irrelevant` may not.\n\n"
        "Output schema:\n"
        '{"decision":"repair|retain","patterns":["H1","H2"],"issues":['
        '{"issue_id":"I1","pattern":"H1|H2","code_span":{"start_line":1,"end_line":2},'
        '"relation":"full_reimplementation|partial_reimplementation|wrong_algorithm_clone|'
        'plausible_reimplementation|irrelevant",'
        '"diagnosis":"...","useful_evidence_refs":["B1","A1"],"api_ids":["A1"],'
        '"repair_suggestions":["..."]}],"summary":"..."}\n\n'
        "=== Target Information ===\n"
        f"{json.dumps(_safe_target(target), ensure_ascii=False, indent=2)}\n\n"
        "=== Original Generated Code ===\n"
        f"{original_code}\n\n"
        "=== H1 TF-IDF Semantic API Candidates ===\n"
        f"{json.dumps(_diagnosis_h1_view(h1_evidence), ensure_ascii=False, indent=2)}\n\n"
        "=== H2 API Definitions And Non-Target Usage Examples ===\n"
        f"{json.dumps(dict(h2_evidence), ensure_ascii=False, indent=2)}"
    )


def build_diagnosis_format_retry_prompt(response: str, error: str) -> str:
    return (
        f"Structural error: {error}\n"
        "Required schema:\n"
        '{"decision":"repair|retain","patterns":["H1","H2"],"issues":['
        '{"issue_id":"I1","pattern":"H1|H2","relation":"full_reimplementation|'
        'partial_reimplementation|wrong_algorithm_clone|plausible_reimplementation|irrelevant",'
        '"code_span":{"start_line":1,"end_line":2},"diagnosis":"...",'
        '"useful_evidence_refs":["H1A1"],"api_ids":["A1"],'
        '"repair_suggestions":["..."]}],"summary":"..."}\n\n'
        "=== Prior Diagnosis ===\n"
        f"{response}"
    )


def parse_diagnosis_response(
    text: str,
    original_code: str,
    allowed_evidence_refs: Iterable[str] = (),
) -> Tuple[Dict[str, Any], str]:
    allowed_refs = {str(value) for value in allowed_evidence_refs if str(value)}
    parsed, error = _json_object(text)
    if error:
        return {}, error
    decision = str(parsed.get("decision", "") or "")
    if decision not in {"repair", "retain"}:
        return {}, f"invalid diagnosis decision: {decision}"
    raw_issues = parsed.get("issues", [])
    if not isinstance(raw_issues, list):
        return {}, "issues must be a list"
    lines = str(original_code or "").splitlines()
    issues = []
    h1_relations = {
        "full_reimplementation",
        "partial_reimplementation",
        "wrong_algorithm_clone",
        "plausible_reimplementation",
        "irrelevant",
    }
    for index, raw in enumerate(raw_issues, 1):
        if not isinstance(raw, Mapping):
            return {}, f"issue {index} is not an object"
        span = raw.get("code_span", {})
        try:
            start = int(span.get("start_line"))
            end = int(span.get("end_line"))
        except (AttributeError, TypeError, ValueError):
            return {}, f"issue {index} has invalid code span"
        if start < 1 or end < start or end > len(lines):
            return {}, f"issue {index} has out-of-range code span"
        pattern = str(raw.get("pattern", "") or "")
        if pattern not in {"H1", "H2"}:
            return {}, f"issue {index} has invalid pattern: {pattern!r}"
        relation = str(raw.get("relation", "") or "")
        if pattern == "H1" and relation not in h1_relations:
            return {}, f"issue {index} has invalid H1 relation: {relation!r}"
        evidence_refs = _string_list(raw.get("useful_evidence_refs", []))
        api_ids = _string_list(raw.get("api_ids", []))
        unknown_refs = sorted((set(evidence_refs) | set(api_ids)) - allowed_refs)
        if unknown_refs:
            return {}, f"issue {index} has unknown evidence ref: {', '.join(unknown_refs)}"
        suggestions = _string_list(raw.get("repair_suggestions", raw.get("repair_suggestion", [])))
        issues.append({
            **dict(raw),
            "issue_id": str(raw.get("issue_id", "") or f"I{index}"),
            "pattern": pattern,
            "relation": relation,
            "code_span": {"start_line": start, "end_line": end},
            "code": "\n".join(lines[start - 1:end]),
            "diagnosis": str(raw.get("diagnosis", "") or ""),
            "useful_evidence_refs": evidence_refs,
            "api_ids": api_ids,
            "repair_suggestions": suggestions,
        })
    actionable = [
        issue for issue in issues
        if issue.get("pattern") == "H2" or issue.get("relation") != "irrelevant"
    ]
    if decision == "repair":
        if not actionable:
            return {}, "repair diagnosis requires at least one actionable issue"
        for issue in actionable:
            if not issue.get("useful_evidence_refs") and not issue.get("api_ids"):
                return {}, f"actionable issue {issue.get('issue_id')} has no evidence reference"
            if not issue.get("repair_suggestions"):
                return {}, f"actionable issue {issue.get('issue_id')} has no repair suggestion"
    patterns = [
        pattern for pattern in ("H1", "H2")
        if any(issue.get("pattern") == pattern for issue in issues)
    ]
    parsed.update({
        "decision": decision,
        "patterns": patterns,
        "issues": issues,
        "summary": str(parsed.get("summary", "") or ""),
    })
    return parsed, ""


def _direct_refs(record: Mapping[str, Any]) -> Set[str]:
    refs: Set[str] = set()
    for key, value in record.items():
        if key in {
            "api_id", "clone_id", "block_id", "call_id", "evidence_id", "generated_evidence_id",
            "definition_evidence_id", "caller_api_id", "target_api_id",
        } or key.endswith("_evidence_id"):
            if isinstance(value, (str, int)) and str(value):
                refs.add(str(value))
        elif key in {"api_ids", "candidate_api_ids", "evidence_refs"} and isinstance(value, list):
            refs.update(str(item) for item in value if str(item))
    return refs


def _matching_records(value: Any, refs: Set[str]) -> list[Dict[str, Any]]:
    matches: list[Dict[str, Any]] = []
    seen: Set[str] = set()

    def project(item: Any, *, keep_root: bool = False) -> Any:
        if isinstance(item, Mapping):
            direct = _direct_refs(item)
            if direct and not keep_root and not (direct & refs):
                return None
            result: Dict[str, Any] = {}
            for key, child in item.items():
                if key in {"api_ids", "candidate_api_ids", "evidence_refs"} and isinstance(child, list):
                    result[str(key)] = [str(entry) for entry in child if str(entry) in refs]
                    continue
                projected = project(child)
                if projected is not None:
                    result[str(key)] = projected
            return result
        if isinstance(item, (list, tuple)):
            return [projected for child in item if (projected := project(child)) is not None]
        return item

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            if _direct_refs(item) & refs:
                record = project(item, keep_root=True)
                marker = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
                if marker not in seen:
                    seen.add(marker)
                    matches.append(record)
                return
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return matches


def select_useful_evidence(
    diagnosis: Mapping[str, Any],
    h1_evidence: Mapping[str, Any],
    h2_evidence: Mapping[str, Any],
) -> Dict[str, Any]:
    refs = {
        str(value)
        for issue in diagnosis.get("issues", []) or []
        if isinstance(issue, Mapping)
        for field in ("useful_evidence_refs", "api_ids")
        for value in issue.get(field, []) or []
        if str(value)
    }
    return {
        "useful_refs": sorted(refs),
        "h1_records": _matching_records(h1_evidence, refs),
        "h2_records": _matching_records(h2_evidence, refs),
    }


def build_diagnosis_guided_repair_prompt(
    original_code: str,
    target: Mapping[str, Any],
    diagnosis: Mapping[str, Any],
    useful_evidence: Mapping[str, Any],
) -> str:
    return (
        "Repair the original generated function using the diagnosis-selected H1/H2 evidence and repair "
        "suggestions. Implement the coherent, mutually compatible suggestions that best address the "
        "diagnosed behavior. Do not mechanically apply conflicting suggestions and do not use APIs that "
        "were not selected by the diagnosis.\n\n"
        "Output schema:\n"
        '{"revised_code":"complete target function","implemented_issue_ids":["I1"],'
        '"used_evidence_refs":["A1"],"changes":["..."]}\n\n'
        "=== Target Information ===\n"
        f"{json.dumps(_safe_target(target), ensure_ascii=False, indent=2)}\n\n"
        "=== Original Generated Code ===\n"
        f"{original_code}\n\n"
        "=== Diagnosis And Repair Suggestions ===\n"
        f"{json.dumps(dict(diagnosis), ensure_ascii=False, indent=2)}\n\n"
        "=== Useful Evidence ===\n"
        f"{json.dumps(dict(useful_evidence), ensure_ascii=False, indent=2)}"
    )


def build_repair_format_retry_prompt(response: str, error: str, expected_name: str) -> str:
    return (
        f"Target function name: {expected_name}\nStructural error: {error}\n"
        "Required schema:\n"
        '{"revised_code":"complete target function","implemented_issue_ids":[],'
        '"used_evidence_refs":[],"changes":[]}\n\n'
        "=== Prior Repair Response ===\n"
        f"{response}"
    )


def parse_diagnosis_guided_repair_response(
    text: str,
    expected_name: str,
    original_code: str,
    diagnosis: Mapping[str, Any],
    useful_evidence_refs: Iterable[str],
) -> Tuple[Dict[str, Any], str]:
    del original_code
    parsed, error = parse_repair_response(text, expected_name)
    if error:
        return {}, error
    parsed["implemented_issue_ids"] = _string_list(parsed.get("implemented_issue_ids", []))
    parsed["used_evidence_refs"] = _string_list(parsed.get("used_evidence_refs", []))
    parsed["changes"] = _string_list(parsed.get("changes", []))
    allowed_issue_ids = {
        str(issue.get("issue_id", "") or "")
        for issue in diagnosis.get("issues", []) or []
        if isinstance(issue, Mapping) and str(issue.get("issue_id", "") or "")
    }
    unknown_issues = sorted(set(parsed["implemented_issue_ids"]) - allowed_issue_ids)
    if unknown_issues:
        return {}, f"unknown implemented issue: {', '.join(unknown_issues)}"
    allowed_refs = {str(value) for value in useful_evidence_refs if str(value)}
    unknown_refs = sorted(set(parsed["used_evidence_refs"]) - allowed_refs)
    if unknown_refs:
        return {}, f"unknown used evidence ref: {', '.join(unknown_refs)}"
    if diagnosis.get("decision") == "repair":
        if not parsed["implemented_issue_ids"]:
            return {}, "repair response has no implemented issue id"
        if not parsed["used_evidence_refs"]:
            return {}, "repair response has no used evidence ref"
    return parsed, ""


__all__ = [
    "DIAGNOSIS_FORMAT_RETRY_SYSTEM_PROMPT",
    "DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT",
    "EVIDENCE_DIAGNOSIS_SYSTEM_PROMPT",
    "EVIDENCE_FIRST_REPAIR_SYSTEM_PROMPT",
    "REPAIR_FORMAT_RETRY_SYSTEM_PROMPT",
    "build_diagnosis_format_retry_prompt",
    "build_diagnosis_guided_repair_prompt",
    "build_evidence_diagnosis_prompt",
    "build_repair_format_retry_prompt",
    "collect_evidence_refs",
    "parse_diagnosis_guided_repair_response",
    "parse_diagnosis_response",
    "select_useful_evidence",
]

DIAGNOSIS_SYSTEM = EVIDENCE_DIAGNOSIS_SYSTEM_PROMPT.replace("Python function", "Java method")
REPAIR_SYSTEM = DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT.replace("Python function", "Java method")
DIAGNOSIS_FORMAT_SYSTEM = DIAGNOSIS_FORMAT_RETRY_SYSTEM_PROMPT
REPAIR_FORMAT_SYSTEM = REPAIR_FORMAT_RETRY_SYSTEM_PROMPT
build_diagnosis_prompt = build_evidence_diagnosis_prompt
build_repair_prompt = build_diagnosis_guided_repair_prompt
parse_diagnosis = parse_diagnosis_response


def parse_repair(text, expected_name, diagnosis, useful_refs, ast):
    value, error = _json_object(text)
    if error:
        return {}, error
    code = value.get("revised_code")
    if not isinstance(code, str) or not code.strip():
        return {}, "missing nonempty revised_code"
    parsed = ast.parse(code)
    if parsed["parse_error"] or not any(method["name"] == expected_name for method in parsed["methods"]):
        return {}, "repair response does not contain the expected Java method"
    for field in ("implemented_issue_ids", "used_evidence_refs", "changes"):
        value[field] = _string_list(value.get(field, []))
    allowed_issues = {item["issue_id"] for item in diagnosis.get("issues", [])}
    if set(value["implemented_issue_ids"]) - allowed_issues:
        return {}, "unknown implemented issue"
    if set(value["used_evidence_refs"]) - set(useful_refs):
        return {}, "unknown used evidence ref"
    if diagnosis.get("decision") == "repair" and (not value["implemented_issue_ids"] or not value["used_evidence_refs"]):
        return {}, "repair requires implemented issue IDs and selected evidence references"
    return value, ""
