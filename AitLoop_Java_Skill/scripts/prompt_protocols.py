#!/usr/bin/env python3
"""Pure prompt and response protocols for Java API-aware completion."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from java_ast import JavaAst
from tfidf_retriever import split_words


def _compact(value: Any, limit: int = 1200) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _identity(candidate: Mapping[str, Any]) -> str:
    return str(candidate.get("api_id") or "|".join(
        str(candidate.get(key, "")) for key in ("package", "owner_class", "qualified_name", "signature")
    ))


def unique_candidates(candidates: Sequence[Mapping[str, Any]], limit: int = 50) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        identity = _identity(candidate)
        if identity and identity not in seen:
            seen.add(identity)
            result.append(dict(candidate))
        if len(result) >= limit:
            break
    return result


def shuffled_rerank_candidates(task_id: str, candidates: Sequence[Mapping[str, Any]], limit: int = 30):
    rows = unique_candidates(candidates, limit=limit)
    seed = int(hashlib.sha256(task_id.encode()).hexdigest()[:16], 16)
    random.Random(seed).shuffle(rows)
    return [{**row, "candidate_number": f"C{index}"} for index, row in enumerate(rows, 1)]


def build_rerank_prompt(task: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> tuple[str, list[str]]:
    task_id = str(task.get("task_id", "java-task"))
    displayed = shuffled_rerank_candidates(task_id, candidates)
    target = (task.get("target_symbols") or [{}])[0]
    payload = [
        {
            "candidate_number": row["candidate_number"],
            "api_type": row.get("api_type", ""),
            "signature": row.get("signature", ""),
            "docstring": _compact(row.get("docstring", ""), 700),
            "owner_class": row.get("owner_class", ""),
            "package": row.get("package", ""),
            "usage_frequency": row.get("usage_frequency", 0),
            "source_head": _compact(row.get("source", ""), 180),
        }
        for row in displayed
    ]
    prompt = f"""Independently rank Java repository APIs by the probability that the target method should directly call them.

Target signature: {target.get('signature', '')}
Behavior: {(task.get('task') or {}).get('summary', '')}
Constraints: {json.dumps(task.get('constraints', []), ensure_ascii=False)}

Check receiver/class compatibility, arguments, return shape, state changes, exceptions, and package context. Semantic similarity alone is insufficient. The candidate numbers are deterministically shuffled and do not reveal CodeSage rank.

Candidates:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return JSON only: {{"selected": ["C1", "C2"]}}. Return every displayed candidate exactly once in final best-first order.
"""
    return prompt, [row["candidate_number"] for row in displayed]


def parse_rerank_response(
    text: str,
    display_ids: Sequence[str],
    displayed_candidates: Sequence[Mapping[str, Any]],
    raw_candidates: Sequence[Mapping[str, Any]],
    limit: int = 30,
) -> dict[str, Any]:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        payload = json.loads(clean)
        selected = payload.get("selected", []) if isinstance(payload, dict) else []
    except json.JSONDecodeError:
        selected = []
    allowed = set(display_ids)
    selected = [value for value in selected if isinstance(value, str) and value in allowed]
    ordered_numbers = list(dict.fromkeys(selected))[:limit]
    by_number = {str(row.get("candidate_number")): dict(row) for row in displayed_candidates}
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number in ordered_numbers:
        row = by_number.get(number)
        if row and _identity(row) not in seen:
            seen.add(_identity(row))
            result.append(row)
    for row in unique_candidates(raw_candidates):
        if _identity(row) not in seen:
            seen.add(_identity(row))
            result.append(row)
    return {"parsed": bool(ordered_numbers), "selected_numbers": ordered_numbers, "candidates": result}


def format_recommended_apis(candidates: Sequence[Mapping[str, Any]], limit: int = 15) -> str:
    rows = []
    for index, candidate in enumerate(unique_candidates(candidates, limit=limit), 1):
        rows.append(
            {
                "rank": index,
                "api_id": candidate.get("api_id", ""),
                "api_type": candidate.get("api_type", ""),
                "signature": candidate.get("signature", ""),
                "owner_class": candidate.get("owner_class", ""),
                "package": candidate.get("package", ""),
                "usage_frequency": candidate.get("usage_frequency", 0),
                "docstring": _compact(candidate.get("docstring", ""), 800),
            }
        )
    return json.dumps(rows, ensure_ascii=False, indent=2)


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    denominator = math.sqrt(sum(value * value for value in left.values()) * sum(value * value for value in right.values()))
    return dot / denominator if denominator else 0.0


def build_similar_method_context(
    database: Path,
    signature: str,
    description: str,
    recommended_ids: Sequence[str],
    *,
    limit: int = 4,
    per_method_chars: int = 2600,
    total_chars: int = 8000,
) -> str:
    if not database.is_file() or not recommended_ids or limit <= 0:
        return ""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    wanted = set(recommended_ids)
    query = Counter(split_words(signature + "\n" + description))
    ranked: list[tuple[float, dict[str, Any], set[str]]] = []
    try:
        for row in connection.execute(
            "SELECT api_id,qualified_name,signature,docstring,source,path FROM apis WHERE api_type IN ('method','constructor')"
        ):
            item = dict(row)
            if " ".join(item["signature"].split()) == " ".join(signature.split()):
                continue
            called = {value[0] for value in connection.execute(
                "SELECT callee_api_id FROM call_edges WHERE caller_api_id=?", (item["api_id"],)
            )}
            score = _cosine(query, Counter(split_words(item["signature"] + "\n" + item["docstring"])))
            ranked.append((score, item, called))
    finally:
        connection.close()
    sections: list[str] = []
    used = 0
    for score, item, called in sorted(ranked, key=lambda value: (-value[0], value[1]["api_id"]))[:30]:
        if not (called & wanted):
            continue
        source = str(item["source"])[:per_method_chars]
        section = f"// {item['path']} :: {item['qualified_name']} (similarity={score:.3f})\n{source}"
        remaining = total_chars - used
        if remaining <= 0:
            break
        sections.append(section[:remaining])
        used += len(sections[-1])
        if len(sections) >= limit:
            break
    return "\n\n".join(sections)


def validate_generated_method(code: str, target: Mapping[str, Any], ast: JavaAst | None = None) -> tuple[bool, str, str]:
    clean = re.sub(r"^```(?:java)?\s*|\s*```$", "", code.strip(), flags=re.I)
    parsed = (ast or JavaAst()).parse(clean, mode="snippet")
    if parsed.get("parse_error"):
        return False, f"parse_error: {parsed['parse_error']}", clean
    methods = [
        item for item in parsed.get("apis", [])
        if item.get("api_type") in {"method", "constructor"}
        and str(item.get("owner_class", "")).endswith("__SkillSnippet")
    ]
    if len(methods) != 1:
        return False, f"expected one complete method, found {len(methods)}", clean
    expected = str(target.get("method") or target.get("name") or "").strip()
    if not expected:
        head = str(target.get("signature", "")).split("(", 1)[0].strip()
        expected = head.split()[-1] if head else ""
    if expected and methods[0].get("name") != expected:
        return False, f"method name changed: {methods[0].get('name')}", clean
    return True, "", clean


def build_generation_prompt(
    task: Mapping[str, Any],
    target_context: str,
    candidates: Sequence[Mapping[str, Any]],
    similar_context: str = "",
) -> str:
    target = (task.get("target_symbols") or [{}])[0]
    return f"""Implement the Java target method.

Target signature: {target.get('signature', '')}
Behavior: {(task.get('task') or {}).get('summary', '')}
Constraints: {json.dumps(task.get('constraints', []), ensure_ascii=False)}

<TARGET_JAVA_FILE>
{target_context}
</TARGET_JAVA_FILE>

Recommended repository APIs (metadata only; no implementation source):
{format_recommended_apis(candidates)}

Related repository implementations, when available:
<SIMILAR_METHODS>
{similar_context}
</SIMILAR_METHODS>

Return only one complete directly replaceable Java method. Preserve its name and public contract. Do not output Markdown or explanations. Do not invent imports, fields, classes, methods, overloads, or dependencies. Use a recommended API only when receiver, arguments, return value, state, exception behavior, and semantics match.
"""


def build_compile_feedback_prompt(
    code: str,
    compile_result: Mapping[str, Any],
    target: Mapping[str, Any],
    target_context: str,
) -> str:
    diagnostics = {
        "status": compile_result.get("status", "compile_error"),
        "returncode": compile_result.get("returncode"),
        "stdout": compile_result.get("stdout", ""),
        "stderr": compile_result.get("stderr", ""),
    }
    return f"""Repair the Java method using the real native-build diagnostics below.

Target: {json.dumps(target, ensure_ascii=False)}
Current candidate:
<CANDIDATE>
{code}
</CANDIDATE>

Complete target-file context with the original body omitted:
<TARGET_JAVA_FILE>
{target_context}
</TARGET_JAVA_FILE>

Compiler diagnostics:
{json.dumps(diagnostics, ensure_ascii=False, indent=2)}

Return only one complete Java method with the same public contract. You may change implementation, control flow, algorithm, and API choices as needed. Do not modify other files or infer test expectations from these compiler diagnostics.
"""


def collect_evidence_refs(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"evidence_id", "useful_evidence_refs", "evidence_refs"}:
                refs.update(collect_evidence_refs(item))
            else:
                refs.update(collect_evidence_refs(item))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            refs.update(collect_evidence_refs(item))
    elif isinstance(value, str) and re.fullmatch(r"H[12][A-Z]\d+", value):
        refs.add(value)
    return refs


def build_api_diagnosis_prompt(
    code: str,
    target: Mapping[str, Any],
    h1: Mapping[str, Any],
    h2: Mapping[str, Any],
) -> str:
    h1_visible = {**h1, "candidate_pool": h1.get("diagnosis_candidates", [])}
    return f"""Diagnose repository-API misuse or missed reuse in this Java candidate. This is a fresh request.

Target: {json.dumps(target, ensure_ascii=False, indent=2)}
Candidate with 1-based lines:
{chr(10).join(f'{index}: {line}' for index, line in enumerate(code.splitlines(), 1))}

H1 TF-IDF hypotheses (similarity is not equivalence):
{json.dumps(h1_visible, ensure_ascii=False, indent=2)}

H2 parsed calls, definitions, and non-target usages:
{json.dumps(h2, ensure_ascii=False, indent=2)}

Verify semantics, receiver, arguments, returns, state, side effects, exceptions, and boundaries. Retain the code when evidence is not concrete. Return JSON only:
{{"decision":"repair|retain","patterns":["H1","H2"],"issues":[{{"issue_id":"I1","pattern":"H1|H2","code_span":{{"start_line":1,"end_line":1}},"relation":"...","useful_evidence_refs":["H1A1","H2D1"],"api_ids":["..."],"repair_suggestions":["..."]}}]}}
"""


def select_diagnosed_evidence(
    diagnosis: Mapping[str, Any],
    h1: Mapping[str, Any],
    h2: Mapping[str, Any],
) -> dict[str, Any]:
    wanted = collect_evidence_refs(diagnosis)
    selected: list[dict[str, Any]] = []
    for group in (
        h1.get("candidate_pool", []),
        h2.get("calls", []),
        h2.get("definitions", []),
        h2.get("usages", []),
    ):
        for item in group:
            if isinstance(item, Mapping) and item.get("evidence_id") in wanted:
                selected.append(dict(item))
    return {"requested_refs": sorted(wanted), "records": selected}


def build_api_repair_prompt(
    code: str,
    target: Mapping[str, Any],
    diagnosis: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> str:
    return f"""Repair only the diagnosed Java API issues. This is a new request and has no hidden diagnosis context.

Target: {json.dumps(target, ensure_ascii=False, indent=2)}
Original candidate:
<CANDIDATE>
{code}
</CANDIDATE>

Structured diagnosis:
{json.dumps(diagnosis, ensure_ascii=False, indent=2)}

Evidence explicitly selected by the diagnosis:
{json.dumps(evidence, ensure_ascii=False, indent=2)}

Return only one complete directly replaceable Java method with the same public contract. Change only diagnosed behavior. Do not invent APIs, imports, fields, classes, overloads, or dependencies, and do not force API use when the evidence does not support it.
"""


__all__ = [
    "build_api_diagnosis_prompt",
    "build_api_repair_prompt",
    "build_compile_feedback_prompt",
    "build_generation_prompt",
    "build_similar_method_context",
    "build_rerank_prompt",
    "collect_evidence_refs",
    "format_recommended_apis",
    "parse_rerank_response",
    "select_diagnosed_evidence",
    "shuffled_rerank_candidates",
    "validate_generated_method",
]
