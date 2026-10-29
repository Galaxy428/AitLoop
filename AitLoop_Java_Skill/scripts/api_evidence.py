#!/usr/bin/env python3
"""Build Java H2 evidence from candidate calls, API definitions, and indexed usages."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from java_ast import JavaAst


def _simple(value: str) -> str:
    value = re.sub(r"<.*>", "", str(value or "")).replace("[]", "").replace("...", "").strip()
    return value.rsplit(".", 1)[-1]


def extract_generated_calls(code: str, ast: JavaAst | None = None) -> dict[str, Any]:
    parsed = (ast or JavaAst()).parse(code, mode="snippet")
    if parsed.get("parse_error"):
        return {"parse_error": parsed["parse_error"], "calls": []}
    calls: list[dict[str, Any]] = []
    for api in parsed.get("apis", []):
        if api.get("api_type") in {"method", "constructor"} and api.get("owner_class", "").endswith("__SkillSnippet"):
            calls.extend(api.get("calls", []))
    return {"parse_error": "", "calls": calls}


def _target_identity(target: Mapping[str, Any]) -> tuple[str, str, set[str]]:
    path = str(target.get("path") or target.get("file_path") or "").replace("\\", "/")
    name = str(target.get("qualified_name") or target.get("name") or target.get("method") or "")
    ids = {str(target.get("api_id", "")), *(str(value) for value in target.get("api_ids", []))}
    return path, name, {value for value in ids if value}


def _rank_definition(row: Mapping[str, Any], call: Mapping[str, Any], target: Mapping[str, Any]) -> tuple[int, str]:
    score = 0
    owner = _simple(str(row.get("owner_class", "")))
    receiver_type = _simple(str(call.get("receiver_type") or call.get("receiver") or ""))
    if receiver_type and owner == receiver_type:
        score += 8
    if call.get("receiver") in {"", "this", "super"} and str(row.get("owner_class", "")) == str(target.get("owner_class") or target.get("class") or ""):
        score += 6
    if str(row.get("package", "")) == str(target.get("package", "")):
        score += 3
    if bool(call.get("constructor")) == (row.get("api_type") == "constructor"):
        score += 2
    return -score, str(row.get("api_id", ""))


def build_h2_evidence(
    code: str,
    database: Path,
    target: Mapping[str, Any],
    *,
    ast: JavaAst | None = None,
    max_calls: int = 24,
    max_definitions: int = 5,
    max_examples: int = 3,
) -> dict[str, Any]:
    if not database.is_file():
        raise FileNotFoundError(f"Java API database missing: {database}")
    extracted = extract_generated_calls(code, ast=ast)
    if extracted["parse_error"]:
        return {"strategy": "call-definition-usage", **extracted, "definitions": [], "usages": []}
    calls = extracted["calls"][:max_calls]
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    target_path, target_name, target_ids = _target_identity(target)
    definitions: list[dict[str, Any]] = []
    seen: set[str] = set()
    columns = "api_id,path,package,qualified_name,name,api_type,signature,docstring,source,owner_class,arity,usage_frequency"
    try:
        for call_index, call in enumerate(calls, 1):
            rows = [dict(row) for row in connection.execute(
                f"SELECT {columns} FROM apis WHERE name=? AND arity=? AND api_type=?",
                (
                    call.get("name", ""),
                    int(call.get("argument_count", 0)),
                    "constructor" if call.get("constructor") else "method",
                ),
            )]
            rows = [
                row for row in rows
                if row["api_id"] not in target_ids
                and not (row["path"] == target_path and row["qualified_name"] == target_name)
            ]
            for row in sorted(rows, key=lambda value: _rank_definition(value, call, target)):
                if row["api_id"] in seen:
                    continue
                seen.add(row["api_id"])
                item = dict(row)
                item["evidence_id"] = f"H2D{len(definitions) + 1}"
                item["call_ref"] = f"H2Q{call_index}"
                item["call_expression"] = call.get("expression", "")
                definitions.append(item)
                break
            if len(definitions) >= max_definitions:
                break

        usages: list[dict[str, Any]] = []
        for definition in definitions:
            rows = connection.execute(
                """SELECT caller.api_id,caller.path,caller.qualified_name,caller.signature,caller.source,
                          edge.line,edge.expression
                   FROM call_edges edge JOIN apis caller ON caller.api_id=edge.caller_api_id
                   WHERE edge.callee_api_id=? ORDER BY caller.path,edge.line LIMIT ?""",
                (definition["api_id"], max_examples + 8),
            )
            count = 0
            for row in rows:
                item = dict(row)
                if item["api_id"] in target_ids or (item["path"] == target_path and item["qualified_name"] == target_name):
                    continue
                item["evidence_id"] = f"H2C{len(usages) + 1}"
                item["definition_ref"] = definition["evidence_id"]
                usages.append(item)
                count += 1
                if count >= max_examples:
                    break
    finally:
        connection.close()
    normalized_calls = [{**call, "evidence_id": f"H2Q{index}"} for index, call in enumerate(calls, 1)]
    return {
        "strategy": "call-definition-usage",
        "parse_error": "",
        "calls": normalized_calls,
        "definitions": definitions,
        "usages": usages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--target-json", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--max-definitions", type=int, default=5)
    parser.add_argument("--max-examples", type=int, default=3)
    args = parser.parse_args()
    target = json.loads(args.target_json.read_text(encoding="utf-8"))
    result = build_h2_evidence(
        args.code.read_text(encoding="utf-8"),
        args.database,
        target,
        max_calls=max(0, args.max_calls),
        max_definitions=max(0, args.max_definitions),
        max_examples=max(0, args.max_examples),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_h2_evidence", "extract_generated_calls"]
