#!/usr/bin/env python3
"""从候选函数和仓库 SQLite 调用图构造 H2 API 证据。"""

from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping


def _expr(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def extract_generated_calls(code: str) -> dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"parse_error": f"line {exc.lineno}: {exc.msg}", "imports": {}, "calls": []}
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = ".".join(filter(None, (node.module, alias.name)))
    calls = []
    lines = code.splitlines()
    for index, node in enumerate((item for item in ast.walk(tree) if isinstance(item, ast.Call)), 1):
        expression = _expr(node.func)
        receiver, _, callee = expression.rpartition(".")
        line = int(getattr(node, "lineno", 0))
        calls.append({
            "call_id": f"H2C{index}",
            "evidence_id": f"generated:H2C{index}",
            "line": line,
            "call_expression": expression,
            "callee": callee or expression,
            "receiver": receiver,
            "positional_args": [_expr(arg) for arg in node.args],
            "keyword_args": [{"name": item.arg, "value": _expr(item.value)} for item in node.keywords],
            "source_excerpt": lines[line - 1] if 1 <= line <= len(lines) else "",
        })
    return {"parse_error": None, "imports": imports, "calls": calls}


def _candidate_rows(db: sqlite3.Connection, expression: str, imports: Mapping[str, str], target: Mapping[str, Any], limit: int):
    parts = expression.split(".")
    names = [parts[-1]]
    qualified = [expression]
    if parts and parts[0] in imports:
        qualified.append(".".join([imports[parts[0]], *parts[1:]]))
    owner = str(target.get("class", target.get("owner_class", "")) or "")
    module = str(target.get("module", "") or "")
    if parts and parts[0] in {"self", "cls"} and owner:
        qualified.extend([f"{owner}.{'.'.join(parts[1:])}", f"{module}.{owner}.{'.'.join(parts[1:])}"])
    placeholders = ",".join("?" for _ in qualified)
    sql = f"""SELECT api_id,qualified_name,name,api_type,signature,module,owner_class,path,docstring,source,usage_frequency
              FROM apis WHERE qualified_name IN ({placeholders}) OR name=?
              ORDER BY CASE WHEN qualified_name IN ({placeholders}) THEN 0 ELSE 1 END, usage_frequency DESC, api_id LIMIT ?"""
    return db.execute(sql, [*qualified, names[0], *qualified, limit]).fetchall()


def build_h2_evidence(code: str, database: Path, target: Mapping[str, Any], max_calls: int = 24, max_definitions: int = 5, max_examples: int = 3) -> dict[str, Any]:
    extracted = extract_generated_calls(code)
    db = sqlite3.connect(database)
    columns = ("api_id", "qualified_name", "name", "api_type", "signature", "module", "owner_class", "file_path", "docstring", "source", "usage_frequency")
    calls = []
    try:
        target_api_id = str(target.get("api_id", ""))
        for call in extracted["calls"][:max_calls]:
            definitions = []
            for row in _candidate_rows(db, call["call_expression"], extracted["imports"], target, max_definitions):
                definition = dict(zip(columns, row))
                api_id = definition["api_id"]
                usages = []
                for caller_id, line, expression, signature, path, source in db.execute(
                    """SELECT e.caller_api_id,e.line,e.expression,a.signature,a.path,a.source
                       FROM call_edges e JOIN apis a ON a.api_id=e.caller_api_id
                       WHERE e.callee_api_id=? AND e.caller_api_id<>? ORDER BY a.path,e.line LIMIT ?""",
                    (api_id, target_api_id, max_examples),
                ):
                    usages.append({
                        "evidence_id": f"usage:{caller_id}:{line}",
                        "caller_api_id": caller_id,
                        "caller_signature": signature,
                        "caller_file": path,
                        "line": line,
                        "call_expression": expression,
                        "caller_source": "\n".join(source.splitlines()[:60]),
                    })
                definition.update(
                    definition_evidence_id=f"definition:{api_id}",
                    source="\n".join(str(definition["source"]).splitlines()[:60]),
                    usage_examples=usages,
                )
                definitions.append(definition)
            calls.append({**call, "api_definitions": definitions})
    finally:
        db.close()
    return {
        "strategy": "generated_calls_with_sqlite_api_definitions_and_non_target_usage_examples",
        "parse_error": extracted["parse_error"],
        "generated_imports": extracted["imports"],
        "calls": calls,
        "call_count": len(calls),
        "api_definition_count": sum(len(item["api_definitions"]) for item in calls),
        "usage_example_count": sum(len(api["usage_examples"]) for item in calls for api in item["api_definitions"]),
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, help="候选函数代码文件")
    parser.add_argument("--database", required=True)
    parser.add_argument("--target-json", required=True)
    args = parser.parse_args()
    target = json.loads(Path(args.target_json).read_text(encoding="utf-8"))
    code = Path(args.code).read_text(encoding="utf-8")
    print(json.dumps(build_h2_evidence(code, Path(args.database), target), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
