#!/usr/bin/env python3
"""在临时目标副本或独立候选文件上运行 python -m py_compile。"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Mapping


def _find(tree: ast.Module, qualified_name: str):
    parts = qualified_name.split(".")
    body = tree.body
    node = None
    for index, part in enumerate(parts):
        types = (ast.ClassDef,) if index < len(parts) - 1 else (ast.FunctionDef, ast.AsyncFunctionDef)
        node = next((item for item in body if isinstance(item, types) and item.name == part), None)
        if node is None:
            return None
        body = getattr(node, "body", [])
    return node


def _find_target(tree: ast.Module, target: Mapping[str, Any]):
    qualified_name = str(target.get("qualified_name", ""))
    if "start_line" not in target or "end_line" not in target:
        return _find(tree, qualified_name)
    wanted = qualified_name.split(".")[-1]
    expected_start = int(target["start_line"])
    expected_end = int(target["end_line"])
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == wanted
        and not (
            int(getattr(node, "end_lineno", node.lineno)) < expected_start
            or int(node.lineno) > expected_end
        )
    ]
    return candidates[0] if candidates else None


def materialize_candidate(repository: Path, target: Mapping[str, Any], candidate_code: str, destination: Path) -> dict[str, Any]:
    relative = str(target.get("path", ""))
    qualified = str(target.get("qualified_name", ""))
    source_path = (repository / relative).resolve()
    source_path.relative_to(repository.resolve())
    candidate = textwrap.dedent(candidate_code).strip()
    if not candidate:
        raise ValueError("候选函数为空")
    if not source_path.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(candidate + "\n", encoding="utf-8")
        return {
            "path": relative,
            "qualified_name": qualified,
            "materialization_mode": "standalone_missing_file",
            "materialized_path": str(destination),
        }
    source = source_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=relative)
    node = _find_target(tree, target)
    if node is None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(candidate + "\n", encoding="utf-8")
        return {
            "path": relative,
            "qualified_name": qualified,
            "materialization_mode": "standalone_missing_symbol",
            "materialized_path": str(destination),
        }
    start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
    end = int(getattr(node, "end_lineno", node.lineno))
    indent = " " * int(getattr(node, "col_offset", 0))
    replacement = "\n".join(indent + line if line.strip() else line for line in candidate.splitlines())
    lines = source.splitlines(keepends=True)
    updated = "".join(lines[: start - 1]) + replacement + "\n" + "".join(lines[end:])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(updated, encoding="utf-8")
    return {
        "path": relative,
        "qualified_name": qualified,
        "start_line": start,
        "end_line": end,
        "materialization_mode": "replace_existing_symbol",
        "materialized_path": str(destination),
    }


def compile_candidate(repository: Path, target: Mapping[str, Any], candidate_code: str, timeout: int = 120) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="python-api-compile-") as value:
        destination = Path(value) / str(target.get("path", "target.py"))
        metadata = materialize_candidate(repository, target, candidate_code, destination)
        command = [sys.executable, "-m", "py_compile", str(destination)]
        completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
        return {
            **metadata,
            "command": command,
            "returncode": completed.returncode,
            "passed": completed.returncode == 0,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--target-json", required=True)
    parser.add_argument("--code", required=True)
    args = parser.parse_args()
    target = json.loads(Path(args.target_json).read_text(encoding="utf-8"))
    result = compile_candidate(Path(args.repo).resolve(), target, Path(args.code).read_text(encoding="utf-8"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
