#!/usr/bin/env python3
"""Validate or compile a Java method in an isolated repository copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from java_ast import JavaAst, replace_target_callable

EXCLUDED = {".git", ".codex", ".gradle", "build", "target", "out", "dist", "node_modules"}


def validate_standalone(code: str, ast: JavaAst | None = None) -> dict[str, Any]:
    parsed = (ast or JavaAst()).parse(code, mode="snippet")
    methods = [x for x in parsed.get("apis", []) if x.get("api_type") in {"method", "constructor"}]
    error = str(parsed.get("parse_error", ""))
    # Match Python v4's syntax-only fallback: nested/anonymous-class methods are
    # valid Java and must not make an otherwise parseable candidate fail merely
    # because JavaParser reports more than one callable node.
    passed = not error
    return {"mode": "standalone_parse_only", "passed": passed,
            "status": "passed" if passed else "parse_error", "parse_error": error,
            "method_count": len(methods), "candidate_sha256": hashlib.sha256(code.encode()).hexdigest()}


def _ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in EXCLUDED or name == "__pycache__"}


def _run(command: Sequence[str], cwd: Path, timeout: int) -> dict[str, Any]:
    try:
        result = subprocess.run(list(command), cwd=cwd, capture_output=True, text=True,
                                timeout=max(1, timeout), check=False)
        return {"command": list(command), "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr,
                "passed": result.returncode == 0,
                "status": "passed" if result.returncode == 0 else "compile_error"}
    except subprocess.TimeoutExpired as error:
        return {"command": list(command), "returncode": None, "stdout": error.stdout or "",
                "stderr": error.stderr or "", "passed": False, "status": "timeout"}
    except OSError as error:
        return {"command": list(command), "returncode": None, "stdout": "", "stderr": str(error),
                "passed": False, "status": "environment_error"}


def compile_candidate(repository: Path, target: Mapping[str, Any], candidate_code: str,
                      command: Sequence[str], *, timeout: int = 600,
                      ast: JavaAst | None = None) -> dict[str, Any]:
    parser = ast or JavaAst()
    repo = repository.expanduser().resolve()
    relative = str(target.get("file_path") or target.get("path") or "")
    source_path = (repo / relative).resolve(); source_path.relative_to(repo)
    if not source_path.is_file():
        return validate_standalone(candidate_code, parser)
    original = source_path.read_text(encoding="utf-8", errors="replace")
    try:
        revised = replace_target_callable(original, target, candidate_code, ast=parser)
    except (ValueError, LookupError):
        return validate_standalone(candidate_code, parser)
    if not command:
        raise ValueError("A native Maven/Gradle compile command is required when the target is replaceable")
    with tempfile.TemporaryDirectory(prefix="java-candidate-build-") as temporary:
        workspace = Path(temporary) / "worktree"
        shutil.copytree(repo, workspace, symlinks=True, ignore=_ignore)
        baseline = _run(command, workspace, timeout)
        if not baseline["passed"]:
            return {"mode": "native_project_compile", "passed": False, "status": "environment_error",
                    "baseline": baseline, "candidate": None,
                    "candidate_sha256": hashlib.sha256(candidate_code.encode()).hexdigest()}
        copied_target = workspace / relative
        copied_target.write_text(revised, encoding="utf-8")
        candidate = _run(command, workspace, timeout)
        return {"mode": "native_project_compile", "passed": candidate["passed"],
                "status": candidate["status"], "baseline": baseline, "candidate": candidate,
                "candidate_sha256": hashlib.sha256(candidate_code.encode()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--target-json", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--command", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    result = compile_candidate(args.repo, json.loads(args.target_json.read_text(encoding="utf-8")),
                               args.code.read_text(encoding="utf-8"), args.command, timeout=args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
