#!/usr/bin/env python3
"""Build full Java target-file context while tolerating a target absent at base commit."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from java_ast import JavaAst, mask_target_body


def build_target_context(repository: Path, target: dict, ast: JavaAst | None = None) -> str:
    repo = repository.expanduser().resolve()
    relative = str(target.get("file_path") or target.get("path") or "")
    path = (repo / relative).resolve(); path.relative_to(repo)
    if not path.is_file():
        return ""
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        masked = mask_target_body(source, target, ast=ast or JavaAst())
        return masked
    except (ValueError, LookupError):
        lines = source.splitlines(keepends=True)
        start = int(target.get("start_line", 0) or 0)
        if start > 0:
            index = min(len(lines), max(0, start - 1))
            indent = re.match(r"^\s*", lines[index]).group(0) if index < len(lines) else ""
            lines.insert(index, indent + "// <TARGET_METHOD_TO_IMPLEMENT>\n")
            return "".join(lines)
        return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--target-json", type=Path, required=True)
    args = parser.parse_args()
    target = json.loads(args.target_json.read_text(encoding="utf-8"))
    print(build_target_context(args.repo, target), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
