#!/usr/bin/env python3
"""Self-contained JavaParser bridge and exact source-range utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
# Leave JAVA_HOME machine-specific; the bridge falls back to java/javac on PATH.
DEFAULT_JAVA_HOME = os.environ.get("JAVA_HOME", "")
# Use the JAR shipped with this Skill instead of a machine-specific absolute path.
DEFAULT_PARSER_JAR = HERE / "java_tools" / "javaparser-core-3.25.10.jar"
MARKER = "/* TARGET METHOD BODY OMITTED */"


def _tool(java_home: str | Path, name: str) -> str:
    candidate = Path(java_home).expanduser() / "bin" / name
    return str(candidate) if candidate.is_file() else (shutil.which(name) or str(candidate))


def _integer(node: ET.Element, key: str, default: int = 0) -> int:
    try:
        return int(node.get(key, str(default)))
    except (TypeError, ValueError):
        return default


def _node_values(node: ET.Element, name: str) -> list[str]:
    return [item.text or "" for item in node.findall(name)]


class JavaAst:
    """Compile and run a content-addressed JavaParser bridge."""

    def __init__(
        self,
        java_home: str | Path = DEFAULT_JAVA_HOME,
        parser_jar: str | Path = DEFAULT_PARSER_JAR,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.java_home = str(java_home)
        self.parser_jar = Path(parser_jar).expanduser().resolve()
        self.source = HERE / "JavaSkillAst.java"
        if not self.source.is_file():
            raise FileNotFoundError(f"JavaParser bridge source missing: {self.source}")
        if not self.parser_jar.is_file():
            raise FileNotFoundError(f"JavaParser JAR missing: {self.parser_jar}")
        digest = hashlib.sha256(self.source.read_bytes() + self.parser_jar.read_bytes()).hexdigest()[:16]
        root = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "java-repo-api-completion-parser"
        self.classes = root.expanduser().resolve() / digest
        self.classes.mkdir(parents=True, exist_ok=True)
        self._compile()

    def _compile(self) -> None:
        target = self.classes / "JavaSkillAst.class"
        if target.is_file():
            return
        lock_path = self.classes / ".lock"
        with lock_path.open("a", encoding="utf-8") as lock:
            try:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)
            except ImportError:
                pass
            if target.is_file():
                return
            result = subprocess.run(
                [
                    _tool(self.java_home, "javac"),
                    "-cp",
                    str(self.parser_jar),
                    "-d",
                    str(self.classes),
                    str(self.source),
                ],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"JavaParser bridge compilation failed: {result.stderr.strip()}")

    def parse_many(self, sources: Sequence[str], mode: str = "file") -> list[dict[str, Any]]:
        if mode not in {"file", "snippet"}:
            raise ValueError(f"Unsupported Java parse mode: {mode}")
        if not sources:
            return []
        with tempfile.TemporaryDirectory(prefix="java-skill-ast-") as temporary:
            paths: list[str] = []
            for index, source in enumerate(sources):
                path = Path(temporary) / f"{index}.java"
                path.write_text(source, encoding="utf-8")
                paths.append(str(path))
            result = subprocess.run(
                [
                    _tool(self.java_home, "java"),
                    "-cp",
                    os.pathsep.join((str(self.classes), str(self.parser_jar))),
                    "JavaSkillAst",
                    mode,
                    *paths,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"JavaParser bridge execution failed: {result.stderr.strip()}")
        try:
            root = ET.fromstring(result.stdout)
        except ET.ParseError as error:
            raise RuntimeError(f"Invalid JavaParser bridge output: {error}") from error
        parsed: list[dict[str, Any]] = []
        for unit in root.findall("unit"):
            record: dict[str, Any] = {
                "parse_error": unit.findtext("parse_error", ""),
                "package": unit.findtext("package", ""),
                "imports": _node_values(unit, "import"),
                "classes": [],
                "apis": [],
            }
            for item in unit.findall("class"):
                record["classes"].append(
                    {
                        **item.attrib,
                        "start_line": _integer(item, "start_line"),
                        "start_column": _integer(item, "start_column"),
                        "end_line": _integer(item, "end_line"),
                        "end_column": _integer(item, "end_column"),
                        "parents": _node_values(item, "parent"),
                    }
                )
            for item in unit.findall("api"):
                api: dict[str, Any] = {
                    **item.attrib,
                    "arity": _integer(item, "arity", -1),
                    "start_line": _integer(item, "start_line"),
                    "start_column": _integer(item, "start_column"),
                    "end_line": _integer(item, "end_line"),
                    "end_column": _integer(item, "end_column"),
                    "body_start_line": _integer(item, "body_start_line"),
                    "body_start_column": _integer(item, "body_start_column"),
                    "body_end_line": _integer(item, "body_end_line"),
                    "body_end_column": _integer(item, "body_end_column"),
                    "signature": item.findtext("signature", ""),
                    "source": item.findtext("source", ""),
                    "docstring": item.findtext("docstring", ""),
                    "annotations": _node_values(item, "annotation"),
                    "throws": _node_values(item, "throws"),
                    "calls": [],
                }
                for call in item.findall("call"):
                    api["calls"].append(
                        {
                            **call.attrib,
                            "constructor": call.get("constructor", "false").lower() == "true",
                            "argument_count": _integer(call, "argument_count"),
                            "line": _integer(call, "start_line"),
                            "column": _integer(call, "start_column"),
                            "expression": call.findtext("expression", ""),
                            "arguments": _node_values(call, "argument"),
                        }
                    )
                record["apis"].append(api)
            parsed.append(record)
        return parsed

    def parse(self, source: str, mode: str = "file") -> dict[str, Any]:
        return self.parse_many([source], mode=mode)[0]


def _offset(source: str, line: int, column: int, *, inclusive_end: bool = False) -> int:
    if line < 1 or column < 1:
        raise ValueError(f"Invalid source position: {line}:{column}")
    lines = source.splitlines(keepends=True)
    if line > len(lines):
        raise ValueError(f"Source line outside file: {line}")
    base = sum(len(value) for value in lines[: line - 1])
    value = base + column - 1 + (1 if inclusive_end else 0)
    if value > len(source):
        raise ValueError(f"Source column outside file: {line}:{column}")
    return value


def _simple_method_name(target: Mapping[str, Any]) -> str:
    value = str(target.get("method") or target.get("name") or "").strip()
    if value:
        return value
    signature = str(target.get("signature") or "").split("(", 1)[0].strip()
    return signature.split()[-1] if signature else ""


def _normalized_signature(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    return re.sub(r"\s*([(),<>\[\]])\s*", r"\1", text)


def select_target_api(parsed: Mapping[str, Any], target: Mapping[str, Any]) -> dict[str, Any]:
    candidates = [api for api in parsed.get("apis", []) if api.get("api_type") in {"method", "constructor"}]
    qualified = str(target.get("qualified_name") or "").strip()
    owner = str(target.get("owner_class") or target.get("class") or "").strip()
    name = _simple_method_name(target)
    signature = _normalized_signature(str(target.get("signature") or ""))
    start = int(target.get("start_line") or 0)
    end = int(target.get("end_line") or 0)
    if qualified:
        exact = [api for api in candidates if api.get("qualified_name") == qualified]
        if exact:
            candidates = exact
    if owner:
        exact = [api for api in candidates if api.get("owner_class") == owner or str(api.get("owner_class", "")).endswith("." + owner)]
        if exact:
            candidates = exact
    if name:
        exact = [api for api in candidates if api.get("name") == name]
        if exact:
            candidates = exact
    if signature:
        exact = [api for api in candidates if _normalized_signature(str(api.get("signature", ""))) == signature]
        if exact:
            candidates = exact
    if start:
        containing = [api for api in candidates if int(api.get("start_line", 0)) <= start <= int(api.get("end_line", 0))]
        if containing:
            candidates = containing
    if end:
        overlapping = [api for api in candidates if int(api.get("start_line", 0)) <= end <= int(api.get("end_line", 0))]
        if overlapping:
            candidates = overlapping
    if len(candidates) != 1:
        identities = [f"{api.get('qualified_name')}@{api.get('start_line')}" for api in candidates]
        raise ValueError(f"Target callable is not unique: {identities}")
    return dict(candidates[0])


def mask_target_body(source: str, target: Mapping[str, Any], ast: JavaAst | None = None) -> str:
    parsed = (ast or JavaAst()).parse(source, mode="file")
    if parsed.get("parse_error"):
        raise ValueError(f"Target file cannot be parsed: {parsed['parse_error']}")
    api = select_target_api(parsed, target)
    opening = _offset(source, api["body_start_line"], api["body_start_column"])
    closing = _offset(source, api["body_end_line"], api["body_end_column"])
    line_start = source.rfind("\n", 0, opening) + 1
    indent = source[line_start:opening]
    indent = indent[: len(indent) - len(indent.lstrip(" \t"))]
    replacement = "\n" + indent + "  " + MARKER + "\n" + indent
    return source[: opening + 1] + replacement + source[closing:]


def replace_target_callable(
    source: str,
    target: Mapping[str, Any],
    candidate: str,
    ast: JavaAst | None = None,
) -> str:
    parsed = (ast or JavaAst()).parse(source, mode="file")
    if parsed.get("parse_error"):
        raise ValueError(f"Target file cannot be parsed: {parsed['parse_error']}")
    api = select_target_api(parsed, target)
    start = _offset(source, api["start_line"], api["start_column"])
    end = _offset(source, api["end_line"], api["end_column"], inclusive_end=True)
    line_start = source.rfind("\n", 0, start) + 1
    indent = source[line_start:start]
    indent = indent[: len(indent) - len(indent.lstrip(" \t"))]
    clean = textwrap.dedent(candidate.strip())
    replacement = clean.replace("\n", "\n" + indent)
    return source[:start] + replacement + source[end:]


def load_target(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "DEFAULT_JAVA_HOME",
    "DEFAULT_PARSER_JAR",
    "JavaAst",
    "MARKER",
    "mask_target_body",
    "replace_target_callable",
    "select_target_api",
]
