#!/usr/bin/env python3
"""Invoke the original ApiLibraryExtractor and InternalCallExtractor backends."""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence


# Configure JAVA_HOME per machine; java on PATH is used when it is empty.
DEFAULT_JAVA_HOME = ""


def java_binary() -> str:
    configured = Path(os.environ.get("JAVA_HOME", DEFAULT_JAVA_HOME)).expanduser() / "bin/java"
    return str(configured) if configured.is_file() else (shutil.which("java") or "java")


def javac_binary() -> str:
    configured = Path(os.environ.get("JAVA_HOME", DEFAULT_JAVA_HOME)).expanduser() / "bin/javac"
    return str(configured) if configured.is_file() else (shutil.which("javac") or "javac")


def tool_directory() -> Path:
    return Path(__file__).resolve().parent / "java_tools"


def _compiled_tools_directory(jars: Sequence[Path]) -> Path:
    tools = tool_directory()
    sources = [tools / "ApiLibraryExtractor.java", tools / "InternalCallExtractor.java"]
    if not all(path.is_file() for path in sources):
        raise FileNotFoundError(f"Java extractor sources are missing below {tools}")
    digest = hashlib.sha256()
    for path in [*sources, *jars]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    output = Path(tempfile.gettempdir()) / "java-repo-api-completion-tools" / digest.hexdigest()[:16]
    markers = [output / "ApiLibraryExtractor.class", output / "InternalCallExtractor.class"]
    if all(path.is_file() for path in markers):
        return output
    output.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            javac_binary(),
            "-cp",
            os.pathsep.join(str(path) for path in jars),
            "-d",
            str(output),
            *(str(path) for path in sources),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Java extractor compilation failed: {result.stderr[-4000:]}")
    return output


def _classpath() -> str:
    tools = tool_directory()
    jars = sorted(path for path in tools.glob("*.jar"))
    if not jars:
        raise FileNotFoundError(f"JavaParser jars are missing below {tools}")
    classes = _compiled_tools_directory(jars)
    return os.pathsep.join([str(classes), *(str(path) for path in jars)])


def _run(main_class: str, args: Sequence[str], timeout: int) -> Any:
    result = subprocess.run([java_binary(), "-cp", _classpath(), main_class, *args], check=False,
                            text=True, capture_output=True, timeout=max(1, timeout))
    if result.returncode:
        raise RuntimeError(f"{main_class} failed ({result.returncode}): {result.stderr[-4000:]}")
    return json.loads(result.stdout or "null")


def extract_full_library(repo: Path, timeout: int = 3600) -> list[dict[str, Any]]:
    payload = _run("ApiLibraryExtractor", [str(repo.resolve())], timeout)
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("ApiLibraryExtractor returned an unexpected payload")
    entries = [dict(item) for item in payload["entries"]]
    for index, entry in enumerate(entries, 1):
        entry["api_id"] = f"repository_{index}"
    return entries


def discover_source_roots(repo: Path) -> list[Path]:
    roots = set()
    for path in repo.rglob("*.java"):
        if not path.is_file():
            continue
        parts = path.relative_to(repo).parts
        for suffix in (("src", "main", "java"), ("src", "java")):
            for index in range(len(parts) - len(suffix) + 1):
                if tuple(parts[index:index + len(suffix)]) == suffix:
                    roots.add(repo.joinpath(*parts[:index + len(suffix)]))
    return sorted(roots) or [repo]


def discover_classpath(repo: Path) -> list[Path]:
    patterns = ("**/target/*.jar", "**/build/libs/*.jar", "**/lib/*.jar", "**/libs/*.jar")
    return sorted({path.resolve() for pattern in patterns for path in repo.glob(pattern) if path.is_file()})


def extract_internal_calls(repo: Path, relative_path: str, *, source_roots: Sequence[Path],
                           classpath_entries: Sequence[Path], timeout: int = 900) -> list[dict[str, Any]]:
    path = (repo / relative_path).resolve(); path.relative_to(repo.resolve())
    args = [str(path), relative_path, *(str(root) for root in source_roots)]
    if classpath_entries:
        args.extend(["--cp", *(str(path) for path in classpath_entries)])
    payload = _run("InternalCallExtractor", args, timeout)
    if not isinstance(payload, list):
        raise ValueError("InternalCallExtractor returned an unexpected payload")
    return [dict(item) for item in payload]
