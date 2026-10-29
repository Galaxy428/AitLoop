#!/usr/bin/env python3
"""Build a repository API index using import-overlap scoping and API-ID frequency."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

import python_api_index as indexlib

REPOSITORY_SCHEMA_VERSION = "3-repository-import-overlap-v1"
REPOSITORY_INDEX_ORIGIN = "repository-import-overlap-build"
FUNCTION_API_TYPES = {
    "module_function",
    "async_module_function",
    "class_method",
    "async_class_method",
}


@dataclass(frozen=True)
class ImportSelection:
    target_internal_imports: tuple[str, ...]
    selected_files: tuple[str, ...]
    overlap_counts: Mapping[str, int]


def simple_function_name(signature: str) -> str:
    match = re.search(r"\b(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", signature)
    if match:
        return match.group(1)
    prefix = signature.split("(", 1)[0].strip()
    fallback = prefix.split()[-1] if prefix else ""
    if re.fullmatch(r"[A-Za-z_]\w*", fallback):
        return fallback
    raise ValueError(f"Not a Python function signature: {signature}")


def _source_roots(repo: Path) -> tuple[str, ...]:
    return tuple(name for name in ("src", "lib", "python") if (repo / name).is_dir())


def _module_name(path: str, source_roots: Sequence[str]) -> str:
    normalized = PurePosixPath(path).as_posix()
    for root in source_roots:
        prefix = root.rstrip("/") + "/"
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    if normalized.endswith(".py"):
        normalized = normalized[:-3]
    if normalized == "__init__":
        return ""
    if normalized.endswith("/__init__"):
        normalized = normalized[:-9]
    return normalized.replace("/", ".").strip(".")


def build_project_module_index(paths: Sequence[str], source_roots: Sequence[str]) -> set[str]:
    modules: set[str] = set()
    for path in paths:
        module = _module_name(path, source_roots)
        if not module:
            continue
        parts = module.split(".")
        modules.update(".".join(parts[:index]) for index in range(1, len(parts) + 1))
    return modules


def _is_internal_module(module: str, project_modules: set[str]) -> bool:
    if not module:
        return False
    if module in project_modules:
        return True
    parts = module.split(".")
    return any(".".join(parts[:index]) in project_modules for index in range(1, len(parts)))


def extract_internal_imports(source: str, project_modules: set[str]) -> set[str]:
    """Reproduce the original import-string overlap representation."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_internal_module(alias.name, project_modules):
                    continue
                imports.add(f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if not (_is_internal_module(module, project_modules) or int(getattr(node, "level", 0)) > 0):
                continue
            for alias in node.names:
                item = f"from {module} import {alias.name}"
                if alias.asname:
                    item += f" as {alias.asname}"
                imports.add(item)
    return imports


def select_import_overlap_files(
    *,
    repo: Path,
    paths: Sequence[str],
    target_file: str,
) -> ImportSelection:
    target_file = PurePosixPath(target_file).as_posix()
    if target_file not in paths:
        raise FileNotFoundError(f"Target Python file is not in the repository API scope: {target_file}")
    roots = _source_roots(repo)
    modules = build_project_module_index(paths, roots)
    target_imports = extract_internal_imports(
        (repo / target_file).read_text(encoding="utf-8", errors="replace"), modules
    )
    overlap_counts: dict[str, int] = {}
    if target_imports:
        for path in paths:
            if path == target_file:
                continue
            imports = extract_internal_imports(
                (repo / path).read_text(encoding="utf-8", errors="replace"), modules
            )
            overlap_counts[path] = len(target_imports.intersection(imports))
    selected = sorted(path for path, count in overlap_counts.items() if count >= 1)
    return ImportSelection(
        target_internal_imports=tuple(sorted(target_imports)),
        selected_files=tuple(selected),
        overlap_counts={path: overlap_counts[path] for path in selected},
    )


class _References(ast.NodeVisitor):
    """Collect calls, attributes and names from one function, excluding nested functions."""

    def __init__(self) -> None:
        self.root_seen = False
        self.items: set[tuple[int, str]] = set()

    def _function(self, node: ast.AST) -> None:
        if self.root_seen:
            return
        self.root_seen = True
        for item in getattr(node, "body", []):
            self.visit(item)

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if not self.root_seen:
            self.generic_visit(node)

    def _add(self, node: ast.AST) -> None:
        try:
            expression = ast.unparse(node)
        except Exception:
            expression = ""
        if expression:
            self.items.add((int(getattr(node, "lineno", 0)), expression))

    def visit_Call(self, node: ast.Call) -> None:
        self._add(node.func)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._add(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._add(node)


def _references(api: indexlib.APIRecord) -> list[tuple[int, str]]:
    if api.api_type not in FUNCTION_API_TYPES or not api.source.strip():
        return []
    try:
        tree = ast.parse(textwrap.dedent(api.source))
    except (SyntaxError, ValueError):
        return []
    function = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if function is None:
        return []
    visitor = _References()
    visitor.visit(function)
    return sorted(visitor.items)


def _import_aliases(source: str, module: str) -> dict[str, str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    return indexlib._imports(tree, module)


def _api_maps(apis: Sequence[indexlib.APIRecord]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    by_full: dict[str, list[str]] = {}
    by_name: dict[str, list[str]] = {}
    for api in apis:
        full = ".".join(filter(None, (api.module, api.qualified_name)))
        for key in {
            full,
            api.qualified_name,
            ".".join(filter(None, (api.module, api.name))),
        }:
            by_full.setdefault(key, []).append(api.api_id)
        by_name.setdefault(api.name, []).append(api.api_id)
    return by_full, by_name


def _resolve_reference(
    *,
    expression: str,
    caller: indexlib.APIRecord,
    imports: Mapping[str, str],
    by_full: Mapping[str, list[str]],
    by_name: Mapping[str, list[str]],
) -> Optional[str]:
    parts = expression.split(".")
    candidates: list[str] = []
    if parts and parts[0] in imports:
        candidates.append(".".join([imports[parts[0]], *parts[1:]]))
    if parts and parts[0] in {"self", "cls"} and caller.owner_class:
        suffix = ".".join(parts[1:])
        candidates.extend(
            [
                f"{caller.module}.{caller.owner_class}.{suffix}",
                f"{caller.owner_class}.{suffix}",
            ]
        )
    candidates.extend([expression, f"{caller.module}.{expression}"])
    resolved: list[str] = []
    for key in candidates:
        resolved.extend(by_full.get(key, []))
    if not resolved:
        leaf = parts[-1] if parts else expression
        if len(by_name.get(leaf, [])) == 1:
            resolved = list(by_name[leaf])
    if not resolved:
        return None
    return sorted(set(resolved))[0]


def _insert_api(db: sqlite3.Connection, api: indexlib.APIRecord, frequency: int) -> None:
    db.execute(
        """INSERT INTO apis(api_id,path,package,module,qualified_name,name,api_type,signature,docstring,source,
           owner_class,direct_parents,indirect_parents,start_line,end_line,content_hash,usage_frequency)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            api.api_id,
            api.path,
            api.package,
            api.module,
            api.qualified_name,
            api.name,
            api.api_type,
            api.signature,
            api.docstring,
            api.source,
            api.owner_class,
            json.dumps(api.direct_parents, ensure_ascii=False),
            json.dumps(api.indirect_parents, ensure_ascii=False),
            api.start_line,
            api.end_line,
            api.content_hash,
            int(frequency),
        ),
    )


def _atomic_replace_directory(source: Path, target: Path) -> None:
    backup = target.with_name(target.name + ".previous")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        os.replace(target, backup)
    try:
        os.replace(source, target)
    except Exception:
        if backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def build_repository_index(
    *,
    repo: Path,
    state_dir: Path,
    target_file: str,
    target_signature: str,
    embedder: Any,
    min_frequency: int = 2,
    batch_size: int = 16,
    index_writer: Optional[Callable[[Path, np.ndarray, np.ndarray, int], None]] = None,
) -> dict[str, Any]:
    """Build full SQLite metadata and an HF FAISS index for one target function."""
    repo = repo.resolve()
    state_dir = state_dir.resolve()
    state_dir.relative_to(repo)
    target_file = PurePosixPath(target_file).as_posix()
    target_name = simple_function_name(target_signature)
    paths = indexlib.discover_python_files(repo, state_dir)
    selection = select_import_overlap_files(
        repo=repo,
        paths=paths,
        target_file=target_file,
    )

    all_apis: list[indexlib.APIRecord] = []
    file_hashes: dict[str, str] = {}
    parse_errors: dict[str, str] = {}
    file_sources: dict[str, str] = {}
    for path in paths:
        raw = (repo / path).read_bytes()
        file_hashes[path] = hashlib.sha256(raw).hexdigest()
        source = raw.decode("utf-8", errors="replace")
        file_sources[path] = source
        records, _, error = indexlib.extract_python_apis(path, source)
        if error:
            parse_errors[path] = error
        all_apis.extend(records)

    target_ids = {
        api.api_id
        for api in all_apis
        if api.path == target_file and api.api_type in FUNCTION_API_TYPES and api.name == target_name
    }
    apis = [api for api in all_apis if api.api_id not in target_ids]
    by_id = {api.api_id: api for api in apis}
    by_full, by_name = _api_maps(apis)
    imports_by_path = {
        path: _import_aliases(file_sources[path], indexlib._module(path))
        for path in selection.selected_files
    }
    unique_edges: dict[tuple[str, str], str] = {}
    unresolved_references = 0
    selected_functions = 0
    for caller in apis:
        if caller.path not in selection.selected_files or caller.api_type not in FUNCTION_API_TYPES:
            continue
        caller_has_edge = False
        for _, expression in _references(caller):
            callee = _resolve_reference(
                expression=expression,
                caller=caller,
                imports=imports_by_path.get(caller.path, {}),
                by_full=by_full,
                by_name=by_name,
            )
            if not callee or callee == caller.api_id or callee in target_ids:
                unresolved_references += 1
                continue
            unique_edges.setdefault((caller.api_id, callee), expression)
            caller_has_edge = True
        if caller_has_edge:
            selected_functions += 1
    frequencies = Counter(callee for _, callee in unique_edges)
    high_frequency_ids = {
        api_id for api_id, frequency in frequencies.items() if frequency >= max(1, min_frequency)
    }

    state_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=state_dir.name + ".building-", dir=state_dir.parent))
    writer = index_writer or indexlib._write_faiss
    if index_writer is None:
        indexlib._require_faiss()
    db = indexlib._connect(temporary / "api_metadata.sqlite3")
    try:
        db.execute("BEGIN")
        for path in paths:
            db.execute(
                "INSERT INTO files VALUES(?,?,?,?)",
                (path, file_hashes[path], parse_errors.get(path, ""), indexlib._now()),
            )
        for api in apis:
            _insert_api(db, api, frequencies.get(api.api_id, 0))
        for (caller, callee), expression in sorted(unique_edges.items()):
            db.execute(
                "INSERT INTO call_edges(caller_api_id,callee_api_id,line,expression) VALUES(?,?,?,?)",
                (caller, callee, 0, expression),
            )

        vector_apis = sorted((by_id[api_id] for api_id in high_frequency_ids), key=lambda item: item.api_id)
        texts = [" ".join(api.source.split()) for api in vector_apis]
        vectors = embedder.encode(texts, batch_size=max(1, batch_size)).astype(np.float32, copy=False)
        if vectors.shape != (len(vector_apis), int(embedder.dimension)):
            raise RuntimeError(f"CodeSage vector shape mismatch: {vectors.shape}")
        if len(vectors):
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), np.finfo(np.float32).eps)
        vector_ids = np.asarray([indexlib._vector_id(api.api_id) for api in vector_apis], dtype=np.int64)
        if len(set(int(item) for item in vector_ids)) != len(vector_ids):
            raise ValueError("Vector ID collision in repository HF library")
        for api, vector_id, vector in zip(vector_apis, vector_ids, vectors):
            db.execute(
                "UPDATE apis SET vector_id=?,embedding=?,embedding_dim=? WHERE api_id=?",
                (int(vector_id), vector.tobytes(), int(vector.shape[0]), api.api_id),
            )
        indexlib._set_meta(
            db,
            schema_version=REPOSITORY_SCHEMA_VERSION,
            index_origin=REPOSITORY_INDEX_ORIGIN,
            initialized_at=indexlib._now(),
            updated_at=indexlib._now(),
            git_head=indexlib._head(repo),
            target_file=target_file,
            target_name=target_name,
            target_api_ids=sorted(target_ids),
            min_overlap=1,
            min_vector_frequency=min_frequency,
            frequency_definition="unique caller function to api_id relations in import-overlap files",
            embedder_fingerprint=embedder.fingerprint,
            embedder_config=embedder.config(),
            faiss_status="building",
        )
        db.commit()
        writer(temporary / "api_vectors.faiss", vector_ids, vectors, int(embedder.dimension))
        db.execute("BEGIN")
        indexlib._set_meta(db, faiss_status="ready", faiss_updated_at=indexlib._now())
        db.commit()
        manifest = {
            "mode": "repository-build",
            "index_origin": REPOSITORY_INDEX_ORIGIN,
            "repository": str(repo),
            "git_head": indexlib._head(repo),
            "target_file": target_file,
            "target_name": target_name,
            "target_api_ids_removed": sorted(target_ids),
            "full_api_count": len(apis),
            "target_internal_import_count": len(selection.target_internal_imports),
            "effective_min_overlap": 1,
            "selected_file_count": len(selection.selected_files),
            "selected_function_count": selected_functions,
            "call_edge_count": len(unique_edges),
            "unresolved_reference_count": unresolved_references,
            "vector_api_count": len(vector_apis),
            "min_vector_frequency": min_frequency,
            "parse_errors": parse_errors,
        }
        (temporary / "last_update.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (temporary / "import_overlap_selection.json").write_text(
            json.dumps(
                {
                    "target_file": target_file,
                    "target_internal_imports": selection.target_internal_imports,
                    "effective_min_overlap": 1,
                    "selected_files": [
                        {"path": path, "overlap_count": selection.overlap_counts[path]}
                        for path in selection.selected_files
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception:
        db.rollback()
        db.close()
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    else:
        db.close()
    _atomic_replace_directory(temporary, state_dir)
    return manifest


__all__ = [
    "ImportSelection",
    "REPOSITORY_INDEX_ORIGIN",
    "REPOSITORY_SCHEMA_VERSION",
    "build_project_module_index",
    "build_repository_index",
    "extract_internal_imports",
    "select_import_overlap_files",
]
