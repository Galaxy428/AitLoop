#!/usr/bin/env python3
"""Build a Java API index using target-import overlap and per-caller API frequency."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

import java_api_index as indexlib
from authoritative_java_backend import (
    discover_classpath,
    discover_source_roots,
    extract_full_library,
    extract_internal_calls,
)
SCHEMA_VERSION = "java-api-index-v4-import-overlap"
INDEX_ORIGIN = "repository-java-import-overlap-build"


@dataclass(frozen=True)
class ImportSelection:
    project_prefix: str
    target_internal_imports: tuple[str, ...]
    selected_files: tuple[str, ...]
    overlap_counts: Mapping[str, int]


def canonical_signature(value: str) -> str:
    return re.sub(r"\s+", "", value or "").rstrip(";")


def _method_name(signature: str, owner: str = "") -> str:
    head = signature.split("(", 1)[0].strip()
    name = re.split(r"\s+", head)[-1] if head else ""
    return name.rsplit(".", 1)[-1] or owner


def _arity(signature: str) -> int:
    if "(" not in signature or ")" not in signature:
        return -1
    body = signature.split("(", 1)[1].rsplit(")", 1)[0].strip()
    if not body:
        return 0
    depth, count = 0, 1
    for char in body:
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            count += 1
    return count


def _prefix(record: Mapping[str, Any]) -> str:
    for candidate in ("api_class_function", "api_class_variable", "api_single_function"):
        if f"{candidate}_signature" in record:
            return candidate
    raise ValueError(f"Unknown Java API record: {sorted(record)}")


def _strip_comments(source: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)


def package_name(source: str) -> str:
    match = re.search(r"(?m)^\s*package\s+([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*;", _strip_comments(source))
    return match.group(1) if match else ""


def project_prefix(package: str) -> str:
    parts = [x for x in package.split(".") if x]
    return ".".join(parts[:3] if len(parts) >= 3 else parts)


def internal_imports(source: str, prefix: str) -> set[str]:
    if not prefix:
        return set()
    imports: set[str] = set()
    for match in re.finditer(r"(?m)^\s*import\s+(?:static\s+)?([^;]+)\s*;", _strip_comments(source)):
        value = match.group(1).strip()
        if value == prefix or value.startswith(prefix + "."):
            imports.add(value)
    return imports


def select_import_overlap_files(
    *, repo: Path, paths: Sequence[str], target_file: str,
) -> ImportSelection:
    target_file = PurePosixPath(target_file).as_posix()
    if target_file not in paths:
        raise FileNotFoundError(f"Target Java file is outside the core source scope: {target_file}")
    target_source = (repo / target_file).read_text(encoding="utf-8", errors="replace")
    prefix = project_prefix(package_name(target_source))
    target_imports = internal_imports(target_source, prefix)
    if not target_imports:
        return ImportSelection(prefix, (), (), {})

    counts: dict[str, int] = {}
    for path in paths:
        if path == target_file:
            continue
        imports = internal_imports((repo / path).read_text(encoding="utf-8", errors="replace"), prefix)
        counts[path] = len(target_imports.intersection(imports))
    selected = sorted(path for path, count in counts.items() if count >= 1)
    return ImportSelection(prefix, tuple(sorted(target_imports)), tuple(selected),
                           {path: counts[path] for path in selected})


def _normalize_type(value: str) -> str:
    return re.sub(r"<.*>", "", str(value or "")).replace("[]", "").replace("...", "").strip().rsplit(".", 1)[-1]


def _resolve_call(call: Mapping[str, Any], apis: Sequence[Mapping[str, Any]]) -> Optional[str]:
    candidates = [x for x in apis if x["name"] == call["name"] and int(x["arity"]) == int(call["argument_count"])
                  and (x["api_type"] == "constructor") == bool(call["constructor"])]
    if not candidates:
        return None
    expected = _normalize_type(call.get("receiver_type") or call.get("receiver"))
    if call.get("constructor"):
        typed = [x for x in candidates if _normalize_type(x.get("owner_class")) == _normalize_type(call["name"])]
        candidates = typed or candidates
    elif call.get("receiver") in {"", "this", "super"}:
        local = [x for x in candidates if x.get("owner_class") == call.get("owner_class")]
        candidates = local or candidates
    elif expected:
        typed = [x for x in candidates if _normalize_type(x.get("owner_class")) == expected]
        candidates = typed or candidates
    imports = call.get("imports", {}) or {}
    imported = imports.get(expected, "")
    if imported:
        scoped = [x for x in candidates if f"{x.get('package','')}.{x.get('owner_class','')}".endswith(imported)]
        candidates = scoped or candidates
    same_package = [x for x in candidates if x.get("package") == call.get("package")]
    if len(same_package) == 1:
        candidates = same_package
    return str(candidates[0]["api_id"]) if len(candidates) == 1 else None


def _legacy_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    prefix = _prefix(raw)
    signature = str(raw.get(f"{prefix}_signature", "")).strip()
    source = str(raw.get(f"{prefix}_source_code", ""))
    package = str(raw.get(f"{prefix}_package", "")).strip()
    owner = str(raw.get(f"{prefix}_belong_class", "")).strip()
    if prefix in {"api_class_function", "api_single_function"}:
        name = _method_name(signature, owner)
        api_type = "constructor" if owner and name == owner.rsplit(".", 1)[-1] else "method"
        arity = _arity(signature)
    else:
        name = re.split(r"\s+", signature.rstrip(";= "))[-1]
        api_type, arity = "field", -1
    path = PurePosixPath(str(raw.get("file_path", "")).replace("\\", "/")).as_posix()
    return {
        "api_id": str(raw["api_id"]), "api_key": str(raw.get("api_key", "")),
        "path": path, "package": package, "module": Path(path).stem,
        "qualified_name": str(raw.get("api_key", "")) or ".".join(filter(None, (package, owner, name))),
        "name": name, "api_type": api_type, "signature": signature,
        "docstring": str(raw.get(f"{prefix}_docstring", "")), "source": source,
        "owner_class": owner, "direct_parents": list(raw.get(f"{prefix}_direct_parents", []) or []),
        "indirect_parents": [], "arity": arity, "start_line": 0,
        "end_line": max(1, len(source.splitlines())),
    }


def _atomic_replace(source: Path, target: Path) -> None:
    backup = target.with_name(target.name + ".previous")
    if backup.exists(): shutil.rmtree(backup)
    if target.exists(): os.replace(target, backup)
    try: os.replace(source, target)
    except Exception:
        if backup.exists() and not target.exists(): os.replace(backup, target)
        raise
    if backup.exists(): shutil.rmtree(backup)


def build_repository_index(
    *, repo: Path, state_dir: Path, target_file: str, target_signature: str,
    embedder: Any, min_frequency: int = 2, batch_size: int = 16,
    index_writer: Optional[Callable[[Path, np.ndarray, np.ndarray, int], None]] = None,
) -> dict[str, Any]:
    repo, state_dir = repo.resolve(), state_dir.resolve()
    state_dir.relative_to(repo)
    target_file = PurePosixPath(target_file).as_posix()
    paths = indexlib.discover_java_files(repo, state_dir)
    selection = select_import_overlap_files(repo=repo, paths=paths, target_file=target_file)
    # These are the same JavaParser programs used by api_recommendation_approach_java:
    # IDs are assigned immediately after full extraction and before target removal.
    all_apis = [_legacy_record(raw) for raw in extract_full_library(repo)]
    file_hashes, parse_errors = {}, {}
    for path in paths:
        raw = (repo / path).read_bytes()
        file_hashes[path] = hashlib.sha256(raw).hexdigest()

    target_ids = {x["api_id"] for x in all_apis if x["path"] == target_file
                  and x["api_type"] in {"method", "constructor"}
                  and canonical_signature(x["signature"]) == canonical_signature(target_signature)}
    apis = [x for x in all_apis if x["api_id"] not in target_ids]
    by_id = {x["api_id"]: x for x in apis}
    by_key = {x["api_key"]: x["api_id"] for x in apis if x.get("api_key")}
    source_roots = discover_source_roots(repo)
    classpath_entries = discover_classpath(repo)
    unique_edges: dict[tuple[str, str], str] = {}
    unresolved = 0
    for path in selection.selected_files:
        for call in extract_internal_calls(repo, path, source_roots=source_roots,
                                           classpath_entries=classpath_entries):
            caller = by_key.get(str(call.get("caller_api_key", "")))
            callee = by_key.get(str(call.get("callee_api_key", "")))
            if not caller or not callee or callee == caller or callee in target_ids:
                unresolved += 1
                continue
            unique_edges.setdefault((caller, callee), str(call.get("expression", "")))
    frequencies = Counter(callee for _, callee in unique_edges)
    hf_ids = {api_id for api_id, count in frequencies.items() if count >= max(1, min_frequency)}

    state_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=state_dir.name + ".building-", dir=state_dir.parent))
    writer = index_writer or indexlib._write_faiss
    if index_writer is None: indexlib._require_faiss()
    db = indexlib._connect(temporary / "api_metadata.sqlite3")
    try:
        db.execute("BEGIN")
        for path in paths:
            db.execute("INSERT INTO files VALUES(?,?,?,?)", (path, file_hashes[path], parse_errors.get(path, ""), indexlib._now()))
        for x in apis:
            db.execute(
                """INSERT INTO apis(api_id,path,package,module,qualified_name,name,api_type,signature,docstring,
                source,owner_class,direct_parents,indirect_parents,arity,start_line,end_line,content_hash,usage_frequency)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (x["api_id"], x["path"], x["package"], x["module"], x["qualified_name"], x["name"],
                 x["api_type"], x["signature"], x["docstring"], x["source"], x["owner_class"],
                 json.dumps(x["direct_parents"]), json.dumps(x["indirect_parents"]), x["arity"],
                 x["start_line"], x["end_line"], hashlib.sha256(x["source"].encode()).hexdigest(),
                 frequencies.get(x["api_id"], 0)),
            )
        for (caller, callee), expression in sorted(unique_edges.items()):
            db.execute("INSERT INTO call_edges(caller_api_id,callee_api_id,line,expression) VALUES(?,?,?,?)",
                       (caller, callee, 0, expression))
        vector_apis = [by_id[x] for x in sorted(hf_ids) if by_id[x]["api_type"] in {"method", "constructor"}]
        vectors = embedder.encode([" ".join(x["source"].split()) for x in vector_apis], batch_size=max(1, batch_size)).astype(np.float32, copy=False)
        if vectors.shape != (len(vector_apis), int(embedder.dimension)):
            raise RuntimeError(f"CodeSage vector shape mismatch: {vectors.shape}")
        if len(vectors): vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), np.finfo(np.float32).eps)
        ids = np.asarray([int.from_bytes(hashlib.sha256(x["api_id"].encode()).digest()[:8], "big") & ((1 << 63)-1) for x in vector_apis], dtype=np.int64)
        for api, vector_id, vector in zip(vector_apis, ids, vectors):
            db.execute("UPDATE apis SET vector_id=?,embedding=?,embedding_dim=? WHERE api_id=?",
                       (int(vector_id), vector.tobytes(), int(vector.shape[0]), api["api_id"]))
        indexlib._set_meta(db, schema_version=SCHEMA_VERSION, index_origin=INDEX_ORIGIN,
                           git_head=indexlib._head(repo), target_file=target_file,
                           target_signature=target_signature, min_vector_frequency=min_frequency,
                           embedder_fingerprint=embedder.fingerprint, embedder_config=embedder.config(),
                           faiss_status="building")
        db.commit()
        writer(temporary / "api_vectors.faiss", ids, vectors, int(embedder.dimension))
        db.execute("BEGIN"); indexlib._set_meta(db, faiss_status="ready", faiss_updated_at=indexlib._now()); db.commit()
        manifest = {
            "mode": "java-import-overlap", "repository": str(repo), "git_head": indexlib._head(repo),
            "target_file": target_file, "target_signature": target_signature,
            "target_api_ids_removed": sorted(target_ids), "project_prefix": selection.project_prefix,
            "target_internal_imports": list(selection.target_internal_imports),
            "source_roots": [str(path.relative_to(repo)) if path != repo else "." for path in source_roots],
            "classpath_entry_count": len(classpath_entries),
            "java_backend": "ApiLibraryExtractor+InternalCallExtractor",
            "effective_min_overlap": 1,
            "selected_file_count": len(selection.selected_files), "selected_files": list(selection.selected_files),
            "api_count": len(apis), "call_edge_count": len(unique_edges), "vector_api_count": len(vector_apis),
            "min_vector_frequency": min_frequency, "unresolved_calls": unresolved, "parse_errors": parse_errors,
        }
        (temporary / "last_update.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        db.rollback(); db.close(); shutil.rmtree(temporary, ignore_errors=True); raise
    db.close(); _atomic_replace(temporary, state_dir)
    return manifest
