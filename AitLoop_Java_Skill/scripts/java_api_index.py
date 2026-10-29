#!/usr/bin/env python3
"""Maintain SQLite Java API metadata, call edges, and a FAISS retrieval index."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from codesage_embedder import CodeSageEmbedder, DEFAULT_MODEL_PATH, DeterministicTestEmbedder
from java_ast import JavaAst

SCHEMA_VERSION = "java-api-index-v1"
DEFAULT_STATE_DIR = ".codex/java-api-completion/index"
MIN_VECTOR_FREQUENCY = 2
# Optional machine-specific fallback. Prefer installing/importing faiss normally;
# otherwise set JAVA_SKILL_FAISS_SITE to its site-packages directory.
DEFAULT_FAISS_SITE = ""
EXCLUDED_PARTS = {
    ".git",
    ".gradle",
    ".idea",
    ".mvn",
    ".settings",
    "bin",
    "build",
    "dist",
    "generated",
    "generated-sources",
    "node_modules",
    "out",
    "src/test",
    "target",
    "test",
    "tests",
    "vendor",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _api_id(path: str, qualified_name: str, api_type: str, ordinal: int) -> str:
    return hashlib.sha256(f"{path}\0{qualified_name}\0{api_type}\0{ordinal}".encode()).hexdigest()[:24]


def _vector_id(api_id: str) -> int:
    return int(api_id[:15], 16)


def _module(path: str) -> str:
    return Path(path).stem


def _normalize_type(value: str) -> str:
    value = re.sub(r"<.*>", "", str(value or ""))
    value = value.replace("[]", "").replace("...", "").strip()
    return value.rsplit(".", 1)[-1]


def _imports(values: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in values:
        value = re.sub(r"^import\s+(?:static\s+)?", "", raw.strip()).rstrip(";")
        if value.endswith(".*"):
            continue
        result[value.rsplit(".", 1)[-1]] = value
    return result


def _parent_map(parsed: Mapping[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    direct = {str(item["qualified_name"]): list(item.get("parents", [])) for item in parsed.get("classes", [])}
    by_simple = {key.rsplit(".", 1)[-1]: key for key in direct}
    indirect: dict[str, list[str]] = {}
    for name in direct:
        seen: list[str] = []

        def visit(parent: str) -> None:
            simple = _normalize_type(parent)
            if simple in seen:
                return
            seen.append(simple)
            local = by_simple.get(simple)
            if local:
                for ancestor in direct.get(local, []):
                    visit(ancestor)

        for parent in direct[name]:
            visit(parent)
        indirect[name] = [value for value in seen if value not in {_normalize_type(x) for x in direct[name]}]
    return direct, indirect


def extract_java_apis(path: str, source: str, ast: JavaAst) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    parsed = ast.parse(source, mode="file")
    error = str(parsed.get("parse_error", ""))
    if error:
        return [], [], error
    package = str(parsed.get("package", ""))
    imports = _imports(parsed.get("imports", []))
    direct, indirect = _parent_map(parsed)
    ordinals: dict[tuple[str, str], int] = {}
    records: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for raw in parsed.get("apis", []):
        key = (str(raw["qualified_name"]), str(raw["api_type"]))
        ordinal = ordinals.get(key, 0)
        ordinals[key] = ordinal + 1
        api_id = _api_id(path, key[0], key[1], ordinal)
        owner = str(raw.get("owner_class", ""))
        record = {
            "api_id": api_id,
            "path": path,
            "package": package,
            "module": _module(path),
            "qualified_name": raw["qualified_name"],
            "name": raw["name"],
            "api_type": raw["api_type"],
            "signature": raw.get("signature", ""),
            "docstring": raw.get("docstring", ""),
            "source": raw.get("source", ""),
            "owner_class": owner,
            "direct_parents": direct.get(owner, []),
            "indirect_parents": indirect.get(owner, []),
            "arity": int(raw.get("arity", -1)),
            "start_line": int(raw.get("start_line", 0)),
            "end_line": int(raw.get("end_line", 0)),
        }
        records.append(record)
        if raw.get("api_type") not in {"method", "constructor"}:
            continue
        for call in raw.get("calls", []):
            calls.append(
                {
                    "caller_api_id": api_id,
                    "path": path,
                    "package": package,
                    "owner_class": owner,
                    "line": int(call.get("line", 0)),
                    "name": str(call.get("name", "")),
                    "receiver": str(call.get("receiver", "")),
                    "receiver_type": str(call.get("receiver_type", "")),
                    "argument_count": int(call.get("argument_count", 0)),
                    "constructor": bool(call.get("constructor", False)),
                    "expression": str(call.get("expression", "")),
                    "imports": imports,
                }
            )
    return records, calls, ""


def is_core_java(path: str) -> bool:
    normalized = "/" + path.replace("\\", "/").lower().strip("/") + "/"
    if not normalized.endswith(".java/"):
        return False
    return not any(f"/{part.strip('/')}/" in normalized for part in EXCLUDED_PARTS)


def _git(repo: Path, *args: str, allow_failure: bool = False) -> list[str]:
    result = subprocess.run(["git", "-C", str(repo), *args], text=True, capture_output=True, check=False)
    if result.returncode and not allow_failure:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def _head(repo: Path) -> str:
    values = _git(repo, "rev-parse", "HEAD", allow_failure=True)
    return values[0] if values else ""


def _resolve_repo(value: str) -> Path:
    repo = Path(value).expanduser().resolve()
    roots = _git(repo, "rev-parse", "--show-toplevel")
    if not roots or Path(roots[0]).resolve() != repo:
        raise ValueError(f"--repo must be an absolute Git worktree root: {roots[0] if roots else repo}")
    return repo


def _state_dir(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    path = path.resolve() if path.is_absolute() else (repo / path).resolve()
    path.relative_to(repo)
    return path


def discover_java_files(repo: Path, state_dir: Path) -> list[str]:
    excluded_prefix = state_dir.relative_to(repo).as_posix().rstrip("/") + "/"
    values = _git(repo, "ls-files", "-co", "--exclude-standard", "--", "*.java")
    return sorted({path for path in values if is_core_java(path) and not path.startswith(excluded_prefix)})


def _candidates(repo: Path, old_head: str, new_head: str) -> set[str]:
    values: set[str] = set()
    if old_head and new_head and old_head != new_head:
        values.update(_git(repo, "diff", "--name-only", "--diff-filter=ACMR", old_head, new_head, "--", "*.java"))
    values.update(_git(repo, "diff", "--name-only", "--diff-filter=ACMR", "--", "*.java"))
    values.update(_git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "--", "*.java"))
    values.update(_git(repo, "ls-files", "--others", "--exclude-standard", "--", "*.java"))
    return {path for path in values if is_core_java(path)}


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, content_hash TEXT NOT NULL, parse_error TEXT NOT NULL, indexed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS apis(
 api_id TEXT PRIMARY KEY, path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
 package TEXT NOT NULL, module TEXT NOT NULL, qualified_name TEXT NOT NULL, name TEXT NOT NULL,
 api_type TEXT NOT NULL, signature TEXT NOT NULL, docstring TEXT NOT NULL, source TEXT NOT NULL,
 owner_class TEXT NOT NULL, direct_parents TEXT NOT NULL, indirect_parents TEXT NOT NULL,
 arity INTEGER NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
 content_hash TEXT NOT NULL, usage_frequency INTEGER NOT NULL DEFAULT 0,
 vector_id INTEGER UNIQUE, embedding BLOB, embedding_dim INTEGER
);
CREATE TABLE IF NOT EXISTS raw_calls(
 caller_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE, path TEXT NOT NULL,
 package TEXT NOT NULL, owner_class TEXT NOT NULL, line INTEGER NOT NULL, name TEXT NOT NULL,
 receiver TEXT NOT NULL, receiver_type TEXT NOT NULL, argument_count INTEGER NOT NULL,
 constructor INTEGER NOT NULL, expression TEXT NOT NULL, imports_json TEXT NOT NULL,
 PRIMARY KEY(caller_api_id,line,expression)
);
CREATE TABLE IF NOT EXISTS call_edges(
 caller_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE,
 callee_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE,
 line INTEGER NOT NULL, expression TEXT NOT NULL,
 PRIMARY KEY(caller_api_id,callee_api_id,line,expression)
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_api_name_arity ON apis(name,arity);
CREATE INDEX IF NOT EXISTS idx_api_path ON apis(path);
CREATE INDEX IF NOT EXISTS idx_edges_callee ON call_edges(callee_api_id);
"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.execute("PRAGMA foreign_keys=ON")
    database.executescript(SCHEMA)
    return database


def _meta(database: sqlite3.Connection) -> dict[str, str]:
    return dict(database.execute("SELECT key,value FROM meta"))


def _set_meta(database: sqlite3.Connection, **values: Any) -> None:
    database.executemany(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        [(key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) for key, value in values.items()],
    )


def _resolve_edges(database: sqlite3.Connection) -> None:
    columns = ("api_id", "package", "qualified_name", "name", "api_type", "owner_class", "arity")
    apis = [dict(zip(columns, row)) for row in database.execute(
        "SELECT api_id,package,qualified_name,name,api_type,owner_class,arity FROM apis"
    )]
    by_shape: dict[tuple[str, int, bool], list[dict[str, Any]]] = {}
    for api in apis:
        shape = (api["name"], int(api["arity"]), api["api_type"] == "constructor")
        by_shape.setdefault(shape, []).append(api)
    database.execute("DELETE FROM call_edges")
    query = """SELECT caller_api_id,package,owner_class,line,name,receiver,receiver_type,
                      argument_count,constructor,expression,imports_json FROM raw_calls"""
    for row in database.execute(query):
        caller, package, owner, line, name, receiver, receiver_type, arity, constructor, expression, imports_json = row
        candidates = list(by_shape.get((name, int(arity), bool(constructor)), []))
        imports = json.loads(imports_json)
        expected_type = _normalize_type(receiver_type or receiver)
        if constructor:
            typed = [api for api in candidates if _normalize_type(api["owner_class"]) == _normalize_type(name)]
            if typed:
                candidates = typed
        elif receiver in {"this", "super"} or not receiver:
            local = [api for api in candidates if api["owner_class"] == owner]
            if local:
                candidates = local
        elif expected_type:
            typed = [api for api in candidates if _normalize_type(api["owner_class"]) == expected_type]
            if typed:
                candidates = typed
        imported = imports.get(expected_type, "")
        if imported:
            scoped = [api for api in candidates if f"{api['package']}.{api['owner_class']}".endswith(imported)]
            if scoped:
                candidates = scoped
        same_package = [api for api in candidates if api["package"] == package]
        if len(same_package) == 1:
            candidates = same_package
        if len(candidates) == 1:
            database.execute(
                "INSERT OR IGNORE INTO call_edges(caller_api_id,callee_api_id,line,expression) VALUES(?,?,?,?)",
                (caller, candidates[0]["api_id"], line, expression),
            )
    database.execute("UPDATE apis SET usage_frequency=0")
    database.execute("UPDATE apis SET usage_frequency=(SELECT COUNT(*) FROM call_edges WHERE callee_api_id=apis.api_id)")


def _load_faiss():
    try:
        return importlib.import_module("faiss")
    except ImportError as first_error:
        configured = os.environ.get("JAVA_SKILL_FAISS_SITE", DEFAULT_FAISS_SITE).strip()
        if configured:
            fallback = Path(configured).expanduser()
            if fallback.is_dir() and str(fallback) not in sys.path:
                sys.path.append(str(fallback))
        try:
            return importlib.import_module("faiss")
        except ImportError as error:
            raise RuntimeError("FAISS is unavailable; set JAVA_SKILL_FAISS_SITE to a compatible existing package") from error


def _write_faiss(path: Path, ids: np.ndarray, vectors: np.ndarray, dimension: int) -> None:
    faiss = _load_faiss()
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(int(dimension)))
    if len(ids):
        index.add_with_ids(vectors, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="api_vectors.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        faiss.write_index(index, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


IndexWriter = Callable[[Path, np.ndarray, np.ndarray, int], None]


def _require_faiss() -> None:
    _load_faiss()


def update_repository_index(
    repo: Path,
    state_dir: Path,
    embedder: Any,
    *,
    ast: JavaAst | None = None,
    full: bool = False,
    batch_size: int = 16,
    min_frequency: int = MIN_VECTOR_FREQUENCY,
    index_writer: Optional[IndexWriter] = None,
) -> dict[str, Any]:
    parser = ast or JavaAst(cache_dir=state_dir / "parser-cache")
    database_path = state_dir / "api_metadata.sqlite3"
    index_path = state_dir / "api_vectors.faiss"
    if index_writer is None:
        _require_faiss()
    writer = index_writer or _write_faiss
    database = _connect(database_path)
    try:
        metadata = _meta(database)
        head = _head(repo)
        first = metadata.get("schema_version") != SCHEMA_VERSION
        full_scan = full or first
        paths = discover_java_files(repo, state_dir)
        current = set(paths)
        stored = dict(database.execute("SELECT path,content_hash FROM files"))
        deleted = sorted(set(stored) - current)
        candidates = current if full_scan else ((_candidates(repo, metadata.get("git_head", ""), head) | (current - set(stored))) & current)
        changed: list[str] = []
        hashes: dict[str, str] = {}
        for path in sorted(candidates):
            raw = (repo / path).read_bytes()
            hashes[path] = _sha(raw)
            if full_scan or stored.get(path) != hashes[path]:
                changed.append(path)

        database.execute("BEGIN")
        _set_meta(database, faiss_status="stale")
        for path in deleted:
            database.execute("DELETE FROM files WHERE path=?", (path,))
        parse_errors: dict[str, str] = {}
        for path in changed:
            source = (repo / path).read_text(encoding="utf-8", errors="replace")
            records, calls, error = extract_java_apis(path, source, parser)
            if error:
                parse_errors[path] = error
            database.execute("DELETE FROM files WHERE path=?", (path,))
            database.execute("INSERT INTO files VALUES(?,?,?,?)", (path, hashes[path], error, _now()))
            for item in records:
                database.execute(
                    """INSERT INTO apis(api_id,path,package,module,qualified_name,name,api_type,signature,
                       docstring,source,owner_class,direct_parents,indirect_parents,arity,start_line,end_line,content_hash)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        item["api_id"], item["path"], item["package"], item["module"], item["qualified_name"],
                        item["name"], item["api_type"], item["signature"], item["docstring"], item["source"],
                        item["owner_class"], json.dumps(item["direct_parents"]), json.dumps(item["indirect_parents"]),
                        item["arity"], item["start_line"], item["end_line"], _sha(item["source"].encode()),
                    ),
                )
            for call in calls:
                database.execute(
                    "INSERT OR IGNORE INTO raw_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        call["caller_api_id"], call["path"], call["package"], call["owner_class"], call["line"],
                        call["name"], call["receiver"], call["receiver_type"], call["argument_count"],
                        int(call["constructor"]), call["expression"], json.dumps(call["imports"]),
                    ),
                )
        _resolve_edges(database)
        model_changed = metadata.get("embedder_fingerprint", "") not in {"", embedder.fingerprint}
        if model_changed:
            database.execute("UPDATE apis SET vector_id=NULL,embedding=NULL,embedding_dim=NULL")
        database.execute(
            "UPDATE apis SET vector_id=NULL,embedding=NULL,embedding_dim=NULL WHERE usage_frequency<? OR api_type NOT IN ('method','constructor')",
            (min_frequency,),
        )
        rows = list(database.execute(
            "SELECT api_id,source FROM apis WHERE usage_frequency>=? AND api_type IN ('method','constructor') AND embedding IS NULL ORDER BY api_id",
            (min_frequency,),
        ))
        if rows:
            vectors = embedder.encode([" ".join(source.split()) for _, source in rows], batch_size=batch_size)
            if vectors.shape != (len(rows), int(embedder.dimension)):
                raise RuntimeError(f"Unexpected CodeSage vector shape: {vectors.shape}")
            vectors = vectors.astype(np.float32, copy=False)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), np.finfo(np.float32).eps)
            for (api_id, _), vector in zip(rows, vectors):
                database.execute(
                    "UPDATE apis SET vector_id=?,embedding=?,embedding_dim=? WHERE api_id=?",
                    (_vector_id(api_id), vector.tobytes(), int(vector.shape[0]), api_id),
                )
        _set_meta(
            database,
            schema_version=SCHEMA_VERSION,
            initialized_at=metadata.get("initialized_at", _now()),
            updated_at=_now(),
            git_head=head,
            min_vector_frequency=min_frequency,
            embedder_fingerprint=embedder.fingerprint,
            embedder_config=embedder.config(),
        )
        database.commit()
        vector_rows = list(database.execute(
            "SELECT vector_id,embedding,embedding_dim FROM apis WHERE vector_id IS NOT NULL ORDER BY vector_id"
        ))
        ids = np.asarray([row[0] for row in vector_rows], dtype=np.int64)
        vectors = (
            np.stack([np.frombuffer(row[1], dtype=np.float32, count=row[2]) for row in vector_rows])
            if vector_rows else np.empty((0, int(embedder.dimension)), dtype=np.float32)
        )
        writer(index_path, ids, vectors, int(embedder.dimension))
        database.execute("BEGIN")
        _set_meta(database, faiss_status="ready", faiss_updated_at=_now())
        database.commit()
        manifest = {
            "mode": "full" if full_scan else "incremental",
            "repository": str(repo),
            "git_head": head,
            "changed_files": changed,
            "deleted_files": deleted,
            "api_count": database.execute("SELECT COUNT(*) FROM apis").fetchone()[0],
            "call_edge_count": database.execute("SELECT COUNT(*) FROM call_edges").fetchone()[0],
            "vector_api_count": len(vector_rows),
            "min_vector_frequency": min_frequency,
            "parse_errors": parse_errors,
            "model_changed": model_changed,
        }
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "last_update.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest
    except Exception:
        database.rollback()
        raise
    finally:
        database.close()


def query_text(signature: str, description: str) -> str:
    return f"{signature.strip()}\n\n{description.strip()}"


def search_index(state_dir: Path, embedder: Any, signature: str, description: str, top_k: int = 50) -> dict[str, Any]:
    faiss = _load_faiss()
    database_path = state_dir / "api_metadata.sqlite3"
    index_path = state_dir / "api_vectors.faiss"
    if not database_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("Java API index is not initialized")
    database = sqlite3.connect(database_path)
    try:
        metadata = dict(database.execute("SELECT key,value FROM meta"))
        if metadata.get("faiss_status") != "ready" or metadata.get("embedder_fingerprint") != embedder.fingerprint:
            raise RuntimeError("SQLite/FAISS does not match the requested CodeSage model; run update")
        query = query_text(signature, description)
        vector = embedder.encode([query], batch_size=1).astype(np.float32, copy=False)
        vector /= np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), np.finfo(np.float32).eps)
        index = faiss.read_index(str(index_path))
        scores, ids = index.search(vector, max(1, top_k))
        columns = ("api_id", "api_type", "signature", "docstring", "source", "owner_class", "package", "path", "qualified_name", "usage_frequency", "arity")
        candidates = []
        for rank, (vector_id, score) in enumerate(zip(ids[0], scores[0]), 1):
            if vector_id < 0:
                continue
            row = database.execute(
                "SELECT api_id,api_type,signature,docstring,source,owner_class,package,path,qualified_name,usage_frequency,arity FROM apis WHERE vector_id=?",
                (int(vector_id),),
            ).fetchone()
            if row:
                candidates.append({**dict(zip(columns, row)), "raw_rank": rank, "score": float(score)})
        return {"query": {"method_signature": signature, "method_description": description, "text": query}, "top_k": top_k, "candidates": candidates}
    finally:
        database.close()


def _load_embedder(args: argparse.Namespace) -> Any:
    return DeterministicTestEmbedder() if args.embedder == "deterministic-test" else CodeSageEmbedder(args.model_path, args.dtype, args.device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "update", "search"):
        item = sub.add_parser(command)
        item.add_argument("--repo", required=True)
        item.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
        if command != "status":
            item.add_argument("--embedder", choices=("codesage", "deterministic-test"), default="codesage")
            item.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
            item.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
            item.add_argument("--device", default="auto")
        if command == "update":
            item.add_argument("--full", action="store_true")
            item.add_argument("--batch-size", type=int, default=16)
            item.add_argument("--min-frequency", type=int, default=MIN_VECTOR_FREQUENCY)
        if command == "search":
            item.add_argument("--signature", required=True)
            item.add_argument("--description", required=True)
            item.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    repo = _resolve_repo(args.repo)
    state_dir = _state_dir(repo, args.state_dir)
    if args.command == "status":
        database_path = state_dir / "api_metadata.sqlite3"
        if not database_path.is_file():
            result = {"initialized": False, "required_mode": "full", "repository": str(repo)}
        else:
            database = sqlite3.connect(database_path)
            metadata = dict(database.execute("SELECT key,value FROM meta"))
            result = {
                "initialized": True,
                "required_mode": "incremental",
                "repository": str(repo),
                "indexed_git_head": metadata.get("git_head", ""),
                "current_git_head": _head(repo),
                "faiss_status": metadata.get("faiss_status", "missing"),
                "api_count": database.execute("SELECT COUNT(*) FROM apis").fetchone()[0],
                "vector_api_count": database.execute("SELECT COUNT(*) FROM apis WHERE vector_id IS NOT NULL").fetchone()[0],
            }
            database.close()
    elif args.command == "update":
        result = update_repository_index(
            repo,
            state_dir,
            _load_embedder(args),
            full=args.full,
            batch_size=max(1, args.batch_size),
            min_frequency=max(0, args.min_frequency),
        )
    else:
        result = search_index(state_dir, _load_embedder(args), args.signature, args.description, max(1, args.top_k))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "discover_java_files",
    "extract_java_apis",
    "is_core_java",
    "query_text",
    "search_index",
    "update_repository_index",
]
