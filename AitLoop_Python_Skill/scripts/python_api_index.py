#!/usr/bin/env python3
"""为真实 Python Git 仓库维护 SQLite API 元数据、调用关系和 FAISS 索引。"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from codesage_embedder import CodeSageEmbedder, DEFAULT_MODEL_PATH, DeterministicTestEmbedder

SCHEMA_VERSION = "2"
DEFAULT_STATE_DIR = ".codex/python-api-completion/index"
MIN_VECTOR_FREQUENCY = 2
EXCLUDED_PARTS = {
    ".git", ".hg", ".svn", ".tox", ".nox", ".venv", "venv", "env",
    "__pycache__", "tests", "test", "testing", "docs", "doc", "build", "dist",
    "site-packages", "node_modules", ".mypy_cache", ".pytest_cache",
}
EXCLUDED_FILES = {"setup.py", "conftest.py"}


@dataclass(frozen=True)
class APIRecord:
    api_id: str
    path: str
    package: str
    module: str
    qualified_name: str
    name: str
    api_type: str
    signature: str
    docstring: str
    source: str
    owner_class: str
    direct_parents: tuple[str, ...]
    indirect_parents: tuple[str, ...]
    start_line: int
    end_line: int
    content_hash: str


@dataclass(frozen=True)
class RawCall:
    caller_api_id: str
    path: str
    module: str
    owner_class: str
    line: int
    expression: str
    imports: Mapping[str, str]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _module(path: str) -> str:
    parts = list(Path(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _api_id(path: str, qualified_name: str, api_type: str, ordinal: int) -> str:
    raw = f"{path}\0{qualified_name}\0{api_type}\0{ordinal}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _vector_id(api_id: str) -> int:
    return int.from_bytes(hashlib.sha256(api_id.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def _source(lines: Sequence[str], node: ast.AST, include_decorators: bool = True) -> tuple[str, int, int]:
    starts = [int(getattr(node, "lineno", 1))]
    if include_decorators:
        starts.extend(int(getattr(item, "lineno", starts[0])) for item in getattr(node, "decorator_list", []))
    start = min(starts)
    end = int(getattr(node, "end_lineno", start))
    return "".join(lines[start - 1 : end]).rstrip(), start, end


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef, owner: str = "") -> str:
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    if owner:
        return f"{owner}.{node.name}({ast.unparse(node.args)}){returns}"
    return f"{prefix}def {node.name}({ast.unparse(node.args)}){returns}"


def _parents(classes: Mapping[str, tuple[str, ...]], class_name: str) -> tuple[str, ...]:
    direct = classes.get(class_name, ())
    result: list[str] = []

    def visit(name: str, trail: set[str]) -> None:
        short = name.rsplit(".", 1)[-1]
        if short in trail:
            return
        for parent in classes.get(short, ()):
            if parent not in direct and parent not in result:
                result.append(parent)
            visit(parent, trail | {short})

    for parent in direct:
        visit(parent, {class_name})
    return tuple(result)


def _is_empty_class(node: ast.ClassDef) -> bool:
    for item in node.body:
        if isinstance(item, ast.Pass):
            continue
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and (
            isinstance(item.value.value, str) or item.value.value is Ellipsis
        ):
            continue
        return False
    return True


def _imports(tree: ast.Module, module: str) -> dict[str, str]:
    result: dict[str, str] = {}
    package_parts = module.split(".")[:-1]
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                result[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            base_parts = package_parts[: max(0, len(package_parts) - max(0, node.level - 1))] if node.level else []
            base = ".".join([*base_parts, node.module or ""]).strip(".") if node.level else (node.module or "")
            for alias in node.names:
                if alias.name != "*":
                    result[alias.asname or alias.name] = ".".join(filter(None, (base, alias.name)))
    return result


class _Calls(ast.NodeVisitor):
    def __init__(self) -> None:
        self.root_seen = False
        self.calls: list[tuple[int, str]] = []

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

    def visit_Call(self, node: ast.Call) -> None:
        try:
            expression = ast.unparse(node.func)
        except Exception:
            expression = ""
        if expression:
            self.calls.append((int(getattr(node, "lineno", 0)), expression))
        self.generic_visit(node)


def extract_python_apis(path: str, source: str) -> tuple[list[APIRecord], list[RawCall], str]:
    """提取研究阶段定义的 API 范围，并对 async 做同构支持。"""
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        return [], [], f"{type(exc).__name__}: {exc}"
    module = _module(path)
    package = module
    lines = source.splitlines(keepends=True)
    import_map = _imports(tree, module)
    class_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    classes = {node.name: tuple(ast.unparse(base) for base in node.bases) for node in class_nodes}
    records: list[APIRecord] = []
    nodes: dict[str, ast.AST] = {}
    counts: dict[tuple[str, str], int] = {}

    def add(node: ast.AST, qualified: str, name: str, api_type: str, signature: str, owner: str = "", doc: str = "") -> None:
        key = (qualified, api_type)
        ordinal = counts.get(key, 0)
        counts[key] = ordinal + 1
        identity = _api_id(path, qualified, api_type, ordinal)
        code, start, end = _source(lines, node, include_decorators=api_type.endswith("method") or "function" in api_type)
        direct = classes.get(owner, ()) if owner else ()
        record = APIRecord(
            identity, path, package, module, qualified, name, api_type, signature,
            doc, code, owner, direct, _parents(classes, owner) if owner else (),
            start, end, _sha(code.encode()),
        )
        records.append(record)
        nodes[identity] = node

    def add_class(node: ast.ClassDef, prefix: tuple[str, ...] = ()) -> None:
        owner_qualified = ".".join((*prefix, node.name))
        if _is_empty_class(node):
            add(node, owner_qualified, node.name, "empty_class", f"{node.name} pass", node.name, ast.get_docstring(node, clean=True) or "")
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "async_class_method" if isinstance(item, ast.AsyncFunctionDef) else "class_method"
                qualified = f"{owner_qualified}.{item.name}"
                add(item, qualified, item.name, kind, _function_signature(item, node.name), node.name, ast.get_docstring(item, clean=True) or "")
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        qualified = f"{owner_qualified}.{target.id}"
                        add(item, qualified, target.id, "class_variable", f"{node.name}.{target.id}", node.name)
            elif isinstance(item, ast.ClassDef):
                add_class(item, (*prefix, node.name))
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in {"__init__", "__new__"}:
                allowed_receivers = {"self"} if item.name == "__init__" else {"instance", "obj", "self", "cls"}
                seen: set[str] = set()
                for child in ast.walk(item):
                    targets = child.targets if isinstance(child, ast.Assign) else ([child.target] if isinstance(child, ast.AnnAssign) else [])
                    for target in targets:
                        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in allowed_receivers:
                            if target.attr in seen:
                                continue
                            seen.add(target.attr)
                            qualified = f"{owner_qualified}.{target.attr}"
                            add(child, qualified, target.attr, "instance_variable", f"{node.name}.{target.attr}", node.name)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_module_function" if isinstance(node, ast.AsyncFunctionDef) else "module_function"
            add(node, node.name, node.name, kind, _function_signature(node), doc=ast.get_docstring(node, clean=True) or "")
        elif isinstance(node, ast.ClassDef):
            add_class(node)

    raw_calls: list[RawCall] = []
    for record in records:
        node = nodes[record.api_id]
        if record.api_type not in {"module_function", "async_module_function", "class_method", "async_class_method"}:
            continue
        visitor = _Calls()
        visitor.visit(node)
        raw_calls.extend(
            RawCall(record.api_id, path, module, record.owner_class, line, expression, import_map)
            for line, expression in visitor.calls
        )
    return records, raw_calls, ""


def is_core_python(path: str) -> bool:
    value = Path(path)
    parts = {part.lower() for part in value.parts}
    return value.suffix == ".py" and not (parts & EXCLUDED_PARTS) and value.name.lower() not in EXCLUDED_FILES


def _git(repo: Path, *args: str, allow_failure: bool = False) -> list[str]:
    result = subprocess.run(["git", "-C", str(repo), *args], text=True, capture_output=True, check=False)
    if result.returncode and not allow_failure:
        raise RuntimeError(f"git {' '.join(args)} 失败: {result.stderr.strip()}")
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def _head(repo: Path) -> str:
    values = _git(repo, "rev-parse", "HEAD", allow_failure=True)
    return values[0] if values else ""


def _resolve_repo(value: str) -> Path:
    repo = Path(value).expanduser().resolve()
    roots = _git(repo, "rev-parse", "--show-toplevel")
    if not roots or Path(roots[0]).resolve() != repo:
        raise ValueError(f"--repo 必须是 Git 工作树绝对根目录: {roots[0] if roots else repo}")
    return repo


def _state_dir(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    path = path.resolve() if path.is_absolute() else (repo / path).resolve()
    path.relative_to(repo)
    return path


def discover_python_files(repo: Path, state_dir: Path) -> list[str]:
    excluded_prefix = state_dir.relative_to(repo).as_posix().rstrip("/") + "/"
    values = _git(repo, "ls-files", "-co", "--exclude-standard", "--", "*.py")
    return sorted({path for path in values if is_core_python(path) and not path.startswith(excluded_prefix)})


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, content_hash TEXT NOT NULL, parse_error TEXT NOT NULL, indexed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS apis(
 api_id TEXT PRIMARY KEY, path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
 package TEXT NOT NULL, module TEXT NOT NULL, qualified_name TEXT NOT NULL, name TEXT NOT NULL,
 api_type TEXT NOT NULL, signature TEXT NOT NULL, docstring TEXT NOT NULL, source TEXT NOT NULL,
 owner_class TEXT NOT NULL, direct_parents TEXT NOT NULL, indirect_parents TEXT NOT NULL,
 start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, content_hash TEXT NOT NULL,
 usage_frequency INTEGER NOT NULL DEFAULT 0, vector_id INTEGER UNIQUE, embedding BLOB, embedding_dim INTEGER
);
CREATE TABLE IF NOT EXISTS raw_calls(
 caller_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE, path TEXT NOT NULL,
 module TEXT NOT NULL, owner_class TEXT NOT NULL, line INTEGER NOT NULL, expression TEXT NOT NULL,
 imports_json TEXT NOT NULL, PRIMARY KEY(caller_api_id,line,expression)
);
CREATE TABLE IF NOT EXISTS call_edges(
 caller_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE,
 callee_api_id TEXT NOT NULL REFERENCES apis(api_id) ON DELETE CASCADE,
 line INTEGER NOT NULL, expression TEXT NOT NULL, PRIMARY KEY(caller_api_id,callee_api_id,line,expression)
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_api_name ON apis(name);
CREATE INDEX IF NOT EXISTS idx_api_path ON apis(path);
CREATE INDEX IF NOT EXISTS idx_edges_callee ON call_edges(callee_api_id);
"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


def _meta(db: sqlite3.Connection) -> dict[str, str]:
    return dict(db.execute("SELECT key,value FROM meta"))


def _set_meta(db: sqlite3.Connection, **values: Any) -> None:
    db.executemany(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        [(key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) for key, value in values.items()],
    )


def _write_faiss(path: Path, ids: np.ndarray, vectors: np.ndarray, dimension: int) -> None:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("缺少 FAISS；请安装 faiss-cpu 或 faiss-gpu") from exc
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


def _require_faiss() -> None:
    try:
        import faiss  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("缺少 FAISS；请先在执行环境安装 faiss-cpu 或 faiss-gpu，索引尚未修改") from exc


def exact_query_contract(
    func_name: str, docstring_brief: str, docstring_detail: str
) -> dict[str, str]:
    func_name = str(func_name)
    docstring_brief = str(docstring_brief)
    docstring_detail = str(docstring_detail)
    text = func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail
    return {
        "func_name": func_name,
        "docstring_brief": docstring_brief,
        "docstring_detail": docstring_detail,
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def search_index(
    state_dir: Path,
    embedder: Any,
    func_name: str,
    docstring_brief: str,
    docstring_detail: str,
    top_k: int = 50,
) -> dict[str, Any]:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("缺少 FAISS，无法检索") from exc
    db = _connect(state_dir / "api_metadata.sqlite3")
    try:
        metadata = _meta(db)
        if metadata.get("faiss_status") != "ready" or metadata.get("embedder_fingerprint") != embedder.fingerprint:
            raise RuntimeError("SQLite/FAISS 与当前 CodeSage 不一致，请重新 build 或 import")
        query = exact_query_contract(func_name, docstring_brief, docstring_detail)
        vector = embedder.encode([query["text"]], batch_size=1).astype(np.float32, copy=False)
        index = faiss.read_index(str(state_dir / "api_vectors.faiss"))
        scores, ids = index.search(vector, max(1, top_k))
        candidates = []
        columns = ("api_id", "api_type", "signature", "docstring", "source", "owner_class", "package", "path", "qualified_name", "usage_frequency")
        for rank, (vector_id, score) in enumerate(zip(ids[0], scores[0]), 1):
            if vector_id < 0:
                continue
            row = db.execute(
                "SELECT api_id,api_type,signature,docstring,source,owner_class,package,path,qualified_name,usage_frequency FROM apis WHERE vector_id=?",
                (int(vector_id),),
            ).fetchone()
            if row:
                candidates.append({**dict(zip(columns, row)), "raw_rank": rank, "score": float(score)})
        return {"query": query, "top_k": top_k, "candidates": candidates}
    finally:
        db.close()


def _load_embedder(args: argparse.Namespace) -> Any:
    return DeterministicTestEmbedder() if args.embedder == "deterministic-test" else CodeSageEmbedder(args.model_path, args.dtype, args.device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "search"):
        item = sub.add_parser(command)
        item.add_argument("--repo", required=True)
        item.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
        if command == "search":
            item.add_argument("--embedder", choices=("codesage", "deterministic-test"), default="codesage")
            item.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
            item.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
            item.add_argument("--device", default="auto")
        if command == "search":
            item.add_argument("--query-json", type=Path)
            item.add_argument("--func-name")
            item.add_argument("--docstring-brief")
            item.add_argument("--docstring-detail")
            item.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    repo = _resolve_repo(args.repo)
    state_dir = _state_dir(repo, args.state_dir)
    if args.command == "status":
        database = state_dir / "api_metadata.sqlite3"
        if not database.is_file():
            result = {"initialized": False, "required_mode": "full", "repository": str(repo)}
        else:
            db = _connect(database)
            metadata = _meta(db)
            result = {
                "initialized": True,
                "required_mode": "incremental",
                "repository": str(repo),
                "indexed_git_head": metadata.get("git_head", ""),
                "current_git_head": _head(repo),
                "faiss_status": metadata.get("faiss_status", "missing"),
                "index_origin": metadata.get("index_origin", ""),
                "instance_id": metadata.get("instance_id", ""),
                "target_file": metadata.get("target_file", ""),
                "target_name": metadata.get("target_name", ""),
                "effective_min_overlap": metadata.get("effective_min_overlap", ""),
                "min_vector_frequency": metadata.get("min_vector_frequency", ""),
                "embedder_fingerprint": metadata.get("embedder_fingerprint", ""),
                "api_count": db.execute("SELECT COUNT(*) FROM apis").fetchone()[0],
                "vector_api_count": db.execute("SELECT COUNT(*) FROM apis WHERE vector_id IS NOT NULL").fetchone()[0],
            }
            db.close()
    else:
        _require_faiss()
        if args.query_json is not None:
            supplied = json.loads(args.query_json.read_text(encoding="utf-8"))
            query = exact_query_contract(
                supplied.get("func_name", ""),
                supplied.get("docstring_brief", ""),
                supplied.get("docstring_detail", ""),
            )
            if supplied != query:
                raise ValueError(
                    "--query-json must exactly contain func_name, docstring_brief, "
                    "docstring_detail, text, and sha256"
                )
            if any(
                value is not None
                for value in (args.func_name, args.docstring_brief, args.docstring_detail)
            ):
                raise ValueError("Do not combine --query-json with direct query fields")
        else:
            if any(
                value is None
                for value in (args.func_name, args.docstring_brief, args.docstring_detail)
            ):
                raise ValueError(
                    "Provide --query-json or all of --func-name, --docstring-brief, "
                    "and --docstring-detail"
                )
            query = exact_query_contract(
                args.func_name, args.docstring_brief, args.docstring_detail
            )
        result = search_index(
            state_dir,
            _load_embedder(args),
            query["func_name"],
            query["docstring_brief"],
            query["docstring_detail"],
            max(1, args.top_k),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["APIRecord", "RawCall", "discover_python_files", "exact_query_contract", "extract_python_apis", "is_core_python", "search_index"]
