#!/usr/bin/env python3
"""Build H1 TF-IDF evidence from the skill's SQLite API index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any, Mapping

from tfidf_retriever import build_h1_tfidf_evidence


def build_h1_evidence(code: str, database: Path, target: Mapping[str, Any],
                      top_k: int = 20, full_source_top_k: int = 5) -> dict[str, Any]:
    database = Path(database).resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute(
            "SELECT api_id, qualified_name, name, api_type, signature, module, "
            "owner_class, path, docstring, source, usage_frequency FROM apis ORDER BY api_id"
        )]
    target_id = str(target.get("api_id", "") or "")
    target_path = str(target.get("file_path", target.get("path", "")) or "")
    name = str(target.get("name") or target.get("qualified_name", "")).rsplit(".", 1)[-1]
    indexed_target = next((row for row in rows if row["api_id"] == target_id), None)
    if indexed_target:
        target_path, name = indexed_target["path"], indexed_target["name"]
    if not target_path or not name:
        raise ValueError("Provide an indexed target api_id or target path and name/qualified_name")
    target_path = Path(target_path).as_posix()
    apis, excluded = [], []
    for row in rows:
        api = SimpleNamespace(api_id=row["api_id"], qualified_name=row["qualified_name"],
                              name=row["name"], kind=row["api_type"], signature=row["signature"],
                              module=row["module"], owner=row["owner_class"], relative_path=row["path"],
                              docstring=row["docstring"], source_code=row["source"],
                              frequency=row["usage_frequency"])
        apis.append(api)
        if row["api_id"] == target_id or (Path(row["path"]).as_posix() == target_path and row["name"] == name):
            excluded.append(api)
    query_target = {**dict(target), "signature": target.get("signature", ""),
                    "docstring": target.get("docstring", target.get("function_description", ""))}
    evidence = build_h1_tfidf_evidence(code, query_target,
                                      SimpleNamespace(apis=apis, target_identities=excluded),
                                      top_k=top_k, full_source_top_k=full_source_top_k)
    evidence["catalog_source"] = "sqlite_current_worktree"
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--target-json", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--full-source-top-k", type=int, default=5)
    args = parser.parse_args()
    target = json.loads(Path(args.target_json).read_text(encoding="utf-8"))
    code = Path(args.code).read_text(encoding="utf-8")
    print(json.dumps(build_h1_evidence(code, Path(args.database), target,
                                       args.top_k, args.full_source_top_k), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
