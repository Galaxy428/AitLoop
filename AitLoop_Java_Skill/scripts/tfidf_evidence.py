#!/usr/bin/env python3
"""Build Java H1 evidence from the complete SQLite API catalog."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from tfidf_retriever import build_h1_tfidf_evidence


def build_h1_evidence(
    code: str,
    database: Path,
    target: Mapping[str, Any],
    top_k: int = 20,
    full_source_top_k: int = 5,
) -> dict[str, Any]:
    if not database.is_file():
        raise FileNotFoundError(f"Java API database missing: {database}")
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in connection.execute(
            """SELECT api_id,path,package,qualified_name,name,api_type,signature,docstring,
                      source,owner_class,direct_parents,indirect_parents,arity,usage_frequency
               FROM apis ORDER BY api_id"""
        )]
    finally:
        connection.close()
    return build_h1_tfidf_evidence(
        code,
        target,
        rows,
        top_k=top_k,
        full_source_top_k=full_source_top_k,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--target-json", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--full-source-top-k", type=int, default=5)
    args = parser.parse_args()
    target = json.loads(args.target_json.read_text(encoding="utf-8"))
    result = build_h1_evidence(
        args.code.read_text(encoding="utf-8"),
        args.database,
        target,
        args.top_k,
        args.full_source_top_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_h1_evidence"]
