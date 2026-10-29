#!/usr/bin/env python3
"""Search a Java SQLite/FAISS index using an immutable controller query JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

import java_api_index as indexlib
from codesage_embedder import CodeSageEmbedder, DEFAULT_MODEL_PATH, DeterministicTestEmbedder


def load_query(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = ("func_name", "docstring_brief", "docstring_detail", "text", "sha256")
    if any(not isinstance(payload.get(key), str) for key in required):
        raise ValueError("Query JSON is missing string contract fields")
    expected = payload["func_name"] + "\n\n" + payload["docstring_brief"] + "\n\n" + payload["docstring_detail"]
    if payload["text"] != expected:
        raise ValueError("Query text is not the exact three-field concatenation")
    if payload["sha256"] != hashlib.sha256(expected.encode()).hexdigest():
        raise ValueError("Query SHA-256 mismatch")
    return {key: payload[key] for key in required}


def search(state_dir: Path, embedder: object, query: dict[str, str], top_k: int) -> dict:
    database_path, index_path = state_dir / "api_metadata.sqlite3", state_dir / "api_vectors.faiss"
    if not database_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("Java API index is not initialized")
    db = sqlite3.connect(database_path)
    try:
        metadata = dict(db.execute("SELECT key,value FROM meta"))
        if metadata.get("faiss_status") != "ready" or metadata.get("embedder_fingerprint") != embedder.fingerprint:
            raise RuntimeError("SQLite/FAISS and requested CodeSage model do not match")
        vector = embedder.encode([query["text"]], batch_size=1).astype(np.float32, copy=False)
        vector /= np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), np.finfo(np.float32).eps)
        index = indexlib._load_faiss().read_index(str(index_path))
        scores, ids = index.search(vector, max(1, top_k))
        columns = ("api_id", "api_type", "signature", "docstring", "source", "owner_class",
                   "package", "path", "qualified_name", "usage_frequency", "arity")
        candidates = []
        for rank, (vector_id, score) in enumerate(zip(ids[0], scores[0]), 1):
            if vector_id < 0:
                continue
            row = db.execute(
                "SELECT api_id,api_type,signature,docstring,source,owner_class,package,path,qualified_name,usage_frequency,arity FROM apis WHERE vector_id=?",
                (int(vector_id),),
            ).fetchone()
            if row:
                candidates.append({**dict(zip(columns, row)), "raw_rank": rank, "score": float(score)})
        return {"query": query, "top_k": top_k, "candidates": candidates,
                "embedder_fingerprint": embedder.fingerprint}
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--state-dir", default=indexlib.DEFAULT_STATE_DIR)
    parser.add_argument("--query-json", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--embedder", choices=("codesage", "deterministic-test"), default="codesage")
    args = parser.parse_args()
    repo = indexlib._resolve_repo(args.repo)
    state = indexlib._state_dir(repo, args.state_dir)
    embedder = DeterministicTestEmbedder() if args.embedder == "deterministic-test" else CodeSageEmbedder(args.model_path, args.dtype, args.device)
    print(json.dumps(search(state, embedder, load_query(args.query_json), max(1, args.top_k)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
