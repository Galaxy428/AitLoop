#!/usr/bin/env python3
"""Generic entrypoint: build full and HF2 API indexes from an arbitrary Python Git repository."""

from __future__ import annotations

import argparse
import json

import python_api_index as indexlib
from codesage_embedder import CodeSageEmbedder, DEFAULT_MODEL_PATH, DeterministicTestEmbedder
from repository_index_builder import build_repository_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Absolute Git repository root")
    parser.add_argument("--target-file", required=True, help="Repository-relative target Python file")
    parser.add_argument("--target-signature", required=True)
    parser.add_argument("--state-dir", default=indexlib.DEFAULT_STATE_DIR)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedder", choices=("codesage", "deterministic-test"), default="codesage")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.min_frequency < 1 or args.batch_size < 1:
        parser.error("frequency and batch values must be positive")
    repo = indexlib._resolve_repo(args.repo)
    state_dir = indexlib._state_dir(repo, args.state_dir)
    embedder = (
        DeterministicTestEmbedder()
        if args.embedder == "deterministic-test"
        else CodeSageEmbedder(args.model_path, args.dtype, args.device)
    )
    result = build_repository_index(
        repo=repo,
        state_dir=state_dir,
        target_file=args.target_file,
        target_signature=args.target_signature,
        embedder=embedder,
        min_frequency=args.min_frequency,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
