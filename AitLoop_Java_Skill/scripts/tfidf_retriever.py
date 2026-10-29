#!/usr/bin/env python3
"""Identifier-aware TF-IDF retrieval shared by Java H1 evidence generation."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

STOPWORDS = {
    "a", "an", "and", "as", "at", "be", "boolean", "break", "byte", "case", "catch",
    "char", "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "false", "final", "finally", "float", "for", "if", "implements", "import",
    "in", "instanceof", "int", "interface", "is", "long", "native", "new", "null", "of",
    "on", "or", "package", "private", "protected", "public", "return", "short", "static",
    "strictfp", "super", "switch", "synchronized", "that", "the", "this", "throw", "throws",
    "to", "transient", "true", "try", "var", "void", "volatile", "while", "with",
}


def split_words(text: str) -> list[str]:
    values: list[str] = []
    for token in re.findall(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+", str(text or "")):
        token = token.replace("$", "_")
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", token).replace("_", " ").split()
        values.extend(piece.lower() for piece in pieces if len(piece) > 1 and piece.lower() not in STOPWORDS)
    return values


def _api_text(api: Mapping[str, Any]) -> str:
    return "\n".join(
        str(api.get(key, ""))
        for key in ("qualified_name", "name", "signature", "docstring", "package", "owner_class", "source")
    )


def _query_text(code: str, target: Mapping[str, Any]) -> str:
    return "\n".join(
        (
            str(target.get("signature", "")),
            str(target.get("docstring") or target.get("description") or target.get("method_description") or ""),
            code,
        )
    )


def _target_api_ids(target: Mapping[str, Any]) -> set[str]:
    values = {str(target.get("api_id", "")).strip()}
    values.update(str(value).strip() for value in target.get("api_ids", []) if value)
    return {value for value in values if value}


def _is_target(api: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
    if str(api.get("api_id", "")) in _target_api_ids(target):
        return True
    target_path = str(target.get("path") or target.get("file_path") or "").replace("\\", "/")
    api_path = str(api.get("path") or api.get("file_path") or "").replace("\\", "/")
    target_name = str(target.get("qualified_name") or target.get("name") or target.get("method") or "")
    api_name = str(api.get("qualified_name") or api.get("name") or "")
    return bool(target_path and target_name and api_path == target_path and api_name == target_name)


def _tfidf_scores(query_tokens: Iterable[str], documents: list[Counter[str]]) -> list[float]:
    query = Counter(query_tokens)
    count = len(documents)
    frequencies: Counter[str] = Counter()
    for document in documents:
        frequencies.update(document.keys())

    def idf(term: str) -> float:
        return math.log((1.0 + count) / (1.0 + frequencies.get(term, 0))) + 1.0

    def vector(values: Counter[str]) -> dict[str, float]:
        return {term: (1.0 + math.log(freq)) * idf(term) for term, freq in values.items() if freq > 0}

    query_vector = vector(query)
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    scores = []
    for document in documents:
        document_vector = vector(document)
        norm = math.sqrt(sum(value * value for value in document_vector.values()))
        dot = sum(query_vector.get(term, 0.0) * value for term, value in document_vector.items())
        scores.append(dot / (query_norm * norm) if query_norm and norm else 0.0)
    return scores


def build_h1_tfidf_evidence(
    code: str,
    target: Mapping[str, Any],
    catalog: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 20,
    full_source_top_k: int = 5,
) -> dict[str, Any]:
    if top_k < 1 or full_source_top_k < 0 or full_source_top_k > top_k:
        raise ValueError("invalid H1 TF-IDF limits")
    rows = [dict(api) for api in catalog if not _is_target(api, target)]
    documents = [Counter(split_words(_api_text(api))) for api in rows]
    scores = _tfidf_scores(split_words(_query_text(code, target)), documents)
    ranked = sorted(zip(rows, scores), key=lambda item: (-item[1], str(item[0].get("api_id", ""))))
    ranked = [(row, score) for row, score in ranked if score > 0][:top_k]
    pool: list[dict[str, Any]] = []
    diagnosis: list[dict[str, Any]] = []
    for index, (row, score) in enumerate(ranked, 1):
        item = dict(row)
        item["evidence_id"] = f"H1A{index}"
        item["tfidf_score"] = score
        item["source_in_prompt"] = index <= full_source_top_k
        pool.append(item)
        visible = dict(item)
        if not visible["source_in_prompt"]:
            visible.pop("source", None)
        diagnosis.append(visible)
    return {
        "strategy": "identifier-aware-tfidf",
        "query": _query_text(code, target),
        "candidate_pool": pool,
        "diagnosis_candidates": diagnosis,
        "top_k": top_k,
        "full_source_top_k": full_source_top_k,
    }


__all__ = ["build_h1_tfidf_evidence", "split_words"]
