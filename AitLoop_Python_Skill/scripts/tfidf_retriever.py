"""Efficient TF-IDF retrieval for semantic H1 API-reimplementation evidence."""

from __future__ import annotations

import ast
import keyword
import math
import re
import textwrap
from collections import Counter
from typing import Any, Dict, Iterable, Mapping


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_STOP_WORDS = {
    "self", "cls", "true", "false", "none", "def", "class", "return",
    "if", "else", "elif", "for", "while", "try", "except", "finally",
    "with", "from", "import", "as", "in", "is", "not", "and", "or",
    "lambda", "yield", "raise", "pass", "break", "continue", "async", "await",
    "the", "a", "an", "to", "of", "this", "that", "it", "be", "by", "on",
    "at", "into", "using", "used", "use",
}


def _split_words(text: str) -> list[str]:
    result: list[str] = []
    for raw in _WORD_RE.findall(str(text or "")):
        snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", raw)
        lowered = raw.lower().strip("_")
        if len(lowered) > 1 and lowered not in _STOP_WORDS and not keyword.iskeyword(lowered):
            result.append(lowered)
        for part in re.split(r"_+", snake):
            part = part.lower()
            if len(part) > 1 and part not in _STOP_WORDS and not keyword.iskeyword(part):
                result.append(part)
    return result


def _source_search_text(source: str) -> str:
    """Return source for the regex tokenizer without executing or parsing it."""
    return str(source or "")


def _api_text(api: Any) -> str:
    return "\n".join((
        str(getattr(api, "qualified_name", "") or ""),
        str(getattr(api, "name", "") or ""),
        str(getattr(api, "signature", "") or ""),
        str(getattr(api, "docstring", "") or ""),
        _source_search_text(str(getattr(api, "source_code", "") or "")),
    ))


def _query_text(code: str, target: Mapping[str, Any]) -> str:
    return "\n".join((
        str(target.get("signature", "") or ""),
        str(target.get("docstring", "") or ""),
        _source_search_text(code),
    ))


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _compact_ast_facts(source: str) -> Dict[str, Any]:
    calls: list[str] = []
    raises: list[str] = []
    returns: list[str] = []
    try:
        tree = ast.parse(textwrap.dedent(str(source or "")))
    except (IndentationError, SyntaxError, ValueError) as exc:
        return {
            "called_apis": [],
            "raises": [],
            "return_shape": "unknown",
            "ast_parse_error": f"{type(exc).__name__}: {exc}",
        }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name:
                calls.append(name)
        elif isinstance(node, ast.Raise) and node.exc is not None:
            raised = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = _call_name(raised)
            if name:
                raises.append(name)
        elif isinstance(node, ast.Return):
            if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
                returns.append("none")
            elif isinstance(node.value, ast.Call):
                returns.append("call")
            elif isinstance(node.value, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                returns.append("collection")
            elif isinstance(node.value, ast.Name):
                returns.append("name")
            elif isinstance(node.value, ast.Attribute):
                returns.append("attribute")
            else:
                returns.append(type(node.value).__name__.lower())
    return {
        "called_apis": list(dict.fromkeys(calls)),
        "raises": list(dict.fromkeys(raises)),
        "return_shape": "+".join(sorted(set(returns))) if returns else "implicit_none",
        "ast_parse_error": "",
    }


def _target_api_ids(catalog: Any) -> set[str]:
    return {
        str(getattr(api, "api_id", "") or "")
        for api in getattr(catalog, "target_identities", []) or []
        if str(getattr(api, "api_id", "") or "")
    }


def _tfidf_scores(query_tokens: Iterable[str], documents: list[Counter[str]]) -> list[float]:
    query = Counter(query_tokens)
    if not query or not documents:
        return [0.0] * len(documents)
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    count = len(documents)

    def idf(term: str) -> float:
        return math.log((count + 1.0) / (document_frequency.get(term, 0) + 1.0)) + 1.0

    query_weights = {
        term: (1.0 + math.log(freq)) * idf(term)
        for term, freq in query.items()
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values())) or 1.0
    scores: list[float] = []
    for document in documents:
        dot = 0.0
        norm = 0.0
        for term, freq in document.items():
            weight = (1.0 + math.log(freq)) * idf(term)
            norm += weight * weight
            dot += weight * query_weights.get(term, 0.0)
        scores.append(dot / (query_norm * (math.sqrt(norm) or 1.0)))
    return scores


def build_h1_tfidf_evidence(
    code: str,
    target: Mapping[str, Any],
    catalog: Any,
    *,
    top_k: int = 20,
    full_source_top_k: int = 5,
) -> Dict[str, Any]:
    """Retrieve repository APIs whose contract/source vocabulary matches the target code."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if full_source_top_k < 0 or full_source_top_k > top_k:
        raise ValueError("full_source_top_k must satisfy 0 <= full_source_top_k <= top_k")

    excluded_ids = _target_api_ids(catalog)
    excluded_objects = {id(api) for api in getattr(catalog, "target_identities", []) or []}
    apis = [
        api for api in getattr(catalog, "apis", []) or []
        if id(api) not in excluded_objects
        and str(getattr(api, "api_id", "") or "") not in excluded_ids
    ]
    document_tokens = [Counter(_split_words(_api_text(api))) for api in apis]
    query_tokens = _split_words(_query_text(code, target))
    scores = _tfidf_scores(query_tokens, document_tokens)
    ranked = sorted(
        ((score, str(getattr(api, "api_id", "") or ""), api) for score, api in zip(scores, apis)),
        key=lambda item: (-item[0], item[1]),
    )
    positive = [item for item in ranked if item[0] > 0.0][:top_k]
    candidates = []
    for rank, (score, api_id, api) in enumerate(positive, 1):
        source = str(getattr(api, "source_code", "") or "")
        candidates.append({
            "evidence_id": f"H1A{rank}",
            "api_id": api_id,
            "rank": rank,
            "tfidf_score": round(float(score), 8),
            "include_source_in_diagnosis": rank <= full_source_top_k,
            "qualified_name": str(getattr(api, "qualified_name", "") or ""),
            "name": str(getattr(api, "name", "") or ""),
            "kind": str(getattr(api, "kind", "") or ""),
            "signature": str(getattr(api, "signature", "") or ""),
            "module": str(getattr(api, "module", "") or ""),
            "owner": str(getattr(api, "owner", "") or ""),
            "file_path": str(getattr(api, "relative_path", "") or ""),
            "docstring": str(getattr(api, "docstring", "") or ""),
            "parameters": list(getattr(api, "parameters", []) or []),
            "required_parameters": list(getattr(api, "required_parameters", []) or []),
            "frequency": int(getattr(api, "frequency", 0) or 0),
            **_compact_ast_facts(source),
            # Stored for the repair stage. The diagnosis prompt selectively hides it.
            "source": source,
        })
    return {
        "strategy": "tfidf_semantic_api_retrieval",
        "query_fields": ["target_signature", "target_docstring", "generated_code"],
        "top_k": top_k,
        "full_source_top_k": full_source_top_k,
        "indexed_api_count": len(apis),
        "excluded_target_api_count": len(excluded_ids),
        "query_token_count": len(query_tokens),
        "candidate_count": len(candidates),
        "candidate_pool": candidates,
    }


__all__ = ["build_h1_tfidf_evidence"]
