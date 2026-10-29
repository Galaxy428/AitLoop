#!/usr/bin/env python3
"""Strict Java judge-v1 full-Top30 reranking contract."""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence


def _unique(rows: Sequence[Mapping[str, Any]], limit: int = 50) -> list[dict[str, Any]]:
    result, seen = [], set()
    for raw in rows:
        row = dict(raw); api_id = str(row.get("api_id", ""))
        if api_id and api_id not in seen:
            seen.add(api_id); result.append(row)
        if len(result) >= limit: break
    return result


def build_rerank_prompt(task_id: str, target_signature: str, description: str,
                        candidates: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    displayed = _unique(candidates, 30)
    random.Random(int(hashlib.sha256(task_id.encode()).hexdigest()[:16], 16)).shuffle(displayed)
    numbered = [{**row, "candidate_number": f"C{index}"} for index, row in enumerate(displayed, 1)]
    payload = [
        {
            **{key: row.get(key, "") for key in (
                "candidate_number", "api_type", "signature", "docstring", "owner_class", "package", "usage_frequency"
            )},
            "source_head": str(row.get("source", ""))[:180],
        }
        for row in numbered
    ]
    prompt = f"""Judge which repository APIs the target Java method is likely to call directly.

Target signature: {target_signature}
Behavior: {description}

Check receiver/class compatibility, arguments, return value, state changes, exceptions, package context, and direct-call likelihood. Candidate numbers are deterministically shuffled and do not reveal CodeSage rank.

Candidates:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return JSON only: {{"selected": ["C1", "C2"]}}. Return every displayed candidate exactly once in final best-first order.
"""
    return prompt, numbered


def parse_rerank_response(text: str, displayed: Sequence[Mapping[str, Any]],
                          raw_candidates: Sequence[Mapping[str, Any]], limit: int = 30) -> dict[str, Any]:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        payload = json.loads(clean); selected = payload.get("selected", []) if isinstance(payload, dict) else []
    except json.JSONDecodeError:
        selected = []
    by_number = {str(row.get("candidate_number")): str(row.get("api_id")) for row in displayed}
    chosen = []
    for number in selected:
        api_id = by_number.get(str(number), "")
        if api_id and api_id not in chosen:
            chosen.append(api_id)
        if len(chosen) >= limit: break
    raw_ids = [str(row.get("api_id")) for row in _unique(raw_candidates) if row.get("api_id")]
    order = chosen + [api_id for api_id in raw_ids if api_id not in chosen]
    return {"parsed": bool(chosen), "selected_numbers": [x for x in selected if str(x) in by_number][:limit],
            "reranked_api_ids": order}
