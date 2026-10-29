#!/usr/bin/env python3
"""Rerank the retriever's Java Top30 with the Python-route judge-v1 policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Optional[Iterable[Any]] = None, *args: Any, **kwargs: Any) -> Iterable[Any]:
        return iterable if iterable is not None else []


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("java_llm_judge_v1")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def unique_candidate_apis(apis: Sequence[Mapping[str, Any]], limit: int = 30) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    seen = set()
    for api in list(apis or [])[:limit]:
        if not isinstance(api, Mapping):
            continue
        api_id = api.get("api_id")
        if not isinstance(api_id, str) or not api_id or api_id in seen:
            continue
        seen.add(api_id)
        result.append(dict(api))
    return result


class JavaLLMJudgeReranker:
    candidate_context_top_n = 30

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.35,
        max_retries: int = 3,
    ) -> None:
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.base_url = base_url
        self.temperature = float(temperature)
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = 2
        self.timeout = 90
        self.max_tokens = 16384

    def _get_client(self) -> Any:
        if not self.api_key:
            raise ValueError("Set LLM_API_KEY before a non-dry-run reranking call.")
        from openai import OpenAI

        return OpenAI(api_key=self.api_key, base_url=self.base_url)

    @staticmethod
    def _truncate(value: Any, limit: int) -> str:
        if value is None:
            return ""
        text = re.sub(r"\s+", " ", str(value)).strip()
        return text if len(text) <= limit else text[:limit] + "..."

    @staticmethod
    def _api_info(api: Mapping[str, Any]) -> Dict[str, Any]:
        if "api_class_function_signature" in api:
            prefix = "api_class_function"
            kind = "class_method"
        elif "api_class_variable_signature" in api:
            prefix = "api_class_variable"
            kind = "class_field"
        elif "api_single_function_signature" in api:
            prefix = "api_single_function"
            kind = "function"
        else:
            return {
                "kind": "unknown",
                "signature": "",
                "docstring": "",
                "source": "",
                "owner": "",
                "package": "",
                "parents": [],
                "frequency": api.get("frequency", ""),
            }
        return {
            "kind": kind,
            "signature": api.get(prefix + "_signature", ""),
            "docstring": api.get(prefix + "_docstring", ""),
            "source": api.get(prefix + "_source_code", ""),
            "owner": api.get(prefix + "_belong_class", "") if prefix != "api_single_function" else "N/A",
            "package": api.get(prefix + "_package", ""),
            "parents": api.get(prefix + "_direct_parents", []) or [],
            "frequency": api.get("frequency", ""),
        }

    @staticmethod
    def shuffled_display_candidates(
        instance_id: str, candidate_apis: Sequence[Mapping[str, Any]]
    ) -> Tuple[List[Tuple[int, int, Dict[str, Any]]], List[str]]:
        indices = list(range(len(candidate_apis)))
        seed = int(hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:16], 16)
        random.Random(seed).shuffle(indices)
        displayed: List[Tuple[int, int, Dict[str, Any]]] = []
        display_ids: List[str] = []
        for display_number, raw_index in enumerate(indices, start=1):
            api = dict(candidate_apis[raw_index])
            displayed.append((display_number, raw_index + 1, api))
            display_ids.append(str(api["api_id"]))
        return displayed, display_ids

    def build_prompt(
        self,
        instance_info: Mapping[str, Any],
        display_candidates: Sequence[Tuple[int, int, Mapping[str, Any]]],
    ) -> str:
        lines = [
            "You are an API direct-call reranking judge for one Java target method.",
            "Order candidate APIs by how likely they are to be directly used in the target implementation.",
            "CodeSage raw_rank is useful retrieval evidence, but you must independently judge target and API semantics.",
            "You may freely promote lower-ranked candidates or demote higher-ranked candidates when evidence supports it.",
            "The list is deterministically shuffled for presentation; candidate_number is not a ranking signal.",
            "",
            "Target method:",
            f"repository: {self._truncate(instance_info.get('repo', ''), 160)}",
            f"version: {self._truncate(instance_info.get('version', ''), 80)}",
            f"dependency_level: {self._truncate(instance_info.get('dependency_level', ''), 80)}",
            f"file_path: {self._truncate(instance_info.get('file_path', ''), 320)}",
            f"signature: {self._truncate(instance_info.get('func_name', 'Unknown method'), 500)}",
            f"brief_docstring: {self._truncate(instance_info.get('docstring_brief', ''), 800)}",
            f"detail_docstring: {self._truncate(instance_info.get('docstring_detail', ''), 1800)}",
            "",
            "Candidate APIs from CodeSage. candidate_number is a shuffled display id; raw_rank is the original rank.",
        ]
        for display_number, raw_rank, api in display_candidates:
            info = self._api_info(api)
            doc_limit = 180
            source_limit = 180
            parents = ", ".join(str(item) for item in info["parents"] if item)
            lines.extend(
                [
                    f"{display_number}. candidate_number={display_number}; raw_rank={raw_rank}; api_id={api.get('api_id', '')}",
                    f"   kind={info['kind']}; signature={self._truncate(info['signature'], 240)}",
                    f"   owner={self._truncate(info['owner'], 100)}; parents={self._truncate(parents, 140)}; package={self._truncate(info['package'], 180)}; frequency={info['frequency']}",
                    f"   doc={self._truncate(info['docstring'], doc_limit)}",
                ]
            )
            if source_limit:
                lines.append(f"   source_head={self._truncate(info['source'], source_limit)}")
        lines.extend(
            [
                "",
                "Judge direct-use likelihood:",
                "- Match behavior, Java receiver/owner, overload and parameters, return structure, state mutation, exceptions, and package context.",
                "- Distinguish APIs that are broadly related from methods or fields likely to be directly referenced.",
                "- Treat constructors, static methods, instance methods, inherited methods, and fields according to their real binding.",
                "- Do not copy the shuffled display order.",
                "",
                "Return one valid JSON object only, with no Markdown.",
                "Use integer candidate_number values only.",
                "top_candidate_numbers should list all 30 candidates in your final order.",
                '{"confidence":"high|medium|low","top_candidate_numbers":[3,1,7,2,5,4,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30],"promote_candidate_numbers":[3,7],"demote_candidate_numbers":[1],"short_rationale":"brief evidence"}',
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def parse_json_object(text: str) -> Dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            return {}
        cleaned = text.strip()
        cleaned = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if 0 <= start < end:
            cleaned = cleaned[start : end + 1]
        try:
            value = json.loads(cleaned)
        except Exception:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def numbers_to_api_ids(numbers: Any, display_api_ids: Sequence[str]) -> List[str]:
        if not isinstance(numbers, list):
            return []
        result: List[str] = []
        seen = set()
        for value in numbers:
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= number <= len(display_api_ids):
                api_id = display_api_ids[number - 1]
                if api_id not in seen:
                    seen.add(api_id)
                    result.append(api_id)
        return result

    @classmethod
    def number_list_from_text(cls, text: str, field: str, display_api_ids: Sequence[str]) -> List[str]:
        match = re.search(rf'"?{re.escape(field)}"?\s*:\s*\[([^\]]*)\]', text or "", re.I | re.S)
        if not match:
            return []
        return cls.numbers_to_api_ids(re.findall(r"\b(?:[1-9]|[12][0-9]|30)\b", match.group(1)), display_api_ids)

    @staticmethod
    def complete_with_raw_order(selected: Sequence[str], raw_order: Sequence[str]) -> List[str]:
        result: List[str] = []
        seen = set()
        allowed = set(raw_order)
        for api_id in list(selected) + list(raw_order):
            if api_id in allowed and api_id not in seen:
                seen.add(api_id)
                result.append(api_id)
        return result

    @staticmethod
    def positions(api_ids: Sequence[str], reference: Sequence[str]) -> List[int]:
        rank = {api_id: index for index, api_id in enumerate(reference, start=1)}
        return [rank[api_id] for api_id in api_ids if api_id in rank]

    def rerank_apis(
        self,
        instance_id: str,
        instance_info: Mapping[str, Any],
        recommended_apis: Sequence[Mapping[str, Any]],
    ) -> Tuple[List[str], Dict[str, Any]]:
        candidates = unique_candidate_apis(recommended_apis, 30)
        raw_ids = [api["api_id"] for api in candidates]
        if not raw_ids:
            return [], {"confidence": "low", "error": "no_candidates"}
        displayed, display_ids = self.shuffled_display_candidates(
            instance_id, candidates[: self.candidate_context_top_n]
        )
        display_to_raw = {number: raw_rank for number, raw_rank, _ in displayed}
        prompt = self.build_prompt(instance_info, displayed)
        client = self._get_client()
        for retry in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a Java API reranking judge. Return an evidence-based valid JSON object only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
                message = response.choices[0].message
                content = message.content or ""
                reasoning = getattr(message, "reasoning_content", None) or ""
                parse_source = content or reasoning
                parsed = self.parse_json_object(parse_source)
                top_ids = self.numbers_to_api_ids(parsed.get("top_candidate_numbers"), display_ids)
                if not top_ids:
                    top_ids = self.number_list_from_text(parse_source, "top_candidate_numbers", display_ids)
                promote_ids = self.numbers_to_api_ids(parsed.get("promote_candidate_numbers"), display_ids)
                demote_ids = self.numbers_to_api_ids(parsed.get("demote_candidate_numbers"), display_ids)
                reranked = self.complete_with_raw_order(top_ids, raw_ids) if top_ids else list(raw_ids)
                confidence = parsed.get("confidence", "medium")
                if confidence not in {"high", "medium", "low"}:
                    confidence = "medium"
                parsed.update(
                    {
                        "confidence": confidence,
                        "top_api_ids": top_ids,
                        "promote_api_ids": promote_ids,
                        "demote_api_ids": demote_ids,
                        "top_raw_ranks": self.positions(top_ids, raw_ids),
                        "display_to_raw_rank": display_to_raw,
                        "candidate_display_order": display_ids,
                        "applied_decision": "used_judge_order_then_raw_completion" if top_ids else "fallback_raw_invalid_empty_output",
                        "changed_from_raw": reranked != raw_ids,
                        "temperature": self.temperature,
                        "candidate_context_top_n": self.candidate_context_top_n,
                        "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
                        "finish_reason": getattr(response.choices[0], "finish_reason", None),
                        "raw_response_head": content[:1200],
                        "reasoning_response_head": reasoning[:1200],
                    }
                )
                return reranked, parsed
            except Exception as exc:
                LOGGER.warning("Model call failed for %s, retry %d/%d: %s", instance_id, retry + 1, self.max_retries, exc)
                if retry + 1 < self.max_retries:
                    time.sleep(self.retry_delay * (2**retry))
        return list(raw_ids), {
            "confidence": "low",
            "applied_decision": "fallback_raw_after_retries",
            "changed_from_raw": False,
            "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
            "error": "all_retries_failed",
        }


def load_inputs(
    recommendations_path: Path, humanevo_path: Path, ground_truth_path: Path
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    recommendations = {
        item["instance_id"]: unique_candidate_apis(item.get("recommended_apis", []), 30)
        for item in read_json(recommendations_path)
        if isinstance(item, dict) and isinstance(item.get("instance_id"), str)
    }
    humanevo = {
        item["instance_id"]: item
        for item in read_json(humanevo_path)
        if isinstance(item, dict) and isinstance(item.get("instance_id"), str)
    }
    ground_truth = {
        item["instance_id"]: item.get("matched_apis", [])
        for item in read_json(ground_truth_path)
        if isinstance(item, dict) and isinstance(item.get("instance_id"), str)
    }
    return recommendations, humanevo, ground_truth


def load_existing(path: Path) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    if not path.exists():
        return {}, {}
    try:
        rows = read_json(path)
    except Exception as exc:
        LOGGER.warning("Cannot resume from %s: %s", path, exc)
        return {}, {}
    rankings: Dict[str, List[str]] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("instance_id"), str):
            continue
        instance_id = row["instance_id"]
        ids = row.get("reranked_api_ids")
        if isinstance(ids, list):
            rankings[instance_id] = [item for item in ids if isinstance(item, str)]
        if isinstance(row.get("llm_judge_v1_metadata"), dict):
            metadata[instance_id] = row["llm_judge_v1_metadata"]
    return rankings, metadata


def save_results(
    path: Path,
    rankings: Mapping[str, Sequence[str]],
    metadata: Mapping[str, Mapping[str, Any]],
    recommendations: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    rows = []
    for instance_id in sorted(rankings):
        by_id = {api.get("api_id"): dict(api) for api in recommendations.get(instance_id, [])}
        ids = list(rankings[instance_id])
        rows.append(
            {
                "instance_id": instance_id,
                "llm_reranked_apis": [by_id[api_id] for api_id in ids if api_id in by_id],
                "reranked_api_ids": ids,
                "llm_judge_v1_metadata": dict(metadata.get(instance_id, {})),
            }
        )
    atomic_write_json(path, rows)


def evaluate(
    rankings: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, Sequence[Mapping[str, Any]]],
    full_library_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate with the same denominator used by the Python route.

    Relevant APIs are all gold APIs present in the instance's complete HF2 API
    library, not merely the gold APIs already retrieved in Top30. Therefore an
    instance with eligible gold APIs but no Top30 hit contributes zeros.
    """
    detailed = []
    for instance_id, ranking in rankings.items():
        truth = {
            api.get("api_id")
            for api in ground_truth.get(instance_id, [])
            if isinstance(api, Mapping) and isinstance(api.get("api_id"), str)
        }
        library_path = full_library_dir / f"{instance_id}_api_freq.json"
        try:
            library_data = read_json(library_path)
        except Exception:
            library_data = {}
        library_apis = library_data.get("apis_with_frequency", []) if isinstance(library_data, dict) else []
        library_ids = {
            api.get("api_id")
            for api in library_apis
            if isinstance(api, Mapping) and isinstance(api.get("api_id"), str) and api.get("api_id")
        }
        eligible_truth = truth.intersection(library_ids)
        if not eligible_truth:
            detailed.append(
                {
                    "instance_id": instance_id,
                    "is_evaluable": False,
                    "recall_at_1": None,
                    "recall_at_5": None,
                    "recall_at_10": None,
                    "recall_at_20": None,
                    "recall_at_30": None,
                    "recall_at_50": None,
                    "ap": None,
                    "mrr": None,
                    "reranked_api_ids": list(ranking),
                    "ground_truth_positions": [],
                    "ground_truth_count": len(truth),
                    "ground_truth_in_library_count": 0,
                    "library_size": len(library_ids),
                    "has_hit": False,
                }
            )
            continue
        positions = [index for index, api_id in enumerate(ranking, start=1) if api_id in eligible_truth]
        row: Dict[str, Any] = {
            "instance_id": instance_id,
            "is_evaluable": True,
            "reranked_api_ids": list(ranking),
            "ground_truth_positions": positions,
            "ground_truth_count": len(truth),
            "ground_truth_in_library_count": len(eligible_truth),
            "library_size": len(library_ids),
            "has_hit": bool(positions),
            "mrr": 1.0 / min(positions) if positions else 0.0,
        }
        for cutoff in (1, 5, 10, 20, 30, 50):
            row[f"recall_at_{cutoff}"] = sum(position <= cutoff for position in positions) / len(eligible_truth)
        row["ap"] = (
            sum(index / position for index, position in enumerate(sorted(positions), start=1))
            / len(eligible_truth)
            if positions
            else 0.0
        )
        detailed.append(row)
    evaluable = [row for row in detailed if row.get("is_evaluable")]
    averages: Dict[str, Any] = {
        "recall@1": sum(float(row["recall_at_1"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "recall@5": sum(float(row["recall_at_5"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "recall@10": sum(float(row["recall_at_10"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "recall@20": sum(float(row["recall_at_20"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "recall@30": sum(float(row["recall_at_30"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "recall@50": sum(float(row["recall_at_50"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "map": sum(float(row["ap"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "mrr": sum(float(row["mrr"]) for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "hit_rate": sum(1.0 if row["has_hit"] else 0.0 for row in evaluable) / len(evaluable) if evaluable else 0.0,
        "avg_hit_position": (
            sum(min(row["ground_truth_positions"]) if row["ground_truth_positions"] else 0 for row in evaluable)
            / len(evaluable)
            if evaluable
            else 0.0
        ),
        "num_instances": len(evaluable),
        "unevaluable_samples": len(detailed) - len(evaluable),
        "total_samples": len(detailed),
        "metric_ground_truth_denominator": "gold_intersection_full_hf2_api_library",
    }
    return averages, detailed


def main() -> None:
    parser = argparse.ArgumentParser(description="Java CodeSage Top30 judge-v1 reranking.")
    parser.add_argument("--recommendations", type=Path, required=True)
    parser.add_argument("--humanevo", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--full-library-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true", help="Reuse the existing reranked JSON and only regenerate evaluation metrics.")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and prompts without calling the model or writing results.")
    args = parser.parse_args()

    recommendations, humanevo, ground_truth = load_inputs(args.recommendations, args.humanevo, args.ground_truth)
    valid_ids = [instance_id for instance_id in humanevo if recommendations.get(instance_id)]
    if args.limit > 0:
        valid_ids = valid_ids[: args.limit]
    missing = [instance_id for instance_id in humanevo if not recommendations.get(instance_id)]
    LOGGER.info("HumanEvo Java=%d; retriever coverage=%d; missing recommendations=%d", len(humanevo), len(recommendations), len(missing))
    LOGGER.info("Selected instances=%d", len(valid_ids))

    reranker = JavaLLMJudgeReranker(
        base_url=args.base_url, model=args.model, temperature=args.temperature
    )
    if args.dry_run:
        if valid_ids:
            sample_id = valid_ids[0]
            candidates = recommendations[sample_id]
            displayed, _ = reranker.shuffled_display_candidates(sample_id, candidates[:30])
            prompt = reranker.build_prompt(humanevo[sample_id], displayed)
            LOGGER.info("Dry-run prompt validated for %s: %d chars, %d displayed candidates", sample_id, len(prompt), len(displayed))
        return

    rankings, metadata = ({}, {}) if args.no_resume else load_existing(args.output)
    if args.evaluate_only and not rankings:
        raise SystemExit(f"No existing reranked results found at {args.output}")
    pending = [instance_id for instance_id in valid_ids if not rankings.get(instance_id)]
    if args.evaluate_only:
        pending = []

    def process(instance_id: str) -> Tuple[str, List[str], Dict[str, Any]]:
        order, meta = reranker.rerank_apis(instance_id, humanevo[instance_id], recommendations[instance_id])
        return instance_id, order, meta

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        futures = {executor.submit(process, instance_id): instance_id for instance_id in pending}
        completed = 0
        for future in tqdm(as_completed(futures), total=len(futures), desc="Java judge-v1 rerank"):
            instance_id = futures[future]
            try:
                done_id, order, meta = future.result()
            except Exception as exc:
                raw = [api["api_id"] for api in recommendations[instance_id]]
                done_id, order, meta = instance_id, raw, {"error": str(exc), "applied_decision": "fallback_raw_after_exception"}
            rankings[done_id] = order
            metadata[done_id] = meta
            completed += 1
            if completed % 5 == 0:
                save_results(args.output, rankings, metadata, recommendations)
    save_results(args.output, rankings, metadata, recommendations)

    selected_rankings = {instance_id: rankings[instance_id] for instance_id in valid_ids if instance_id in rankings}
    averages, detailed = evaluate(selected_rankings, ground_truth, args.full_library_dir)
    changed = sum(
        selected_rankings[instance_id] != [api["api_id"] for api in recommendations[instance_id]]
        for instance_id in selected_rankings
    )
    report = {
        "average_metrics": averages,
        "detailed_metrics": detailed,
        "total_valid_instances": len(valid_ids),
        "retriever_instance_count": len(recommendations),
        "humanevo_instance_count": len(humanevo),
        "missing_recommendation_instance_ids": missing,
        "changed_from_raw_instances": changed,
        "method": {
            "name": "java_llm_judge_v1",
            "candidate_source": str(args.recommendations),
            "full_library_dir": str(args.full_library_dir),
            "candidate_top_n": 30,
            "prompt_candidate_top_n": 30,
            "judge_output_top_n": 30,
            "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
            "recommended_api_source_head_for_raw_top10": True,
            "fallback": "raw_codesage_order_on_invalid_empty_or_failed_output",
            "evaluation_denominator": "gold_intersection_full_hf2_api_library",
            "temperature": args.temperature,
        },
        "evaluation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_json(args.evaluation_output, report)
    LOGGER.info("Reranked output: %s", args.output)
    LOGGER.info("Evaluation output: %s", args.evaluation_output)
    LOGGER.info("Changed from raw: %d/%d", changed, len(selected_rankings))


if __name__ == "__main__":
    main()
