
from __future__ import annotations

import json
import logging
import os
import re
import time
import argparse
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
from openai import OpenAI
from tqdm import tqdm

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = "..."
MODEL = "..."
HUMANEVO_INFO_PATH = "/.../HumanEvo/HumanEvo/HumanEvo_Python.json"
# Set this to the local ground-truth API JSON before running the evaluator.
GROUND_TRUTH_PATH = ""
FULL_LIBRARY_DIR = "/.../instance_source_code_apis_ast_lib_high_freq"
OUTPUT_PATH = "/.../"


RECOMMEND_APIS_PATH = "/.../recommend_apis_by_instance.json"
EXPERIMENT_TAG = "..."
LLM_RERANKED_PATH = os.path.join(
    OUTPUT_PATH,
    f"llm_reranked_apis_HF_{EXPERIMENT_TAG}.json",
)
EVALUATION_RESULTS_PATH = os.path.join(
    OUTPUT_PATH,
    f"evaluation_results_rerank_HF_{EXPERIMENT_TAG}.json",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("deepseek_rerank")


class APIRecommendationEvaluator:
    def __init__(self):
        self.recommended_apis: Dict[str, List[Dict[str, Any]]] = {}
        self.instance_info: Dict[str, Dict[str, Any]] = {}
        self.ground_truth: Dict[str, List[Dict[str, Any]]] = {}
        self._full_library_api_ids_cache: Dict[str, List[str]] = {}

    def load_data(self) -> None:
        logger.info("开始加载数据...")
        with open(RECOMMEND_APIS_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                self.recommended_apis[item["instance_id"]] = item["recommended_apis"]

        with open(HUMANEVO_INFO_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                self.instance_info[item["instance_id"]] = {
                    "func_name": item.get("func_name", ""),
                    "docstring_brief": item.get("docstring_brief", ""),
                    "docstring_detail": item.get("docstring_detail", ""),
                }

        with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                self.ground_truth[item["instance_id"]] = item.get("matched_apis", [])

        logger.info("数据加载完成：")
        logger.info("  推荐API实例数：%d", len(self.recommended_apis))
        logger.info("  实例信息数：%d", len(self.instance_info))
        logger.info("  真实API实例数：%d", len(self.ground_truth))
        self._analyze_api_types()

    def _analyze_api_types(self) -> None:
        type_counts = {
            "class_method": 0,
            "single_function": 0,
            "class_variable": 0,
            "unknown": 0,
        }
        for apis in self.recommended_apis.values():
            for api in apis[:10]:
                if "api_class_function_signature" in api:
                    type_counts["class_method"] += 1
                elif "api_single_function_signature" in api:
                    type_counts["single_function"] += 1
                elif "api_class_variable_signature" in api:
                    type_counts["class_variable"] += 1
                else:
                    type_counts["unknown"] += 1
        logger.info("API类型分布：%s", type_counts)

    def evaluate_single_instance(
        self,
        instance_id: str,
        reranked_api_ids: List[str],
    ) -> Dict[str, Any] | None:
        if instance_id not in self.recommended_apis or instance_id not in self.ground_truth:
            return None

        ground_truth_apis = self.ground_truth[instance_id]
        if not ground_truth_apis:
            return None

        full_library_api_ids = self._load_full_library_api_ids(instance_id)
        if not full_library_api_ids:
            return None
        full_library_set = set(full_library_api_ids)

        reranked_api_ids_clean: List[str] = []
        seen_selected = set()
        for api_id in reranked_api_ids or []:
            if (
                isinstance(api_id, str)
                and api_id in full_library_set
                and api_id not in seen_selected
            ):
                seen_selected.add(api_id)
                reranked_api_ids_clean.append(api_id)

        ground_truth_api_ids = {
            api["api_id"]
            for api in ground_truth_apis
            if isinstance(api, dict)
            and isinstance(api.get("api_id"), str)
            and api.get("api_id")
        }
        if not ground_truth_api_ids:
            return None

        ground_truth_in_library = ground_truth_api_ids.intersection(full_library_set)
        if not ground_truth_in_library:
            return {
                "instance_id": instance_id,
                "is_evaluable": False,
                "recall_at_1": None,
                "recall_at_5": None,
                "recall_at_10": None,
                "recall_at_20": None,
                "recall_at_30": None,
                "recall_at_50": None,
                "map": None,
                "mrr": None,
                "ap": None,
                "reranked_api_ids": reranked_api_ids_clean,
                "final_ranking_api_ids": reranked_api_ids_clean,
                "ground_truth_positions": [],
                "ground_truth_count": len(ground_truth_api_ids),
                "ground_truth_in_library_count": 0,
                "library_size": len(full_library_api_ids),
                "has_hit": False,
            }

        ground_truth_positions = [
            position
            for position, api_id in enumerate(reranked_api_ids_clean, 1)
            if api_id in ground_truth_in_library
        ]
        total_positives = len(ground_truth_in_library)
        return {
            "instance_id": instance_id,
            "is_evaluable": True,
            "recall_at_1": self._calculate_recall(ground_truth_positions, total_positives, 1),
            "recall_at_5": self._calculate_recall(ground_truth_positions, total_positives, 5),
            "recall_at_10": self._calculate_recall(ground_truth_positions, total_positives, 10),
            "recall_at_20": self._calculate_recall(ground_truth_positions, total_positives, 20),
            "recall_at_30": self._calculate_recall(ground_truth_positions, total_positives, 30),
            "recall_at_50": self._calculate_recall(ground_truth_positions, total_positives, 50),
            "map": self._calculate_average_precision(ground_truth_positions, total_positives),
            "mrr": self._calculate_mrr(ground_truth_positions),
            "ap": self._calculate_average_precision(ground_truth_positions, total_positives),
            "reranked_api_ids": reranked_api_ids_clean,
            "final_ranking_api_ids": reranked_api_ids_clean,
            "ground_truth_positions": ground_truth_positions,
            "ground_truth_count": len(ground_truth_api_ids),
            "ground_truth_in_library_count": total_positives,
            "library_size": len(full_library_api_ids),
            "has_hit": bool(ground_truth_positions),
        }

    def _load_full_library_api_ids(self, instance_id: str) -> List[str]:
        cached = self._full_library_api_ids_cache.get(instance_id)
        if cached is not None:
            return cached

        lib_file = os.path.join(FULL_LIBRARY_DIR, f"{instance_id}_api_freq.json")
        if not os.path.exists(lib_file):
            self._full_library_api_ids_cache[instance_id] = []
            return []

        try:
            with open(lib_file, "r", encoding="utf-8") as f:
                lib_data = json.load(f)
        except Exception:
            self._full_library_api_ids_cache[instance_id] = []
            return []

        api_ids: List[str] = []
        seen = set()
        entries = lib_data.get("apis_with_frequency", []) if isinstance(lib_data, dict) else []
        for api_entry in entries:
            if not isinstance(api_entry, dict):
                continue
            api_id = api_entry.get("api_id")
            if isinstance(api_id, str) and api_id and api_id not in seen:
                seen.add(api_id)
                api_ids.append(api_id)

        self._full_library_api_ids_cache[instance_id] = api_ids
        return api_ids

    @staticmethod
    def _calculate_recall(
        ground_truth_positions: List[int],
        total_positives: int,
        k: int,
    ) -> float:
        if total_positives == 0:
            return 0.0
        return sum(position <= k for position in ground_truth_positions) / total_positives

    @staticmethod
    def _calculate_mrr(ground_truth_positions: List[int]) -> float:
        if not ground_truth_positions:
            return 0.0
        return 1.0 / min(ground_truth_positions)

    @staticmethod
    def _calculate_average_precision(
        ground_truth_positions: List[int],
        total_positives: int,
    ) -> float:
        if not ground_truth_positions or total_positives <= 0:
            return 0.0
        ap_sum = sum(
            hit_count / float(rank)
            for hit_count, rank in enumerate(sorted(ground_truth_positions), start=1)
        )
        return ap_sum / float(total_positives)

    def evaluate_all(
        self,
        reranked_api_ids_dict: Dict[str, List[str]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        all_metrics = []
        for instance_id, reranked_api_ids in tqdm(
            reranked_api_ids_dict.items(),
            desc="评估实例",
        ):
            metrics = self.evaluate_single_instance(instance_id, reranked_api_ids)
            if metrics:
                all_metrics.append(metrics)

        evaluable_metrics = [item for item in all_metrics if item.get("is_evaluable", True)]
        unevaluable_samples = len(all_metrics) - len(evaluable_metrics)
        if evaluable_metrics:
            avg_metrics = {
                "recall@1": float(np.mean([item["recall_at_1"] for item in evaluable_metrics])),
                "recall@5": float(np.mean([item["recall_at_5"] for item in evaluable_metrics])),
                "recall@10": float(np.mean([item["recall_at_10"] for item in evaluable_metrics])),
                "recall@20": float(np.mean([item["recall_at_20"] for item in evaluable_metrics])),
                "recall@30": float(np.mean([item["recall_at_30"] for item in evaluable_metrics])),
                "recall@50": float(np.mean([item["recall_at_50"] for item in evaluable_metrics])),
                "map": float(np.mean([item["ap"] for item in evaluable_metrics])),
                "mrr": float(np.mean([item["mrr"] for item in evaluable_metrics])),
                "hit_rate": float(np.mean([1 if item["has_hit"] else 0 for item in evaluable_metrics])),
                "avg_hit_position": float(np.mean([
                    min(item["ground_truth_positions"])
                    if item["ground_truth_positions"]
                    else 0
                    for item in evaluable_metrics
                ])),
                "num_instances": len(evaluable_metrics),
                "unevaluable_samples": unevaluable_samples,
                "total_samples": len(all_metrics),
            }
        elif all_metrics:
            avg_metrics = {
                "recall@1": 0.0,
                "recall@5": 0.0,
                "recall@10": 0.0,
                "recall@20": 0.0,
                "recall@30": 0.0,
                "recall@50": 0.0,
                "map": 0.0,
                "mrr": 0.0,
                "hit_rate": 0.0,
                "avg_hit_position": 0.0,
                "num_instances": 0,
                "unevaluable_samples": unevaluable_samples,
                "total_samples": len(all_metrics),
            }
        else:
            avg_metrics = {}
        return avg_metrics, all_metrics


class DeepSeekJudgeReranker:
    def __init__(self, api_key: str = DEEPSEEK_API_KEY, temperature: float = 0.35):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = MODEL
        self.max_retries = 3
        self.retry_delay = 2
        self.timeout = 90
        self.temperature = float(temperature)
        self.max_tokens = 16384
        self.candidate_context_top_n = 30

    def _get_client(self) -> OpenAI:
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is empty.")
        return OpenAI(api_key=self.api_key, base_url=BASE_URL)

    @staticmethod
    def _truncate(text: Any, limit: int) -> str:
        if not text:
            return ""
        value = re.sub(r"\s+", " ", str(text)).strip()
        return value[:limit] + "..." if len(value) > limit else value

    def _extract_api_info(self, api: Dict[str, Any]) -> Dict[str, Any]:
        if "api_class_function_signature" in api:
            return {
                "type": "class_method",
                "signature": api.get("api_class_function_signature", ""),
                "docstring": api.get("api_class_function_docstring", ""),
                "code": api.get("api_class_function_source_code", ""),
                "belong_class": api.get("api_class_function_belong_class", ""),
                "package": api.get("api_class_function_package", ""),
                "frequency": api.get("frequency", ""),
            }
        if "api_single_function_signature" in api:
            return {
                "type": "single_function",
                "signature": api.get("api_single_function_signature", ""),
                "docstring": api.get("api_single_function_docstring", ""),
                "code": api.get("api_single_function_source_code", ""),
                "belong_class": "N/A",
                "package": api.get("api_single_function_package", ""),
                "frequency": api.get("frequency", ""),
            }
        if "api_class_variable_signature" in api:
            return {
                "type": "class_variable",
                "signature": api.get("api_class_variable_signature", ""),
                "docstring": api.get("api_class_variable_docstring", ""),
                "code": api.get("api_class_variable_source_code", ""),
                "belong_class": api.get("api_class_variable_belong_class", ""),
                "package": api.get("api_class_variable_package", ""),
                "frequency": api.get("frequency", ""),
            }
        return {
            "type": "unknown",
            "signature": "",
            "docstring": "",
            "code": "",
            "belong_class": "",
            "package": "",
            "frequency": api.get("frequency", ""),
        }

    def _build_prompt(
        self,
        instance_info: Dict[str, Any],
        display_candidates: List[Tuple[int, int, Dict[str, Any]]],
    ) -> str:
        func_name = self._truncate(instance_info.get("func_name", "Unknown function"), 500)
        docstring_brief = self._truncate(instance_info.get("docstring_brief", ""), 800)
        docstring_detail = self._truncate(instance_info.get("docstring_detail", ""), 1800)
        file_path = self._truncate(instance_info.get("file_path", ""), 300)
        repo = self._truncate(instance_info.get("repo", ""), 160)

        lines = [
            "You are an API direct-call reranking judge for one Python target function.",
            "Your task is to order the candidate APIs by how likely they are to be directly used in the target implementation.",
            "Use CodeSage raw_rank as a useful retrieval signal, but make your own judgment from the target semantics and API evidence.",
            "You may freely promote lower-ranked candidates or demote higher-ranked candidates when the evidence supports it.",
            "The candidate list below is deliberately shuffled for presentation, so candidate_number is not a ranking signal.",
            "",
            "Target function:",
            f"repository: {repo}",
            f"file_path: {file_path}",
            f"signature: {func_name}",
            f"brief_docstring: {docstring_brief}",
            f"detail_docstring: {docstring_detail}",
            "",
            "Candidate APIs from CodeSage.",
            "candidate_number is only the shuffled display id. raw_rank is the original CodeSage rank.",
        ]

        for display_number, raw_rank, api in display_candidates:
            info = self._extract_api_info(api)
            doc_limit = 180 
            code_limit = 180
            item_lines = [
                f"{display_number}. candidate_number={display_number}; raw_rank={raw_rank}; api_id={api.get('api_id', '')}",
                f"   type={info['type']}; signature={self._truncate(info['signature'], 220)}",
                f"   class={self._truncate(info['belong_class'], 100)}; package={self._truncate(info['package'], 160)}; frequency={info['frequency']}",
                f"   doc={self._truncate(info['docstring'], doc_limit)}",
            ]
            if code_limit > 0:
                item_lines.append(f"   source_head={self._truncate(info['code'], code_limit)}")
            lines.extend(
                item_lines
            )

        lines.extend(
            [
                "",
                "Judge the candidates by direct-use likelihood:",
                "- Match target behavior, receiver/class, parameters, return structure, state mutation, exceptions, and package context.",
                "- Distinguish APIs that are merely semantically related from APIs likely to appear as direct calls.",
                "- If a raw low-ranked API is clearly the best direct call, move it upward.",
                "- If a raw high-ranked API is only broadly related, move it downward.",
                "- Do not copy the shuffled display order; choose candidates because their evidence fits the target function.",
                "",
                "Return one valid JSON object only. No Markdown.",
                "Use integer candidate_number values only.",
                "top_candidate_numbers should list all 30 candidates in your final order.",
                "",
                "Required JSON schema:",
                "{",
                '  "confidence": "high|medium|low",',
                '  "top_candidate_numbers": [3, 1, 7, 2, 5, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],',
                '  "promote_candidate_numbers": [3, 7],',
                '  "demote_candidate_numbers": [1],',
                '  "short_rationale": "brief evidence-based reason"',
                "}",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _parse_json_object(text: str) -> Dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            return {}
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_+-]*\n", "", cleaned)
            cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if 0 <= start < end:
            cleaned = cleaned[start : end + 1]
        try:
            parsed = json.loads(cleaned)
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _numbers_to_api_ids(numbers: Any, candidate_api_ids: List[str]) -> List[str]:
        if not isinstance(numbers, list):
            return []
        result: List[str] = []
        seen = set()
        for value in numbers:
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= number <= len(candidate_api_ids):
                api_id = candidate_api_ids[number - 1]
                if api_id not in seen:
                    seen.add(api_id)
                    result.append(api_id)
        return result

    @classmethod
    def _extract_number_list_from_text(cls, text: str, field_name: str, candidate_api_ids: List[str]) -> List[str]:
        if not isinstance(text, str) or not text:
            return []
        pattern = rf'"?{re.escape(field_name)}"?\s*:\s*\[([^\]]*)\]'
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return []
        numbers = re.findall(r"\b(?:[1-9]|[1-2][0-9]|30)\b", match.group(1))
        return cls._numbers_to_api_ids(numbers, candidate_api_ids)

    @staticmethod
    def _complete_with_raw_order(selected_api_ids: List[str], candidate_api_ids: List[str]) -> List[str]:
        result: List[str] = []
        seen = set()
        candidate_set = set(candidate_api_ids)
        for api_id in selected_api_ids:
            if api_id in candidate_set and api_id not in seen:
                seen.add(api_id)
                result.append(api_id)
        for api_id in candidate_api_ids:
            if api_id not in seen:
                seen.add(api_id)
                result.append(api_id)
        return result

    @staticmethod
    def _candidate_numbers_for(api_ids: List[str], candidate_api_ids: List[str]) -> List[int]:
        rank = {api_id: i for i, api_id in enumerate(candidate_api_ids, start=1)}
        return [rank[api_id] for api_id in api_ids if api_id in rank]

    @staticmethod
    def _shuffled_display_candidates(
        instance_id: str,
        candidate_apis: List[Dict[str, Any]],
    ) -> Tuple[List[Tuple[int, int, Dict[str, Any]]], List[str]]:
        indices = list(range(len(candidate_apis)))
        seed = int(hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        rng.shuffle(indices)

        display_candidates = []
        display_api_ids = []
        for display_number, raw_index in enumerate(indices, start=1):
            api = candidate_apis[raw_index]
            raw_rank = raw_index + 1
            display_candidates.append((display_number, raw_rank, api))
            display_api_ids.append(api["api_id"])
        return display_candidates, display_api_ids

    def rerank_apis(
        self,
        instance_id: str,
        instance_info: Dict[str, Any],
        recommended_apis: List[Dict[str, Any]],
    ) -> Tuple[List[str], Dict[str, Any]]:
        candidate_apis: List[Dict[str, Any]] = []
        seen_api_ids = set()
        for api in recommended_apis[:30] if recommended_apis else []:
            if not isinstance(api, dict):
                continue
            api_id = api.get("api_id")
            if not isinstance(api_id, str) or not api_id or api_id in seen_api_ids:
                continue
            seen_api_ids.add(api_id)
            candidate_apis.append(api)

        candidate_api_ids = [api["api_id"] for api in candidate_apis]
        if not candidate_api_ids:
            return [], {"confidence": "low", "error": "no_candidates"}

        display_candidates, display_api_ids = self._shuffled_display_candidates(
            instance_id,
            candidate_apis[: self.candidate_context_top_n],
        )
        display_to_raw_rank = {
            display_number: raw_rank for display_number, raw_rank, _api in display_candidates
        }
        prompt = self._build_prompt(instance_info, display_candidates)
        client = self._get_client()

        for retry in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a Python API reranking judge. "
                                "Make an evidence-based ranking decision and return valid JSON only."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
                message = response.choices[0].message
                content = message.content or ""
                reasoning_content = getattr(message, "reasoning_content", None) or ""
                parse_source = content or reasoning_content
                parsed = self._parse_json_object(parse_source)

                confidence = parsed.get("confidence", "medium")
                if confidence not in {"high", "medium", "low"}:
                    confidence = "medium"

                top_api_ids = self._numbers_to_api_ids(parsed.get("top_candidate_numbers"), display_api_ids)
                if not top_api_ids:
                    top_api_ids = self._extract_number_list_from_text(parse_source, "top_candidate_numbers", display_api_ids)

                promote_api_ids = self._numbers_to_api_ids(parsed.get("promote_candidate_numbers"), display_api_ids)
                if not promote_api_ids:
                    promote_api_ids = self._extract_number_list_from_text(parse_source, "promote_candidate_numbers", display_api_ids)

                demote_api_ids = self._numbers_to_api_ids(parsed.get("demote_candidate_numbers"), display_api_ids)
                if not demote_api_ids:
                    demote_api_ids = self._extract_number_list_from_text(parse_source, "demote_candidate_numbers", display_api_ids)

                if top_api_ids:
                    reranked = self._complete_with_raw_order(top_api_ids, candidate_api_ids)
                    applied_decision = "used_judge_order_then_raw_completion"
                else:
                    reranked = candidate_api_ids
                    applied_decision = "fallback_raw_invalid_empty_output"

                changed_from_raw = reranked != candidate_api_ids
                parsed.update(
                    {
                        "confidence": confidence,
                        "top_api_ids": top_api_ids,
                        "promote_api_ids": promote_api_ids,
                        "demote_api_ids": demote_api_ids,
                        "top_candidate_numbers": self._candidate_numbers_for(top_api_ids, display_api_ids),
                        "promote_candidate_numbers": self._candidate_numbers_for(promote_api_ids, display_api_ids),
                        "demote_candidate_numbers": self._candidate_numbers_for(demote_api_ids, display_api_ids),
                        "top_raw_ranks": self._candidate_numbers_for(top_api_ids, candidate_api_ids),
                        "promote_raw_ranks": self._candidate_numbers_for(promote_api_ids, candidate_api_ids),
                        "demote_raw_ranks": self._candidate_numbers_for(demote_api_ids, candidate_api_ids),
                        "display_to_raw_rank": display_to_raw_rank,
                        "candidate_display_order": display_api_ids,
                        "applied_decision": applied_decision,
                        "changed_from_raw": changed_from_raw,
                        "temperature": self.temperature,
                        "candidate_context_top_n": self.candidate_context_top_n,
                        "finish_reason": getattr(response.choices[0], "finish_reason", None),
                        "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
                        "raw_response_head": content[:1200],
                        "reasoning_response_head": reasoning_content[:1200],
                        "parsed_from": "content" if content else ("reasoning_content" if reasoning_content else "empty"),
                    }
                )
                return reranked, parsed
            except Exception as exc:
                logger.warning("DeepSeek call failed, retry %d/%d: %s", retry + 1, self.max_retries, exc)
                time.sleep(self.retry_delay * (2**retry))

        logger.error("All retries failed; keeping raw CodeSage order.")
        return candidate_api_ids, {
            "confidence": "low",
            "applied_decision": "fallback_raw_after_retries",
            "changed_from_raw": False,
            "temperature": self.temperature,
            "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
            "error": "all_retries_failed",
        }


class BatchProcessor:
    def __init__(self, max_workers: int = 2, temperature: float = 0.35):
        self.evaluator = APIRecommendationEvaluator()
        self.reranker = DeepSeekJudgeReranker(temperature=temperature)
        self.max_workers = max_workers
        self.llm_metadata: Dict[str, Dict[str, Any]] = {}

    def load_data(self) -> None:
        self.evaluator.load_data()
        try:
            with open(HUMANEVO_INFO_PATH, "r", encoding="utf-8") as f:
                humanevo_items = json.load(f)
            for item in humanevo_items if isinstance(humanevo_items, list) else []:
                instance_id = item.get("instance_id")
                if isinstance(instance_id, str) and instance_id in self.evaluator.instance_info:
                    self.evaluator.instance_info[instance_id].update(item)
        except Exception as exc:
            logger.warning("Failed to merge full HumanEvo instance metadata: %s", exc)

    def load_existing_results(self) -> Dict[str, List[str]]:
        if not os.path.exists(LLM_RERANKED_PATH):
            return {}
        try:
            with open(LLM_RERANKED_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Failed to load existing results: %s", exc)
            return {}

        results: Dict[str, List[str]] = {}
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            instance_id = item.get("instance_id")
            reranked_api_ids = item.get("reranked_api_ids")
            if isinstance(instance_id, str) and isinstance(reranked_api_ids, list):
                results[instance_id] = [x for x in reranked_api_ids if isinstance(x, str)]
            metadata = item.get("deepseek_metadata")
            if isinstance(instance_id, str) and isinstance(metadata, dict):
                self.llm_metadata[instance_id] = metadata
        return results

    def _process_single_instance(self, instance_id: str) -> Tuple[str, List[str], Dict[str, Any]]:
        instance_info = self.evaluator.instance_info.get(instance_id, {})
        recommended_apis = self.evaluator.recommended_apis.get(instance_id, [])
        logger.info("Processing %s", instance_id)
        reranked_api_ids, metadata = self.reranker.rerank_apis(instance_id, instance_info, recommended_apis)
        return instance_id, reranked_api_ids, metadata

    def process_batch(self, instance_ids: List[str], save_interval: int = 5, resume: bool = True) -> Dict[str, List[str]]:
        results: Dict[str, List[str]] = {}
        if resume:
            results.update(self.load_existing_results())

        futures = {}
        processed_count = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for instance_id in instance_ids:
                if resume and instance_id in results and results[instance_id]:
                    continue
                futures[executor.submit(self._process_single_instance, instance_id)] = instance_id

            for future in tqdm(futures, desc="DeepSeek rerank", total=len(futures)):
                instance_id = futures[future]
                try:
                    processed_instance_id, reranked_api_ids, metadata = future.result(timeout=220)
                    results[processed_instance_id] = reranked_api_ids
                    self.llm_metadata[processed_instance_id] = metadata
                except Exception as exc:
                    logger.error("Failed to process %s: %s", instance_id, exc)
                    recommended = self.evaluator.recommended_apis.get(instance_id, [])
                    results[instance_id] = [
                        api.get("api_id")
                        for api in recommended[:30]
                        if isinstance(api, dict) and isinstance(api.get("api_id"), str)
                    ]
                    self.llm_metadata[instance_id] = {
                        "confidence": "low",
                        "applied_decision": "fallback_raw_after_exception",
                        "changed_from_raw": False,
                        "temperature": self.reranker.temperature,
                        "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
                        "error": str(exc),
                    }

                processed_count += 1
                if processed_count % save_interval == 0:
                    self._save_progress(results)

        self._save_progress(results)
        return results

    def _save_progress(self, results: Dict[str, List[str]]) -> None:
        output = []
        for instance_id, reranked_api_ids in sorted(results.items()):
            recommended_apis = self.evaluator.recommended_apis.get(instance_id, [])
            api_id_to_api = {
                api["api_id"]: api
                for api in recommended_apis[:30]
                if isinstance(api, dict) and isinstance(api.get("api_id"), str)
            }
            reranked_apis = [api_id_to_api[api_id] for api_id in reranked_api_ids if api_id in api_id_to_api]
            output.append(
                {
                    "instance_id": instance_id,
                    "llm_reranked_apis": reranked_apis,
                    "reranked_api_ids": reranked_api_ids,
                    "deepseek_metadata": self.llm_metadata.get(instance_id, {}),
                }
            )
        with open(LLM_RERANKED_PATH, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        logger.info("Saved %d instances to %s", len(output), LLM_RERANKED_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DeepSeek rerank: freer LLM judgment over CodeSage top30 candidates."
    )
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N valid instances; 0 means all.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing results and rerun selected instances.")
    args = parser.parse_args()

    logger.info("=" * 72)
    logger.info("DeepSeek rerank: freer LLM judgment, no score-weight merge")
    logger.info("Candidates: %s", RECOMMEND_APIS_PATH)
    logger.info("Instance info: %s", HUMANEVO_INFO_PATH)
    logger.info("Temperature: %.2f", args.temperature)
    logger.info("Max workers: %d", args.max_workers)
    logger.info("Limit: %d", args.limit)
    logger.info("=" * 72)

    processor = BatchProcessor(max_workers=args.max_workers, temperature=args.temperature)
    processor.load_data()

    valid_instance_ids = []
    for instance_id in processor.evaluator.ground_truth:
        if (
            instance_id in processor.evaluator.recommended_apis
            and instance_id in processor.evaluator.instance_info
            and processor.evaluator.ground_truth[instance_id]
        ):
                valid_instance_ids.append(instance_id)

    if args.limit and args.limit > 0:
        valid_instance_ids = valid_instance_ids[: args.limit]

    logger.info("Valid instances: %d", len(valid_instance_ids))
    results = processor.process_batch(valid_instance_ids, save_interval=5, resume=not args.no_resume)

    changed_count = sum(
        1
        for instance_id, reranked_api_ids in results.items()
        if reranked_api_ids
        and reranked_api_ids
        != [
            api.get("api_id")
            for api in processor.evaluator.recommended_apis.get(instance_id, [])[:30]
            if isinstance(api, dict) and isinstance(api.get("api_id"), str)
        ]
    )

    logger.info("Evaluating DeepSeek rerank...")
    avg_metrics, detailed_metrics = processor.evaluator.evaluate_all(results)
    evaluation_results = {
        "average_metrics": avg_metrics,
        "detailed_metrics": detailed_metrics,
        "sample_size": len(detailed_metrics),
        "total_valid_instances": len(valid_instance_ids),
        "changed_from_raw_instances": changed_count,
        "method": {
            "name": "deepseek_rerank",
            "candidate_source": RECOMMEND_APIS_PATH,
            "uses_only_current_retriever_candidates": True,
            "uses_historical_model_outputs": False,
            "uses_target_static_context_without_gold_body": False,
            "merge_strategy": "llm_judge_order_then_raw_completion_no_score_weights",
            "has_hand_tuned_score_weights": False,
            "temperature": processor.reranker.temperature,
            "fallback": "raw_codesage_order_on_invalid_empty_or_failed_output",
        },
        "evaluation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)

    logger.info("Metrics:")
    logger.info("  Recall@1:  %.4f", avg_metrics.get("recall@1", 0))
    logger.info("  Recall@5:  %.4f", avg_metrics.get("recall@5", 0))
    logger.info("  Recall@10: %.4f", avg_metrics.get("recall@10", 0))
    logger.info("  Recall@20: %.4f", avg_metrics.get("recall@20", 0))
    logger.info("  Recall@30: %.4f", avg_metrics.get("recall@30", 0))
    logger.info("  Recall@50: %.4f", avg_metrics.get("recall@50", 0))
    logger.info("  MAP:       %.4f", avg_metrics.get("map", 0))
    logger.info("  MRR:       %.4f", avg_metrics.get("mrr", 0))
    logger.info("Changed from raw instances: %d/%d", changed_count, len(valid_instance_ids))
    logger.info("Reranked results: %s", LLM_RERANKED_PATH)
    logger.info("Evaluation:       %s", EVALUATION_RESULTS_PATH)


if __name__ == "__main__":
    main()
