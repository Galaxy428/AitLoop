"""Original code -> H1/H2 evidence -> diagnosis -> guided repair."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from feedback_core import (
    FeedbackLLMClient,
    atomic_write_json,
    atomic_write_jsonl,
    build_all_evidence,
    generated_code_by_id,
    load_internal_usage_index,
    load_json_or_jsonl,
    load_safe_catalog_and_target,
    load_target_docs,
    load_target_metadata,
)
from prompts import (
    DIAGNOSIS_FORMAT_RETRY_SYSTEM_PROMPT,
    DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT,
    EVIDENCE_DIAGNOSIS_SYSTEM_PROMPT,
    REPAIR_FORMAT_RETRY_SYSTEM_PROMPT,
    build_diagnosis_format_retry_prompt,
    build_diagnosis_guided_repair_prompt,
    build_evidence_diagnosis_prompt,
    build_repair_format_retry_prompt,
    collect_evidence_refs,
    parse_diagnosis_guided_repair_response,
    parse_diagnosis_response,
    select_useful_evidence,
)


STAGES = ("evidence", "diagnosis", "repair")
EVIDENCE_SCHEMA_VERSION = "tfidf-semantic-api-indexed-h2-usage-v1"


def _records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    raw = load_json_or_jsonl(path)
    return [dict(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _by_id(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(item.get("instance_id", "")): dict(item) for item in records if item.get("instance_id")}


def _sha(code: str) -> str:
    return hashlib.sha256(str(code).encode("utf-8")).hexdigest()


def _object_sha(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selected_instances(args: argparse.Namespace) -> tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    raw = load_json_or_jsonl(args.instances)
    metadata = load_target_metadata(args.target_docs) if args.target_docs else {}
    instances = [
        {**metadata.get(str(item.get("instance_id", "")), {}), **dict(item)}
        for item in raw if isinstance(item, dict)
    ]
    selected = {str(value) for value in args.instance_id or [] if value}
    if selected:
        instances = [item for item in instances if str(item.get("instance_id", "")) in selected]
    generated = generated_code_by_id(load_json_or_jsonl(args.generated))
    docs = load_target_docs(args.target_docs) if args.target_docs else {}
    return instances, generated, docs


def load_final_instances(
    path: str,
    feedback_instances: Sequence[Mapping[str, Any]],
    generated: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """Load the ordered final-output universe independently of feedback selection."""
    if not path:
        return [dict(item) for item in feedback_instances]
    raw = load_json_or_jsonl(path)
    if not isinstance(raw, list) or any(not isinstance(item, Mapping) for item in raw):
        raise RuntimeError(f"final instances must be a JSON/JSONL record list: {path}")
    records = [dict(item) for item in raw]
    ids = [str(item.get("instance_id", "") or "") for item in records]
    if any(not instance_id for instance_id in ids) or len(ids) != len(set(ids)):
        raise RuntimeError("final instances contain an empty or duplicate instance_id")
    final_ids = set(ids)
    generated_ids = set(generated)
    if final_ids != generated_ids:
        missing = sorted(generated_ids - final_ids)
        extra = sorted(final_ids - generated_ids)
        raise RuntimeError(
            "final instances must exactly match generated-code IDs; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    feedback_ids = {
        str(item.get("instance_id", "") or "") for item in feedback_instances
    }
    if not feedback_ids.issubset(final_ids):
        missing = sorted(feedback_ids - final_ids)
        raise RuntimeError(f"feedback instances missing from final instances: {missing[:5]}")
    return records


def _fallback_target(instance: Mapping[str, Any], docstring: str) -> Dict[str, Any]:
    signature = str(instance.get("func_name", "") or "")
    name = signature.split("(", 1)[0].split()[-1].rsplit(".", 1)[-1] if signature else ""
    return {
        "name": name,
        "signature": signature,
        "file_path": str(instance.get("file_path", "") or ""),
        "repo": str(instance.get("repo", "") or ""),
        "version": str(instance.get("version", "") or ""),
        "docstring": docstring,
        "target_body_used": False,
    }


def _model_client(args: argparse.Namespace) -> Any:
    return FeedbackLLMClient(
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        disable_thinking=args.disable_thinking,
    )


def run_evidence(
    args: argparse.Namespace,
    instances: Sequence[Mapping[str, Any]],
    generated: Mapping[str, str],
    docs: Mapping[str, str],
) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    trace_dir = output_dir / "evidence_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for index, instance in enumerate(instances, 1):
            instance_id = str(instance.get("instance_id", "") or "")
            original = str(generated.get(instance_id, "") or "")
            path = trace_dir / f"{instance_id}.json"
            if args.resume and path.is_file():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if (
                    cached.get("original_code_sha256") == _sha(original)
                    and cached.get("evidence_schema_version") == EVIDENCE_SCHEMA_VERSION
                    and cached.get("status") in {"completed", "evidence_error"}
                ):
                    results.append(cached)
                    continue
            if not original.strip():
                raise RuntimeError(f"missing original generated code: {instance_id}")
            target = _fallback_target(instance, docs.get(instance_id, ""))
            base = {
                "instance_id": instance_id,
                "status": "completed",
                "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
                "original_code": original,
                "original_code_sha256": _sha(original),
                "input_origin": getattr(args, "input_origin", "original_generated_jsonl"),
                "test_filter_used": bool(args.pretested_failures_only or getattr(args, "manual_failures_only", False)),
                "pretested_failures_only": bool(args.pretested_failures_only),
                "pretest_summary": str(args.pretest_summary or ""),
                "llm_function_partition_used": False,
                "codesage_used": False,
                "jscpd_used": False,
                "nicad_used": False,
                "tfidf_used": True,
                "h2_usage_source": "indexed_internal_imports",
                "target": target,
                "h1_evidence": {"strategy": "tfidf_semantic_api_retrieval", "candidate_pool": []},
                "h2_evidence": {"calls": []},
            }
            try:
                catalog, target, identity = load_safe_catalog_and_target(
                    args,
                    instance,
                    original,
                    docs.get(instance_id, ""),
                )
                usage_index = load_internal_usage_index(
                    Path(args.internal_usage_dir),
                    instance_id,
                    target,
                )
                evidence = build_all_evidence(
                    original,
                    target,
                    catalog,
                    usage_index,
                    instance_id=instance_id,
                    h1_top_k=args.h1_top_k,
                    h1_full_source_top_k=args.h1_full_source_top_k,
                    max_calls=args.max_calls,
                    max_definitions_per_call=args.max_api_definitions_per_call,
                    max_usage_examples_per_api=args.max_usage_examples_per_api,
                    max_api_source_lines=args.max_api_source_lines,
                )
                item = {
                    **base,
                    **evidence,
                    "target": target,
                    "target_identity": identity,
                    "catalog_sha256": catalog.source_sha256,
                    "catalog_api_count": len(catalog.apis),
                    "target_candidate_count": int(getattr(catalog, "target_candidate_count", 0)),
                    "target_records_excluded": int(getattr(catalog, "target_records_excluded", 0)),
                    "internal_usage_index_path": str(usage_index.source_path),
                    "internal_usage_index_record_count": usage_index.record_count,
                    "internal_usage_index_api_count": usage_index.indexed_api_count,
                }
            except Exception as exc:
                item = {
                    **base,
                    "status": "evidence_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            atomic_write_json(path, item)
            results.append(item)
            print(f"evidence {index}/{len(instances)} {instance_id} {item['status']}", flush=True)
    finally:
        atomic_write_jsonl(output_dir / "evidence.jsonl", results)
    return results


def _complete_diagnosis(
    client: Any,
    prompt: str,
    original: str,
    allowed_refs: Sequence[str],
) -> Dict[str, Any]:
    response = client.complete(prompt, EVIDENCE_DIAGNOSIS_SYSTEM_PROMPT)
    parsed, error = parse_diagnosis_response(response, original, allowed_refs)
    retry_response = ""
    if error:
        retry_response = client.complete(
            build_diagnosis_format_retry_prompt(response, error),
            DIAGNOSIS_FORMAT_RETRY_SYSTEM_PROMPT,
        )
        retry_parsed, retry_error = parse_diagnosis_response(retry_response, original, allowed_refs)
        if not retry_error:
            parsed, error = retry_parsed, ""
        else:
            error = f"initial: {error}; format retry: {retry_error}"
    return {
        "status": "completed" if not error else "parse_error",
        "response": response,
        "format_retry_used": bool(retry_response),
        "format_retry_response": retry_response,
        "model_diagnosis": parsed,
        "parse_error": error,
    }


def run_diagnoses(
    args: argparse.Namespace,
    evidence: Sequence[Mapping[str, Any]],
    client: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    trace_dir = output_dir / "diagnosis_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    pending = []
    for record in evidence:
        instance_id = str(record.get("instance_id", "") or "")
        original = str(record.get("original_code", "") or "")
        evidence_sha256 = _object_sha({
            "h1": record.get("h1_evidence", {}),
            "h2": record.get("h2_evidence", {}),
        })
        path = trace_dir / f"{instance_id}.json"
        if args.resume and path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (
                cached.get("original_code_sha256") == _sha(original)
                and cached.get("evidence_sha256") == evidence_sha256
                and cached.get("status") == "completed"
            ):
                results[instance_id] = cached
                continue
        pending.append((record, path))
    if pending and client is None:
        client = _model_client(args)

    def work(record: Mapping[str, Any]) -> Dict[str, Any]:
        instance_id = str(record.get("instance_id", "") or "")
        original = str(record.get("original_code", "") or "")
        try:
            h1 = record.get("h1_evidence", {}) or {}
            h2 = record.get("h2_evidence", {}) or {}
            allowed_refs = sorted(collect_evidence_refs(h1, h2))
            prompt = build_evidence_diagnosis_prompt(
                original,
                record.get("target", {}) or {},
                h1,
                h2,
            )
            stage = _complete_diagnosis(client, prompt, original, allowed_refs)
            diagnosis = stage.get("model_diagnosis", {}) if stage["status"] == "completed" else {}
            return {
                "instance_id": instance_id,
                **stage,
                "original_code_sha256": _sha(original),
                "evidence_sha256": _object_sha({"h1": h1, "h2": h2}),
                "input_origin": getattr(args, "input_origin", "original_generated_jsonl"),
                "evidence_status": record.get("status"),
                "allowed_evidence_ref_count": len(allowed_refs),
                "decision": diagnosis.get("decision", "") if isinstance(diagnosis, Mapping) else "",
                "patterns": diagnosis.get("patterns", []) if isinstance(diagnosis, Mapping) else [],
            }
        except Exception as exc:
            return {
                "instance_id": instance_id,
                "status": "model_error",
                "error": f"{type(exc).__name__}: {exc}",
                "original_code_sha256": _sha(original),
                "evidence_sha256": _object_sha({
                    "h1": record.get("h1_evidence", {}),
                    "h2": record.get("h2_evidence", {}),
                }),
                "input_origin": getattr(args, "input_origin", "original_generated_jsonl"),
                "evidence_status": record.get("status"),
                "decision": "",
                "patterns": [],
            }

    with ThreadPoolExecutor(max_workers=max(1, args.llm_workers)) as executor:
        futures = {executor.submit(work, record): path for record, path in pending}
        completed = 0
        for future in as_completed(futures):
            item = future.result()
            completed += 1
            results[str(item["instance_id"])] = item
            atomic_write_json(futures[future], item)
            print(f"diagnosis {completed}/{len(pending)} {item['instance_id']} {item['status']}", flush=True)
    ordered = [results[str(item.get("instance_id", ""))] for item in evidence]
    atomic_write_jsonl(output_dir / "diagnosis_traces.jsonl", ordered)
    return ordered


def _complete_repair(
    client: Any,
    prompt: str,
    expected_name: str,
    original: str,
    diagnosis: Mapping[str, Any],
    accepted_refs: Sequence[str],
) -> Dict[str, Any]:
    response = client.complete(prompt, DIAGNOSIS_GUIDED_REPAIR_SYSTEM_PROMPT)
    parsed, error = parse_diagnosis_guided_repair_response(
        response, expected_name, original, diagnosis, accepted_refs,
    )
    retry_response = ""
    if error:
        retry_response = client.complete(
            build_repair_format_retry_prompt(response, error, expected_name),
            REPAIR_FORMAT_RETRY_SYSTEM_PROMPT,
        )
        retry_parsed, retry_error = parse_diagnosis_guided_repair_response(
            retry_response, expected_name, original, diagnosis, accepted_refs,
        )
        if not retry_error:
            parsed, error = retry_parsed, ""
        else:
            error = f"initial: {error}; format retry: {retry_error}"
    return {
        "status": "completed" if not error else "parse_error",
        "response": response,
        "format_retry_used": bool(retry_response),
        "format_retry_response": retry_response,
        "model_repair": parsed,
        "parse_error": error,
        "repair_call_used": True,
    }


def run_repairs(
    args: argparse.Namespace,
    evidence: Sequence[Mapping[str, Any]],
    diagnoses: Sequence[Mapping[str, Any]],
    client: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    trace_dir = output_dir / "repair_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    diagnosis_by_id = _by_id(diagnoses)
    results: Dict[str, Dict[str, Any]] = {}
    pending = []
    needs_model = False
    for record in evidence:
        instance_id = str(record.get("instance_id", "") or "")
        original = str(record.get("original_code", "") or "")
        path = trace_dir / f"{instance_id}.json"
        diagnosis_record = diagnosis_by_id.get(instance_id, {})
        diagnosis_sha256 = _object_sha(diagnosis_record.get("model_diagnosis", {}) or {})
        if args.resume and path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (
                cached.get("original_code_sha256") == _sha(original)
                and cached.get("diagnosis_sha256") == diagnosis_sha256
                and cached.get("status") == "completed"
            ):
                results[instance_id] = cached
                continue
        model_diagnosis = diagnosis_record.get("model_diagnosis", {}) or {}
        if diagnosis_record.get("status") == "completed" and model_diagnosis.get("decision") == "repair":
            needs_model = True
        pending.append((record, diagnosis_record, path))
    if needs_model and client is None:
        client = _model_client(args)

    def base_result(
        record: Mapping[str, Any],
        diagnosis_record: Mapping[str, Any],
        *,
        status: str,
        after: str,
        repair_call_used: bool,
        error: str = "",
    ) -> Dict[str, Any]:
        original = str(record.get("original_code", "") or "")
        item = {
            "instance_id": str(record.get("instance_id", "") or ""),
            "status": status,
            "original_code_sha256": _sha(original),
            "input_origin": getattr(args, "input_origin", "original_generated_jsonl"),
            "evidence_status": record.get("status"),
            "diagnosis_status": diagnosis_record.get("status", "missing"),
            "diagnosis_sha256": _object_sha(diagnosis_record.get("model_diagnosis", {}) or {}),
            "diagnosis_decision": (diagnosis_record.get("model_diagnosis", {}) or {}).get("decision", ""),
            "repair_call_used": repair_call_used,
            "code_before": original,
            "code_after": after,
            "changed": after != original,
        }
        if error:
            item["error"] = error
        return item

    def work(record: Mapping[str, Any], diagnosis_record: Mapping[str, Any]) -> Dict[str, Any]:
        instance_id = str(record.get("instance_id", "") or "")
        original = str(record.get("original_code", "") or "")
        if diagnosis_record.get("status") != "completed":
            return base_result(
                record,
                diagnosis_record,
                status="diagnosis_error",
                after=original,
                repair_call_used=False,
                error=str(diagnosis_record.get("parse_error") or diagnosis_record.get("error") or "missing diagnosis"),
            )
        diagnosis = diagnosis_record.get("model_diagnosis", {}) or {}
        if diagnosis.get("decision") == "retain":
            return base_result(
                record, diagnosis_record, status="completed", after=original, repair_call_used=False,
            )
        if diagnosis.get("decision") != "repair":
            return base_result(
                record, diagnosis_record, status="diagnosis_error", after=original,
                repair_call_used=False, error="diagnosis has no valid decision",
            )
        try:
            useful = select_useful_evidence(
                diagnosis,
                record.get("h1_evidence", {}) or {},
                record.get("h2_evidence", {}) or {},
            )
            prompt = build_diagnosis_guided_repair_prompt(
                original,
                record.get("target", {}) or {},
                diagnosis,
                useful,
            )
            stage = _complete_repair(
                client,
                prompt,
                str(record.get("target", {}).get("name", "") or ""),
                original,
                diagnosis,
                useful.get("useful_refs", []),
            )
            after = stage.get("model_repair", {}).get("revised_code", "") if stage["status"] == "completed" else ""
            if not isinstance(after, str) or not after.strip():
                after = original
            return {
                **base_result(
                    record, diagnosis_record, status=str(stage["status"]), after=after, repair_call_used=True,
                ),
                **stage,
                "useful_evidence": useful,
            }
        except Exception as exc:
            return base_result(
                record,
                diagnosis_record,
                status="model_error",
                after=original,
                repair_call_used=True,
                error=f"{type(exc).__name__}: {exc}",
            )

    with ThreadPoolExecutor(max_workers=max(1, args.llm_workers)) as executor:
        futures = {
            executor.submit(work, record, diagnosis_record): path
            for record, diagnosis_record, path in pending
        }
        completed = 0
        for future in as_completed(futures):
            item = future.result()
            completed += 1
            results[str(item["instance_id"])] = item
            atomic_write_json(futures[future], item)
            print(f"repair {completed}/{len(pending)} {item['instance_id']} {item['status']}", flush=True)
    ordered = [results[str(item.get("instance_id", ""))] for item in evidence]
    atomic_write_jsonl(output_dir / "repair_traces.jsonl", ordered)
    return ordered


def build_revised_records(
    instances: Sequence[Mapping[str, Any]],
    generated: Mapping[str, str],
    repairs: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    repair_by_id = _by_id(repairs)
    result = []
    seen = set()
    for instance in instances:
        instance_id = str(instance.get("instance_id", "") or "")
        if not instance_id or instance_id in seen:
            raise RuntimeError(f"invalid or duplicate instance_id: {instance_id}")
        seen.add(instance_id)
        original = generated.get(instance_id)
        if not isinstance(original, str) or not original.strip():
            raise RuntimeError(f"missing original generated code: {instance_id}")
        after = repair_by_id.get(instance_id, {}).get("code_after", original)
        if not isinstance(after, str) or not after.strip():
            after = original
        result.append({"instance_id": instance_id, "code": after})
    return result


def _insufficient_balance(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    return [
        {"instance_id": str(item.get("instance_id", "") or ""), "error": str(item.get("error", "") or "")}
        for item in records
        if item.get("status") == "model_error"
        and ("HTTP 402" in str(item.get("error", "") or "") or "Insufficient Balance" in str(item.get("error", "") or ""))
    ]


def build_summary(
    args: argparse.Namespace,
    evidence: Sequence[Mapping[str, Any]],
    diagnoses: Sequence[Mapping[str, Any]],
    repairs: Sequence[Mapping[str, Any]],
    revised: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    diagnosis_payloads = [
        item.get("model_diagnosis", {}) or {}
        for item in diagnoses if item.get("status") == "completed"
    ]
    return {
        "pipeline": (
            "original code -> TF-IDF semantic API candidates + "
            "called API definitions and non-target usage examples -> diagnosis -> repair"
        ),
        "original_generated_path": str(Path(args.generated).resolve()),
        "original_generated_basename": Path(args.generated).name,
        "instances": len(evidence),
        "feedback_instances": len(evidence),
        "final_output_records": len(revised),
        "carried_forward_original_instances": max(0, len(revised) - len(evidence)),
        "repair_eligible_instances": sum(item.get("decision") == "repair" for item in diagnoses),
        "input_origin": getattr(args, "input_origin", "original_generated_jsonl"),
        "manual_failures_only": bool(getattr(args, "manual_failures_only", False)),
        "test_filter_used": bool(args.pretested_failures_only or getattr(args, "manual_failures_only", False)),
        "pretested_failures_only": bool(args.pretested_failures_only),
        "pretest_summary": str(args.pretest_summary or ""),
        "repair_allowlist_used": False,
        "llm_diagnosis_records": len(diagnoses),
        "llm_repair_calls": sum(bool(item.get("repair_call_used")) for item in repairs),
        "evidence_statuses": dict(Counter(str(item.get("status", "missing")) for item in evidence)),
        "h1_retrieval_strategy": "tfidf_semantic_api_retrieval",
        "h1_tfidf_candidate_count": sum(
            len((item.get("h1_evidence", {}) or {}).get("candidate_pool", [])) for item in evidence
        ),
        "h1_tfidf_indexed_api_count": sum(
            int((item.get("h1_evidence", {}) or {}).get("indexed_api_count", 0)) for item in evidence
        ),
        "h1_tfidf_query_token_count": sum(
            int((item.get("h1_evidence", {}) or {}).get("query_token_count", 0)) for item in evidence
        ),
        "h1_full_source_candidates_in_diagnosis": sum(
            bool(candidate.get("include_source_in_diagnosis"))
            for item in evidence
            for candidate in (item.get("h1_evidence", {}) or {}).get("candidate_pool", [])
        ),
        "h2_original_calls_analyzed": sum(len((item.get("h2_evidence", {}) or {}).get("calls", [])) for item in evidence),
        "h2_api_definitions": sum(
            len(call.get("api_definitions", []) or [])
            for item in evidence
            for call in (item.get("h2_evidence", {}) or {}).get("calls", [])
        ),
        "h2_usage_examples": sum(
            len(definition.get("usage_examples", []) or [])
            for item in evidence
            for call in (item.get("h2_evidence", {}) or {}).get("calls", [])
            for definition in call.get("api_definitions", []) or []
        ),
        "h2_usage_source": "indexed_internal_imports",
        "h2_indexed_caller_records": sum(
            int((item.get("h2_evidence", {}) or {}).get("usage_index_record_count", 0))
            for item in evidence
        ),
        "h2_indexed_api_relations": sum(
            int((item.get("h2_evidence", {}) or {}).get("usage_index_api_count", 0))
            for item in evidence
        ),
        "diagnosis_statuses": dict(Counter(str(item.get("status", "missing")) for item in diagnoses)),
        "diagnosis_decisions": dict(Counter(str(item.get("decision", "missing")) for item in diagnoses)),
        "diagnosed_h1_instances": sum("H1" in (item.get("patterns", []) or []) for item in diagnoses),
        "diagnosed_h2_instances": sum("H2" in (item.get("patterns", []) or []) for item in diagnoses),
        "useful_evidence_refs": sum(
            len(issue.get("useful_evidence_refs", []) or [])
            for diagnosis in diagnosis_payloads
            for issue in diagnosis.get("issues", []) or []
            if isinstance(issue, Mapping)
        ),
        "repair_statuses": dict(Counter(str(item.get("status", "missing")) for item in repairs)),
        "repair_calls_attempted": sum(bool(item.get("repair_call_used")) for item in repairs),
        "retain_without_repair_call": sum(
            item.get("diagnosis_decision") == "retain" and not item.get("repair_call_used")
            for item in repairs
        ),
        "changed_instances": sum(bool(item.get("changed")) for item in repairs),
        "diagnosis_format_retry_count": sum(bool(item.get("format_retry_used")) for item in diagnoses),
        "repair_format_retry_count": sum(bool(item.get("format_retry_used")) for item in repairs),
        "revised_records": len(revised),
        "all_repair_inputs_match_original_hash": all(
            item.get("original_code_sha256") == _sha(str(item.get("code_before", "")))
            for item in repairs if item.get("code_before") is not None
        ),
        "gold_target_body_used": False,
        "gold_patch_used": False,
        "test_patch_used": False,
        "real_test_output_in_prompt": False,
        "code_gate_enabled": False,
        "test_rollback_enabled": False,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", required=True)
    parser.add_argument("--final-instances", default="")
    parser.add_argument("--generated", required=True)
    parser.add_argument("--input-origin", default="original_generated_jsonl",
                        choices=["original_generated_jsonl", "after_compile_feedback"])
    parser.add_argument("--manual-failures-only", action="store_true",
                        help="The supplied instance list was selected manually after external testing")
    parser.add_argument("--pretested-failures-only", action="store_true")
    parser.add_argument("--pretest-summary", default="")
    parser.add_argument("--api-library-dir", required=True)
    parser.add_argument("--internal-usage-dir", required=True)
    parser.add_argument("--target-docs", default="")
    parser.add_argument("--target-source-root", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--h1-top-k", type=int, default=20)
    parser.add_argument("--h1-full-source-top-k", type=int, default=5)
    parser.add_argument("--max-api-source-lines", type=int, default=60)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--max-api-definitions-per-call", type=int, default=5)
    parser.add_argument("--max-usage-examples-per-api", type=int, default=3)
    parser.add_argument("--llm-workers", type=int, default=4)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=64000)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"], default="low")
    parser.add_argument("--disable-thinking", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.h1_top_k < 1:
        raise ValueError("H1 top-k must be positive")
    if args.h1_full_source_top_k < 0 or args.h1_full_source_top_k > args.h1_top_k:
        raise ValueError("H1 full-source top-k must satisfy 0 <= value <= H1 top-k")
    if args.pretested_failures_only and (
        not args.pretest_summary or not Path(args.pretest_summary).is_file()
    ):
        raise FileNotFoundError(
            f"pretested-failures-only requires an existing --pretest-summary: {args.pretest_summary}"
        )
    expanded_ids = []
    for value in args.instance_id or []:
        expanded_ids.extend(item.strip() for item in str(value).split(",") if item.strip())
    args.instance_id = expanded_ids
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "run_state.json", {
        "status": "running",
        "stage": args.stage,
        "message": "A revised_code.jsonl is valid only when this state becomes completed.",
    })
    instances, generated, docs = _selected_instances(args)
    final_instances = load_final_instances(args.final_instances, instances, generated)
    atomic_write_json(output_dir / "input_manifest.json", {
        "generated_path": str(Path(args.generated).resolve()),
        "generated_basename": Path(args.generated).name,
        "selected_instances": len(instances),
        "feedback_instances": len(instances),
        "final_instances_path": str(Path(args.final_instances).resolve()) if args.final_instances else "",
        "final_output_instances": len(final_instances),
        "input_origin": args.input_origin,
        "manual_failures_only": args.manual_failures_only,
        "test_filter_used": bool(args.pretested_failures_only or args.manual_failures_only),
        "pretested_failures_only": bool(args.pretested_failures_only),
        "pretest_summary": str(Path(args.pretest_summary).resolve()) if args.pretest_summary else "",
        "repair_allowlist_used": False,
        "llm_function_partition_used": False,
        "codesage_used": False,
        "jscpd_used": False,
        "nicad_used": False,
        "tfidf_used": True,
        "h2_usage_source": "indexed_internal_imports",
        "internal_usage_dir": str(Path(args.internal_usage_dir).resolve()),
        "h1_retrieval_strategy": "tfidf_semantic_api_retrieval",
        "h1_top_k": args.h1_top_k,
        "h1_full_source_top_k": args.h1_full_source_top_k,
        "llm_diagnosis_used": True,
        "diagnosis_policy": "moderately_permissive_evidence_grounded_h1_h2",
        "diagnosis_guided_repair_used": True,
        "code_sha256_by_instance": {
            str(item.get("instance_id", "")): _sha(generated.get(str(item.get("instance_id", "")), ""))
            for item in instances
        },
    })
    evidence = run_evidence(args, instances, generated, docs) if args.stage in {"evidence", "all"} else _records(output_dir / "evidence.jsonl")
    if len(evidence) != len(instances):
        raise RuntimeError(f"evidence count mismatch: {len(evidence)} != {len(instances)}")
    if args.stage == "evidence":
        atomic_write_json(output_dir / "summary.json", build_summary(args, evidence, [], [], []))
        atomic_write_json(output_dir / "run_state.json", {"status": "stage_completed", "stage": "evidence", "records": len(evidence)})
        return 0
    diagnoses = run_diagnoses(args, evidence) if args.stage in {"diagnosis", "all"} else _records(output_dir / "diagnosis_traces.jsonl")
    if len(diagnoses) != len(instances):
        raise RuntimeError(f"diagnosis count mismatch: {len(diagnoses)} != {len(instances)}")
    balance_errors = _insufficient_balance(diagnoses)
    if balance_errors:
        atomic_write_json(output_dir / "summary.json", build_summary(args, evidence, diagnoses, [], []))
        atomic_write_json(output_dir / "run_state.json", {
            "status": "blocked_insufficient_balance",
            "stage": "diagnosis",
            "failed_instances": len(balance_errors),
            "message": "The model endpoint reported insufficient balance. No final revised_code.jsonl was produced.",
        })
        raise RuntimeError(
            f"Model balance exhausted during diagnosis for {len(balance_errors)} instances; recharge and rerun with RESUME=1"
        )
    if args.stage == "diagnosis":
        atomic_write_json(output_dir / "summary.json", build_summary(args, evidence, diagnoses, [], []))
        atomic_write_json(output_dir / "run_state.json", {
            "status": "stage_completed", "stage": "diagnosis", "records": len(diagnoses),
        })
        return 0
    repairs = run_repairs(args, evidence, diagnoses)
    balance_errors = _insufficient_balance(repairs)
    if balance_errors:
        atomic_write_json(output_dir / "summary.json", build_summary(args, evidence, diagnoses, repairs, []))
        atomic_write_json(output_dir / "run_state.json", {
            "status": "blocked_insufficient_balance",
            "stage": "repair",
            "failed_instances": len(balance_errors),
            "message": "The model endpoint reported insufficient balance. No final revised_code.jsonl was produced.",
        })
        raise RuntimeError(
            f"Model balance exhausted during repair for {len(balance_errors)} instances; recharge and rerun with RESUME=1"
        )
    revised = build_revised_records(final_instances, generated, repairs)
    atomic_write_jsonl(output_dir / "revised_code.jsonl", revised)
    atomic_write_json(output_dir / "summary.json", build_summary(args, evidence, diagnoses, repairs, revised))
    atomic_write_json(output_dir / "run_state.json", {
        "status": "completed",
        "stage": "repair",
        "revised_records": len(revised),
        "feedback_instances": len(instances),
        "carried_forward_original_instances": max(0, len(revised) - len(instances)),
        "changed_instances": sum(bool(item.get("changed")) for item in repairs),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
