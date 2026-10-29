#!/usr/bin/env python3
"""工程版重排、生成、编译反馈与 API 诊断/修复提示词协议。"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _compact(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[:limit] + "..."


def shuffled_rerank_candidates(task_id: str, candidates: Sequence[Mapping[str, Any]], limit: int = 30):
    selected = [dict(item) for item in candidates[:limit]]
    indices = list(range(len(selected)))
    random.Random(int(hashlib.sha256(task_id.encode()).hexdigest()[:16], 16)).shuffle(indices)
    return [(number, raw + 1, selected[raw]) for number, raw in enumerate(indices, 1)]


def build_rerank_prompt(task: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> tuple[str, list[str]]:
    """复现 judge-v1：top50 去重、展示 top30、确定性打乱、独立判断直接调用概率。"""
    unique: list[Mapping[str, Any]] = []
    seen = set()
    for item in candidates[:50]:
        api_id = str(item.get("api_id", ""))
        if api_id and api_id not in seen:
            seen.add(api_id)
            unique.append(item)
    display = shuffled_rerank_candidates(str(task.get("task_id", "task")), unique)
    display_ids = [str(item.get("api_id")) for _, _, item in display]
    query = task.get("retrieval", {}).get("query", {})
    lines = [
        "你是 Python API 直接调用重排评审。请按目标实现中被直接使用的可能性排序候选 API。",
        "raw_rank 是 CodeSage 信号；candidate_number 已确定性打乱，不代表排名。可基于证据自由升降。",
        "",
        f"repository: {task.get('repository', '')}",
        f"target_files: {json.dumps(task.get('target_files', []), ensure_ascii=False)}",
        f"task: {_compact(task.get('task', {}).get('summary', ''), 1200)}",
        f"func_name: {_compact(query.get('func_name', ''), 500)}",
        f"docstring_brief: {_compact(query.get('docstring_brief', ''), 900)}",
        f"docstring_detail: {_compact(query.get('docstring_detail', ''), 2200)}",
        "",
        "CodeSage candidates:",
    ]
    for number, raw_rank, api in display:
        doc_limit = 180
        source_limit = 180
        lines.extend([
            f"{number}. candidate_number={number}; raw_rank={raw_rank}; api_id={api.get('api_id', '')}",
            f"   type={api.get('api_type', '')}; signature={_compact(api.get('signature', ''), 220)}",
            f"   class={_compact(api.get('owner_class', ''), 100)}; package={_compact(api.get('package', ''), 160)}; frequency={api.get('usage_frequency', 0)}",
            f"   doc={_compact(api.get('docstring', ''), doc_limit)}",
        ])
        if source_limit:
            lines.append(f"   source_head={_compact(api.get('source', ''), source_limit)}")
    lines.extend([
        "",
        "逐项核对行为、receiver/类、参数、返回结构、状态修改、异常和包上下文。",
        "区分语义相关 API 与真正会直接调用的 API。",
        "只返回 JSON，不要 Markdown：",
        '{"confidence":"high|medium|low","top_candidate_numbers":[1],"promote_candidate_numbers":[],"demote_candidate_numbers":[],"short_rationale":"..."}',
        "top_candidate_numbers 必须给出全部候选的最终顺序，通常为 30 项。",
    ])
    return "\n".join(lines), display_ids


def parse_rerank_response(text: str, display_ids: Sequence[str], raw_ids: Sequence[str]) -> dict[str, Any]:
    """非法/空返回时保持 CodeSage 原顺序；有效前缀后接原始剩余项。"""
    match = re.search(r"\{.*\}", str(text or ""), re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    selected = []
    for value in data.get("top_candidate_numbers", []) if isinstance(data, dict) else []:
        try:
            index = int(value) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(display_ids) and display_ids[index] not in selected:
            selected.append(display_ids[index])
    order = [*selected, *(api_id for api_id in raw_ids if api_id not in selected)] if selected else list(raw_ids)
    return {
        "reranked_api_ids": order,
        "confidence": data.get("confidence", "low") if isinstance(data, dict) else "low",
        "changed_from_raw": order != list(raw_ids),
        "fallback": not bool(selected),
        "parsed": data,
    }


def build_target_file_context(repository: Path, target: Mapping[str, Any]) -> str:
    path = str(target.get("path", ""))
    source_path = repository / path
    if not source_path.is_file():
        return ""
    source = source_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=path)
    wanted = str(target.get("qualified_name", "")).split(".")[-1]
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == wanted
    ]
    if "start_line" in target and "end_line" in target:
        expected_start = int(target["start_line"])
        expected_end = int(target["end_line"])
        candidates = [
            node
            for node in candidates
            if not (
                int(getattr(node, "end_lineno", node.lineno)) < expected_start
                or int(node.lineno) > expected_end
            )
        ]
    found = candidates[0] if candidates else None
    if found:
        lines = source.splitlines(keepends=True)
        decorator_lines = [node.lineno for node in found.decorator_list]
        start = min([found.lineno, *decorator_lines])
        end = int(getattr(found, "end_lineno", found.lineno))
        indent = re.match(r"^\s*", lines[start - 1]).group(0)
        lines[start - 1 : end] = [indent + "# <TARGET_FUNCTION_TO_IMPLEMENT>\n"]
        return "".join(lines)
    lines = source.splitlines(keepends=True)
    start_line = int(target.get("start_line", 0) or 0)
    if start_line > 0:
        index = min(len(lines), max(0, start_line - 1))
        lines.insert(index, "# <TARGET_FUNCTION_TO_IMPLEMENT>\n")
        return "".join(lines)
    return source


def _tokens(text: str) -> Counter[str]:
    return Counter(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower()))


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    common = sum(left[key] * right[key] for key in left.keys() & right.keys())
    norm = math.sqrt(sum(v*v for v in left.values()) * sum(v*v for v in right.values()))
    return common / norm if norm else 0.0


def build_similar_function_context(database: Path, signature: str, description: str, recommended_ids: Sequence[str], limit: int = 4) -> str:
    """从当前仓库调用图找语义相似且调用至少一个推荐 API 的函数源码。"""
    db = sqlite3.connect(database)
    try:
        rows = db.execute(
            "SELECT api_id,signature,docstring,source FROM apis WHERE api_type IN ('module_function','async_module_function','class_method','async_class_method')"
        ).fetchall()
        recommended = set(recommended_ids)
        target_tokens = _tokens(f"{signature}\n{description}")
        scored = []
        for api_id, candidate_signature, docstring, source in rows:
            score = _cosine(target_tokens, _tokens(f"{candidate_signature}\n{docstring}"))
            scored.append((score, api_id, candidate_signature, source))
        scored.sort(key=lambda item: (-item[0], item[1]))
        blocks = []
        for score, api_id, candidate_signature, source in scored[:30]:
            called = {row[0] for row in db.execute("SELECT callee_api_id FROM call_edges WHERE caller_api_id=?", (api_id,))}
            if not (called & recommended):
                continue
            blocks.append(
                f"Similar function evidence; use its API call shape only when semantically applicable.\n"
                f"signature: {candidate_signature}\nsemantic_similarity: {score:.3f}\nsource:\n{source[:2600]}"
            )
            if len(blocks) >= limit:
                break
        return "\n\n".join(blocks)[:8000]
    finally:
        db.close()


def format_recommended_apis(candidates: Sequence[Mapping[str, Any]], limit: int = 15) -> str:
    """rich-context-no-api-source：提供元数据，不把 API 实现源码注入初始生成。"""
    blocks = []
    for index, api in enumerate(candidates[:limit], 1):
        blocks.append(
            f"{index}. type={api.get('api_type', '')}; signature={api.get('signature', '')}; "
            f"class={api.get('owner_class', '')}; package={api.get('package', '')}; "
            f"frequency={api.get('usage_frequency', 0)}; doc={_compact(api.get('docstring', ''), 600)}"
        )
    return "\n".join(blocks) if blocks else "无推荐 API"


def build_generation_prompt(task: Mapping[str, Any], target_context: str, candidates: Sequence[Mapping[str, Any]], similar_context: str) -> str:
    query = task.get("retrieval", {}).get("query", {})
    return f"""请实现一个可直接替换进真实仓库的 Python 目标函数。

函数签名：{query.get('func_name', '')}
简要文档：{query.get('docstring_brief', '')}
详细文档：{query.get('docstring_detail', '')}
目标文件：{json.dumps(task.get('target_files', []), ensure_ascii=False)}

目标文件上下文（目标实现体已省略）：
{target_context or '无'}

LLM 重排后的推荐 API（候选证据，不是必须使用列表）：
{format_recommended_apis(candidates)}

相似函数调用证据：
{similar_context or '无'}

在内部先核对输入输出、边界、可见 import、receiver、参数、返回结构、状态、异常和代码风格。只使用语义确实匹配的 0~3 个候选 API。若证据冲突，以函数签名、功能描述和目标文件上下文为准。

只输出一个完整、可替换的目标函数（含装饰器和 def/async def 行），不要 Markdown、解释或备选实现。保留目标签名；只添加确实需要的 import；不得修改允许范围外代码。"""


def build_compile_feedback_prompt(code: str, compile_result: Mapping[str, Any], target: Mapping[str, Any], static_context: str) -> str:
    payload = {
        "target": dict(target),
        "output_format": "输出完整修正后的候选代码，可包含 import、辅助类或函数，不要求只有一个函数",
        "target_static_context": static_context,
        "compile_command": compile_result.get("command"),
        "returncode": compile_result.get("returncode"),
        "stdout": str(compile_result.get("stdout", ""))[-12000:],
        "stderr": str(compile_result.get("stderr", ""))[-12000:],
        "current_code": code,
    }
    return "结合真实编译诊断、目标契约和静态上下文修复当前候选代码。允许按需要调整实现、控制流、算法和 API 选择，不限于语法层面的修改。编译通过不代表功能正确；仍须满足用户需求、公开调用契约和已授权的文件范围。不使用真实测试输出或参考目标实现。输出完整修正后的候选代码，可包含 import、辅助类或函数，不要 Markdown。\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def collect_evidence_refs(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in {"api_id", "call_id", "evidence_id", "definition_evidence_id"} and child:
                refs.add(str(child))
            refs.update(collect_evidence_refs(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            refs.update(collect_evidence_refs(child))
    return refs


def build_api_diagnosis_prompt(code: str, target: Mapping[str, Any], h1: Mapping[str, Any], h2: Mapping[str, Any]) -> str:
    visible_h1 = {**dict(h1), "candidate_pool": [
        {key: value for key, value in candidate.items()
         if key != "source" or candidate.get("include_source_in_diagnosis", False)}
        for candidate in h1.get("candidate_pool", [])
    ]}
    return """根据 H1 TF-IDF 语义 API 检索证据和 H2 API 定义/仓库调用示例诊断当前函数。TF-IDF 相似度只是候选信号，不代表行为等价或可安全替换；采用适度宽松但有具体证据支撑的筛选，逐项核对语义、参数、返回、状态、副作用、异常和边界。H1 默认 top 20，仅前 5 个展示完整源码。把问题定位到原代码精确行，并只引用实际存在的 evidence id。不使用克隆检测工具或克隆相似度。

只返回 JSON：
{"decision":"repair|retain","patterns":["H1","H2"],"issues":[{"issue_id":"I1","pattern":"H1|H2","code_span":{"start_line":1,"end_line":2},"diagnosis":"...","useful_evidence_refs":["H1A1"],"api_ids":["..."],"repair_suggestions":["..."]}],"summary":"..."}

Target:
%s

Current code:
%s

H1:
%s

H2:
%s""" % tuple(json.dumps(value, ensure_ascii=False, indent=2) if not isinstance(value, str) else value for value in (dict(target), code, visible_h1, dict(h2)))


def select_diagnosed_evidence(diagnosis: Mapping[str, Any], h1: Mapping[str, Any], h2: Mapping[str, Any]) -> dict[str, Any]:
    wanted = {
        str(ref)
        for issue in diagnosis.get("issues", [])
        for key in ("useful_evidence_refs", "api_ids")
        for ref in issue.get(key, [])
    }

    def records(value: Any) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        if isinstance(value, Mapping):
            direct = {
                str(value.get(key))
                for key in ("api_id", "call_id", "evidence_id", "definition_evidence_id")
                if value.get(key)
            }
            if direct & wanted:
                selected.append(dict(value))
            else:
                for child in value.values():
                    selected.extend(records(child))
        elif isinstance(value, list):
            for child in value:
                selected.extend(records(child))
        return selected

    return {"useful_refs": sorted(wanted), "h1_records": records(h1), "h2_records": records(h2)}


def build_api_repair_prompt(code: str, target: Mapping[str, Any], diagnosis: Mapping[str, Any], evidence: Mapping[str, Any]) -> str:
    payload = {"target": dict(target), "original_code": code, "diagnosis": dict(diagnosis), "selected_evidence": dict(evidence)}
    return "按照结构化诊断做最小局部修复。不得扩展到未诊断问题；保留签名、装饰器、缩进、返回/状态/异常契约。只返回 JSON：" + '{"revised_code":"完整目标函数","implemented_issue_ids":["I1"],"used_evidence_refs":[],"changes":[]}' + "\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)


__all__ = [name for name in globals() if name.startswith("build_") or name.startswith("parse_") or name in {"collect_evidence_refs", "format_recommended_apis", "select_diagnosed_evidence", "shuffled_rerank_candidates"}]
