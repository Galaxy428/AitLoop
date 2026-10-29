#!/usr/bin/env python3
"""验证 Python 仓库 API 补全 Skill 的结构化任务。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


def _relative_path(value: Any, field: str, errors: list[str], *, allow_directory: bool = False) -> str:
    text = str(value or "").strip().replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts:
        errors.append(f"{field} 必须是仓库内的非穿越相对路径")
    if not allow_directory and text and not text.endswith(".py"):
        errors.append(f"{field} 必须指向 Python 文件")
    return text


def validate_task(data: Any) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return {}, ["任务必须是 JSON 对象"]
    task = dict(data)

    if task.get("schema_version") != 1:
        errors.append("schema_version 必须为 1")
    task_id = str(task.get("task_id", "") or "").strip()
    if not task_id or any(char.isspace() for char in task_id) or "/" in task_id or "\\" in task_id:
        errors.append("task_id 必须是非空且可安全用作路径的标识符")
    repository_text = str(task.get("repository", "") or "").strip()
    repository = Path(repository_text).expanduser()
    if not repository.is_absolute() and not PurePosixPath(repository_text).is_absolute():
        errors.append("repository 必须是绝对路径")
    if task.get("language") != "python":
        errors.append("language 必须为 python")

    repository_state = task.get("repository_state")
    if not isinstance(repository_state, Mapping):
        errors.append("repository_state 必须是对象")
    else:
        for field in ("head", "branch"):
            if not isinstance(repository_state.get(field, ""), str):
                errors.append(f"repository_state.{field} 必须是字符串")
        dirty_paths = repository_state.get("dirty_paths")
        if not isinstance(dirty_paths, list) or any(not isinstance(item, str) for item in dirty_paths):
            errors.append("repository_state.dirty_paths 必须是字符串列表")

    intent = task.get("task")
    if not isinstance(intent, Mapping):
        errors.append("task 必须是对象")
    else:
        for field in ("request", "summary"):
            if not str(intent.get(field, "") or "").strip():
                errors.append(f"task.{field} 不能为空")
        for field in ("assumptions", "clarifications"):
            value = intent.get(field, [])
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                errors.append(f"task.{field} 必须是字符串列表")

    target_files = task.get("target_files")
    if not isinstance(target_files, list):
        errors.append("target_files 必须是列表")
    else:
        for index, path in enumerate(target_files):
            _relative_path(path, f"target_files[{index}]", errors)

    target_symbols = task.get("target_symbols")
    if not isinstance(target_symbols, list):
        errors.append("target_symbols 必须是列表")
    else:
        for index, symbol in enumerate(target_symbols):
            if not isinstance(symbol, Mapping):
                errors.append(f"target_symbols[{index}] 必须是对象")
                continue
            _relative_path(symbol.get("path"), f"target_symbols[{index}].path", errors)
            for field in ("qualified_name", "signature"):
                if not str(symbol.get(field, "") or "").strip():
                    errors.append(f"target_symbols[{index}].{field} 不能为空")
            has_start = "start_line" in symbol
            has_end = "end_line" in symbol
            if has_start != has_end:
                errors.append(f"target_symbols[{index}] 必须同时提供 start_line 和 end_line")
            elif has_start:
                start = symbol.get("start_line")
                end = symbol.get("end_line")
                if (
                    not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                    or start < 1
                    or end < start
                ):
                    errors.append(f"target_symbols[{index}] 的行区间无效")

    scope = task.get("allowed_scope")
    if not isinstance(scope, Mapping):
        errors.append("allowed_scope 必须是对象")
    else:
        paths = scope.get("paths")
        if not isinstance(paths, list) or not paths:
            errors.append("allowed_scope.paths 必须是非空列表")
        else:
            for index, path in enumerate(paths):
                _relative_path(path, f"allowed_scope.paths[{index}]", errors, allow_directory=True)
        if not isinstance(scope.get("allow_new_files"), bool):
            errors.append("allowed_scope.allow_new_files 必须是布尔值")

    constraints = task.get("constraints", [])
    if not isinstance(constraints, list) or any(not isinstance(item, str) for item in constraints):
        errors.append("constraints 必须是字符串列表")

    commands = task.get("validation_commands")
    if not isinstance(commands, list) or not commands:
        errors.append("validation_commands 至少包含一个命令")
    else:
        required = 0
        for index, command in enumerate(commands):
            if not isinstance(command, Mapping) or not str(command.get("command", "") or "").strip():
                errors.append(f"validation_commands[{index}] 必须包含非空 command")
                continue
            if not isinstance(command.get("required"), bool):
                errors.append(f"validation_commands[{index}].required 必须是布尔值")
            elif command["required"]:
                required += 1
            timeout = command.get("timeout_seconds")
            if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 1:
                errors.append(f"validation_commands[{index}].timeout_seconds 必须是正整数")
        if required == 0:
            errors.append("validation_commands 至少有一个 required=true 的命令")

    budget = task.get("context_budget")
    if not isinstance(budget, Mapping):
        errors.append("context_budget 必须是对象")
    else:
        names = ("max_tokens", "target", "related", "api", "tests")
        values: dict[str, int] = {}
        for name in names:
            value = budget.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"context_budget.{name} 必须是非负整数")
            else:
                values[name] = value
        if len(values) == len(names) and sum(values[name] for name in names[1:]) != values["max_tokens"]:
            errors.append("context_budget 各分类预算之和必须等于 max_tokens")

    retrieval = task.get("retrieval")
    if not isinstance(retrieval, Mapping):
        errors.append("retrieval 必须是对象")
    else:
        query = retrieval.get("query")
        if not isinstance(query, Mapping):
            errors.append("retrieval.query 必须是对象")
        else:
            func_name = str(query.get("func_name", "") or "")
            brief = str(query.get("docstring_brief", "") or "")
            detail = str(query.get("docstring_detail", "") or "")
            if not func_name.strip():
                errors.append("retrieval.query.func_name 不能为空")
            expected_query = func_name + "\n\n" + brief + "\n\n" + detail
            if query.get("text") != expected_query:
                errors.append(
                    "retrieval.query.text 必须由 func_name、docstring_brief、docstring_detail 精确拼接"
                )
            expected_hash = hashlib.sha256(expected_query.encode("utf-8")).hexdigest()
            if query.get("sha256") != expected_hash:
                errors.append("retrieval.query.sha256 与精确查询文本不一致")
        recall = retrieval.get("recall_top_k")
        rerank = retrieval.get("rerank_top_k")
        if not isinstance(recall, int) or isinstance(recall, bool) or recall < 1:
            errors.append("retrieval.recall_top_k 必须是正整数")
        if not isinstance(rerank, int) or isinstance(rerank, bool) or rerank < 1:
            errors.append("retrieval.rerank_top_k 必须是正整数")
        if isinstance(recall, int) and isinstance(rerank, int) and rerank > recall:
            errors.append("retrieval.rerank_top_k 不能大于 recall_top_k")
        model_path_text = str(retrieval.get("model_path", "") or "")
        if not model_path_text or not (Path(model_path_text).is_absolute() or PurePosixPath(model_path_text).is_absolute()):
            errors.append("retrieval.model_path 必须是绝对路径")
        if retrieval.get("min_usage_frequency") != 2:
            errors.append("retrieval.min_usage_frequency 必须为 2")

    feedback = task.get("feedback")
    if not isinstance(feedback, Mapping):
        errors.append("feedback 必须是对象")
    else:
        for field in ("compile_rounds", "api_rounds"):
            value = feedback.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 5:
                errors.append(f"feedback.{field} 必须是 0 到 5 的整数")
        if "nicad" in feedback:
            errors.append("feedback.nicad 已停用，请改为 feedback.tfidf")
        tfidf = feedback.get("tfidf")
        if not isinstance(tfidf, Mapping):
            errors.append("feedback.tfidf 必须是对象")
        else:
            top_k = tfidf.get("top_k")
            full = tfidf.get("full_source_top_k")
            if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
                errors.append("feedback.tfidf.top_k 必须是正整数")
            if (not isinstance(full, int) or isinstance(full, bool) or full < 0
                    or isinstance(top_k, int) and full > top_k):
                errors.append("feedback.tfidf.full_source_top_k 必须是 0 到 top_k 的整数")

    rounds = task.get("max_repair_rounds")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 0 <= rounds <= 5:
        errors.append("max_repair_rounds 必须是 0 到 5 的整数")

    artifacts = task.get("artifacts")
    if not isinstance(artifacts, Mapping):
        errors.append("artifacts 必须是对象")
    else:
        _relative_path(artifacts.get("run_dir"), "artifacts.run_dir", errors, allow_directory=True)

    return task, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.task.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"valid": False, "errors": [str(exc)]}, ensure_ascii=False, indent=2))
        return 2
    normalized, errors = validate_task(data)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps({"valid": True, "task": normalized}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
