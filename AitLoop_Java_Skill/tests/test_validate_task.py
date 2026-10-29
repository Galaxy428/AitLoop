from __future__ import annotations

import importlib.util
import hashlib
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_task.py"
SPEC = importlib.util.spec_from_file_location("validate_task", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def valid_task():
    func_name = "public byte[] loadCache(String key)"
    brief = "读取缓存"
    detail = "返回指定键的字节内容"
    text = func_name + "\n\n" + brief + "\n\n" + detail
    return {
        "schema_version": 1,
        "task_id": "20260905T120000Z-add-cache",
        "repository": "/tmp/repository",
        "repository_state": {"head": "abc123", "branch": "main", "dirty_paths": []},
        "language": "java",
        "task": {"request": "添加缓存", "summary": "为加载器添加缓存", "assumptions": [], "clarifications": []},
        "target_files": ["src/main/java/p/Cache.java"],
        "target_symbols": [{"path": "src/main/java/p/Cache.java", "qualified_name": "p.Cache.loadCache", "signature": func_name}],
        "allowed_scope": {"paths": ["src/main/java/p/Cache.java"], "allow_new_files": False},
        "constraints": ["保持公开签名"],
        "validation_commands": [{"command": "mvn -q -DskipTests compile", "required": True, "timeout_seconds": 600}],
        "context_budget": {"max_tokens": 24000, "target": 9000, "related": 5000, "api": 7000, "tests": 3000},
        "retrieval": {
            "query": {
                "func_name": func_name,
                "docstring_brief": brief,
                "docstring_detail": detail,
                "text": text,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            },
            "model_path": "",
            "min_usage_frequency": 2,
            "recall_top_k": 50,
            "rerank_top_k": 30,
        },
        "feedback": {"compile_rounds": 3, "api_rounds": 1, "tfidf": {"top_k": 20, "full_source_top_k": 5}},
        "max_repair_rounds": 3,
        "artifacts": {"run_dir": ".codex/java-api-completion/runs/example"},
    }


class ValidateTaskTests(unittest.TestCase):
    def test_accepts_valid_task(self):
        normalized, errors = MODULE.validate_task(valid_task())
        self.assertEqual(errors, [])
        self.assertEqual(normalized["language"], "java")

    def test_rejects_legacy_two_field_query(self):
        task = valid_task()
        task["retrieval"]["query"] = {
            "method_signature": "public byte[] loadCache(String key)",
            "method_description": "读取缓存",
        }
        _, errors = MODULE.validate_task(task)
        self.assertTrue(any("retrieval.query.func_name" in error for error in errors))
        self.assertTrue(any("精确拼接" in error for error in errors))

    def test_rejects_relative_repository_and_python(self):
        task = valid_task()
        task["repository"] = "relative/repository"
        task["language"] = "python"
        _, errors = MODULE.validate_task(task)
        self.assertIn("repository 必须是绝对路径", errors)
        self.assertIn("language 必须为 java", errors)

    def test_rejects_path_traversal(self):
        task = valid_task()
        task["target_files"] = ["../secret.java"]
        _, errors = MODULE.validate_task(task)
        self.assertTrue(any("非穿越" in error for error in errors))

    def test_requires_validation_command(self):
        task = valid_task()
        task["validation_commands"] = []
        _, errors = MODULE.validate_task(task)
        self.assertIn("validation_commands 至少包含一个命令", errors)

    def test_rejects_budget_mismatch(self):
        task = valid_task()
        task["context_budget"]["api"] = 1
        _, errors = MODULE.validate_task(task)
        self.assertIn("context_budget 各分类预算之和必须等于 max_tokens", errors)

    def test_rejects_rerank_larger_than_recall(self):
        task = valid_task()
        task["retrieval"]["recall_top_k"] = 5
        _, errors = MODULE.validate_task(task)
        self.assertIn("retrieval.rerank_top_k 不能大于 recall_top_k", errors)

    def test_rejects_rewritten_retrieval_query(self):
        task = valid_task()
        task["retrieval"]["query"]["text"] = "模型自行概括后的查询"
        _, errors = MODULE.validate_task(task)
        self.assertTrue(any("精确拼接" in error for error in errors))

    def test_rejects_repair_rounds_above_limit(self):
        task = valid_task()
        task["max_repair_rounds"] = 6
        _, errors = MODULE.validate_task(task)
        self.assertIn("max_repair_rounds 必须是 0 到 5 的整数", errors)

    def test_rejects_retired_clone_configuration(self):
        task = valid_task()
        task["feedback"]["nicad"] = {"granularity": "blocks"}
        _, errors = MODULE.validate_task(task)
        self.assertTrue(any("已停用" in error for error in errors))

    def test_rejects_invalid_tfidf_limits(self):
        for config in ({"top_k": 0, "full_source_top_k": 0},
                       {"top_k": 20, "full_source_top_k": 21},
                       {"top_k": True, "full_source_top_k": 0},
                       {"top_k": 20, "full_source_top_k": False}):
            task = valid_task()
            task["feedback"]["tfidf"] = config
            _, errors = MODULE.validate_task(task)
            self.assertTrue(any("feedback.tfidf" in error for error in errors))


if __name__ == "__main__":
    unittest.main()

