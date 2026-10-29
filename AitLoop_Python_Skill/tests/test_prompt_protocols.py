import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from api_evidence import build_h2_evidence, extract_generated_calls
from compile_check import compile_candidate
from prompt_protocols import (build_generation_prompt, build_rerank_prompt, parse_rerank_response,
                              select_diagnosed_evidence, build_compile_feedback_prompt,
                              build_api_diagnosis_prompt, build_api_repair_prompt,
                              build_target_file_context, collect_evidence_refs)


class PromptProtocolTests(unittest.TestCase):
    def setUp(self):
        self.task = {
            "task_id": "t1",
            "repository": "/repo",
            "task": {"summary": "读取缓存"},
            "target_files": ["pkg/cache.py"],
            "retrieval": {"query": {
                "func_name": "def load(key)",
                "docstring_brief": "读取键",
                "docstring_detail": "返回缓存内容",
                "text": "def load(key)\n\n读取键\n\n返回缓存内容",
            }},
        }
        self.candidates = [
            {"api_id": f"A{i}", "api_type": "module_function", "signature": f"def f{i}()", "usage_frequency": i}
            for i in range(1, 6)
        ]

    def test_rerank_is_deterministic_and_completes_raw_tail(self):
        first, ids1 = build_rerank_prompt(self.task, self.candidates)
        second, ids2 = build_rerank_prompt(self.task, self.candidates)
        self.assertEqual(first, second)
        self.assertEqual(ids1, ids2)
        result = parse_rerank_response('{"confidence":"high","top_candidate_numbers":[2]}', ids1, [f"A{i}" for i in range(1, 6)])
        self.assertEqual(result["reranked_api_ids"][0], ids1[1])
        self.assertEqual(set(result["reranked_api_ids"]), {f"A{i}" for i in range(1, 6)})

    def test_generation_omits_api_source(self):
        candidates = [{**self.candidates[0], "source": "SECRET_IMPLEMENTATION"}]
        prompt = build_generation_prompt(self.task, "target context", candidates, "similar source")
        self.assertNotIn("SECRET_IMPLEMENTATION", prompt)
        self.assertIn("def f1()", prompt)

    def test_extract_h2_call_shapes(self):
        result = extract_generated_calls("from pkg.api import helper\n\ndef target(x):\n    return helper(x, strict=True)\n")
        self.assertIsNone(result["parse_error"])
        call = result["calls"][0]
        self.assertEqual(call["call_expression"], "helper")
        self.assertEqual(call["keyword_args"][0]["name"], "strict")

    def test_compile_candidate_uses_copy(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            path = repo / "pkg.py"
            original = "class C:\n    def target(self, x):\n        pass\n"
            path.write_text(original, encoding="utf-8")
            result = compile_candidate(
                repo,
                {"path": "pkg.py", "qualified_name": "C.target"},
                "def target(self, x):\n    return x + 1",
            )
            self.assertTrue(result["passed"])
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_context_and_compile_use_recorded_lines_for_duplicate_names(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            source = (
                "class First:\n"
                "    def target(self):\n"
                "        return 'first'\n"
                "\n"
                "class Second:\n"
                "    def target(self):\n"
                "        raise NotImplementedError\n"
            )
            (repo / "pkg.py").write_text(source, encoding="utf-8")
            target = {
                "path": "pkg.py",
                "qualified_name": "target",
                "start_line": 5,
                "end_line": 7,
            }
            context = build_target_file_context(repo, target)
            self.assertIn("class First:", context)
            self.assertIn("return 'first'", context)
            self.assertIn("# <TARGET_FUNCTION_TO_IMPLEMENT>", context)
            self.assertNotIn("raise NotImplementedError", context)
            result = compile_candidate(
                repo, target, "def target(self):\n    return 'second-fixed'"
            )
            # The temporary compile directory is removed on return; selection is
            # asserted through the recorded source span instead.
            self.assertEqual(result["start_line"], 6)
            self.assertEqual(result["end_line"], 7)
            self.assertEqual(result["materialization_mode"], "replace_existing_symbol")

    def test_absent_target_uses_context_hint_and_standalone_compile(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            (repo / "pkg.py").write_text(
                "import math\n\ndef existing():\n    return math.pi\n",
                encoding="utf-8",
            )
            target = {
                "path": "pkg.py",
                "qualified_name": "new_target",
                "signature": "def new_target(value):",
                "start_line": 20,
                "end_line": 25,
                "location_policy": "context_hint",
                "output_mode": "standalone_function",
            }
            context = build_target_file_context(repo, target)
            self.assertIn("import math", context)
            self.assertIn("# <TARGET_FUNCTION_TO_IMPLEMENT>", context)
            result = compile_candidate(
                repo, target, "def new_target(value):\n    return value + 1"
            )
            self.assertTrue(result["passed"])
            self.assertEqual(result["materialization_mode"], "standalone_missing_symbol")

    def test_absent_target_file_has_context_marker_and_standalone_compile(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            target = {
                "path": "new/module.py",
                "qualified_name": "new_target",
                "signature": "def new_target():",
                "start_line": 1,
                "end_line": 3,
            }
            context = build_target_file_context(repo, target)
            self.assertEqual(context, "")
            result = compile_candidate(repo, target, "def new_target():\n    return 1")
            self.assertTrue(result["passed"])
            self.assertEqual(result["materialization_mode"], "standalone_missing_file")

    def test_repair_receives_only_diagnosed_evidence(self):
        selected = select_diagnosed_evidence(
            {"issues": [{"useful_evidence_refs": ["H1A2"], "api_ids": []}]},
            {"candidate_pool": [{"evidence_id": "H1A1", "api_id": "A1"}, {"evidence_id": "H1A2", "api_id": "A2"}]},
            {"calls": [{"call_id": "H2C1", "api_id": "A3"}]},
        )
        self.assertEqual([item["evidence_id"] for item in selected["h1_records"]], ["H1A2"])
        self.assertEqual(selected["h2_records"], [])

    def test_compile_allows_multiple_functions_and_imports(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            path = repo / "pkg.py"
            original = "def target(x):\n    pass\n"
            path.write_text(original, encoding="utf-8")
            candidate = "import math\nclass Helper: pass\ndef helper(x): return math.sqrt(x)\ndef target(x): return helper(x)"
            result = compile_candidate(repo, {"path": "pkg.py", "qualified_name": "target"}, candidate)
            self.assertTrue(result["passed"])
            self.assertEqual(result["returncode"], 0)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_invalid_candidate_reaches_real_compiler(self):
        with tempfile.TemporaryDirectory() as value:
            repo = Path(value)
            (repo / "pkg.py").write_text("def target(x):\n    pass\n", encoding="utf-8")
            result = compile_candidate(repo, {"path": "pkg.py", "qualified_name": "target"}, "def target(x)\n    return x")
            self.assertFalse(result["passed"])
            self.assertNotEqual(result["returncode"], 0)
            self.assertIn("SyntaxError", result["stderr"])
            self.assertIn("py_compile", result["command"])

    def test_h2_uses_sqlite_definition_and_usage(self):
        with tempfile.TemporaryDirectory() as value:
            database = Path(value) / "api.sqlite3"
            db = sqlite3.connect(database)
            db.executescript("""
                CREATE TABLE apis(api_id TEXT, qualified_name TEXT, name TEXT, api_type TEXT, signature TEXT,
                  module TEXT, owner_class TEXT, path TEXT, docstring TEXT, source TEXT, usage_frequency INTEGER);
                CREATE TABLE call_edges(caller_api_id TEXT, callee_api_id TEXT, line INTEGER, expression TEXT);
            """)
            db.execute("INSERT INTO apis VALUES(?,?,?,?,?,?,?,?,?,?,?)", ("A1", "helper", "helper", "module_function", "def helper(x)", "pkg.api", "", "pkg/api.py", "", "def helper(x): return x", 2))
            db.execute("INSERT INTO apis VALUES(?,?,?,?,?,?,?,?,?,?,?)", ("A2", "caller", "caller", "module_function", "def caller()", "pkg.use", "", "pkg/use.py", "", "def caller(): return helper(1)", 0))
            db.execute("INSERT INTO call_edges VALUES(?,?,?,?)", ("A2", "A1", 1, "helper"))
            db.commit()
            db.close()
            evidence = build_h2_evidence("def target(x):\n    return helper(x)\n", database, {"name": "target"})
            definition = evidence["calls"][0]["api_definitions"][0]
            self.assertEqual(definition["api_id"], "A1")
            self.assertEqual(len(definition["usage_examples"]), 1)

    def test_compile_prompt_allows_implementation_changes(self):
        prompt = build_compile_feedback_prompt("def target(x) return x", {"stderr": "SyntaxError: expected ':'"},
                                               {"name": "target"}, "import math")
        self.assertIn("SyntaxError", prompt)
        self.assertIn("算法和 API 选择", prompt)
        self.assertNotIn("不要改变业务语义", prompt)

    def test_diagnosis_hides_lower_ranked_source_but_repair_gets_selected_source(self):
        h1 = {"strategy": "tfidf_semantic_api_retrieval", "candidate_pool": [
            {"evidence_id": "H1A1", "api_id": "A1", "source": "VISIBLE_SOURCE", "include_source_in_diagnosis": True},
            {"evidence_id": "H1A6", "api_id": "A6", "signature": "def helper()", "source": "HIDDEN_SOURCE", "include_source_in_diagnosis": False},
        ]}
        prompt = build_api_diagnosis_prompt("def target(): pass", {}, h1, {})
        self.assertIn("VISIBLE_SOURCE", prompt)
        self.assertIn("def helper()", prompt)
        self.assertNotIn("HIDDEN_SOURCE", prompt)
        diagnosis = {"issues": [{"useful_evidence_refs": ["H1A6"]}]}
        selected = select_diagnosed_evidence(diagnosis, h1, {})
        repair_prompt = build_api_repair_prompt("def target(): pass", {}, diagnosis, selected)
        self.assertIn("HIDDEN_SOURCE", repair_prompt)
        self.assertNotIn("VISIBLE_SOURCE", repair_prompt)
        self.assertEqual(h1["candidate_pool"][1]["source"], "HIDDEN_SOURCE")

    def test_h2_definition_refs_are_collectable_and_selectable(self):
        evidence = {"calls": [{"api_definitions": [{"definition_evidence_id": "definition:A1", "source": "helper"}]}]}
        self.assertIn("definition:A1", collect_evidence_refs(evidence))
        selected = select_diagnosed_evidence({"issues": [{"useful_evidence_refs": ["definition:A1"]}]}, {}, evidence)
        self.assertEqual(selected["h2_records"][0]["source"], "helper")


if __name__ == "__main__":
    unittest.main()
