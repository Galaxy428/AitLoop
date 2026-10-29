import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from java_api_search import load_query
from compile_check import validate_standalone
from repository_index_builder import _arity, internal_imports, project_prefix, select_import_overlap_files
from rerank_contract import parse_rerank_response


class JavaV4ContractTests(unittest.TestCase):
    def test_exact_query_contract(self):
        text = "public int f()\n\nbrief\n\ndetail"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "query.json"
            path.write_text(json.dumps({"func_name": "public int f()", "docstring_brief": "brief",
                                        "docstring_detail": "detail", "text": text,
                                        "sha256": hashlib.sha256(text.encode()).hexdigest()}), encoding="utf-8")
            self.assertEqual(load_query(path)["text"], text)

    def test_java_arity_handles_generic_commas(self):
        self.assertEqual(_arity("public Map<K,V> f(Map<K,V> x, int y)"), 2)

    def test_internal_imports_use_first_three_package_segments(self):
        source = "package a.b.c.d;\nimport a.b.c.X;\nimport static a.b.c.Y.z;\nimport x.y.Z;\n"
        prefix = project_prefix("a.b.c.d")
        self.assertEqual(prefix, "a.b.c")
        self.assertEqual(internal_imports(source, prefix), {"a.b.c.X", "a.b.c.Y.z"})

    def test_import_overlap_keeps_every_file_with_at_least_one_shared_import(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            target = "src/T.java"; paths = [target]
            (repo / "src").mkdir(); (repo / target).write_text(
                "package a.b.c;\nimport a.b.c.X;\nimport a.b.c.Y;\nclass T {}", encoding="utf-8")
            for index in range(5):
                path = f"src/C{index}.java"; paths.append(path)
                imports = "import a.b.c.X;\n" + ("import a.b.c.Y;\n" if index < 3 else "")
                (repo / path).write_text("package a.b.c;\n" + imports + "class C {}", encoding="utf-8")
            selected = select_import_overlap_files(repo=repo, paths=paths, target_file=target)
            self.assertEqual(selected.selected_files, tuple(f"src/C{index}.java" for index in range(5)))

    def test_rerank_fallback_preserves_codesage_order(self):
        raw = [{"api_id": "A1"}, {"api_id": "A2"}]
        displayed = [{"api_id": "A2", "candidate_number": "C1"}]
        parsed = parse_rerank_response("not-json", displayed, raw)
        self.assertFalse(parsed["parsed"])
        self.assertEqual(parsed["reranked_api_ids"], ["A1", "A2"])

    def test_standalone_parse_allows_anonymous_class_methods(self):
        class FakeAst:
            def parse(self, _code, mode="snippet"):
                self.mode = mode
                return {
                    "parse_error": "",
                    "apis": [
                        {"api_type": "method", "name": "requested"},
                        {"api_type": "method", "name": "run"},
                    ],
                }

        result = validate_standalone(
            "public void requested() { use(new Runnable() { public void run() {} }); }",
            FakeAst(),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["method_count"], 2)


if __name__ == "__main__":
    unittest.main()
