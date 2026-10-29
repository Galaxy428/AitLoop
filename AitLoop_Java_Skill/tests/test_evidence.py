from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from api_evidence import build_h2_evidence, extract_generated_calls
from codesage_embedder import DeterministicTestEmbedder
from java_api_index import update_repository_index
from java_ast import DEFAULT_PARSER_JAR, JavaAst
from tfidf_evidence import build_h1_evidence
from tfidf_retriever import build_h1_tfidf_evidence, split_words


SOURCE = '''package demo;
class Demo {
  String helper(String value) { return value.trim(); }
  String run(String value) { return helper(value); }
  String other(String value) { return helper(value); }
}
'''


@unittest.skipUnless(DEFAULT_PARSER_JAR.is_file(), "JavaParser JAR unavailable")
class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.repo = Path(cls.temporary.name)
        subprocess.run(["git", "init", "-q", str(cls.repo)], check=True)
        source = cls.repo / "src" / "main" / "java" / "demo" / "Demo.java"
        source.parent.mkdir(parents=True)
        source.write_text(SOURCE, encoding="utf-8")
        cls.state = cls.repo / ".codex" / "java-api-completion" / "index"
        cls.ast = JavaAst(cache_dir=cls.repo / "parser-cache")

        def writer(path, ids, vectors, dimension):
            del ids, vectors, dimension
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")

        update_repository_index(
            cls.repo,
            cls.state,
            DeterministicTestEmbedder(),
            ast=cls.ast,
            index_writer=writer,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_identifier_split(self):
        self.assertEqual(split_words("loadHTTP_Value"), ["load", "http", "value"])

    def test_h1_includes_low_frequency_and_hides_lower_source(self):
        catalog = [
            {"api_id": "target", "path": "Demo.java", "qualified_name": "Demo.run", "name": "run", "signature": "String run()", "source": "target"},
            {"api_id": "a", "path": "A.java", "qualified_name": "A.normalizeValue", "name": "normalizeValue", "signature": "String normalizeValue(String x)", "source": "normalize value carefully", "usage_frequency": 0},
            {"api_id": "b", "path": "B.java", "qualified_name": "B.renderValue", "name": "renderValue", "signature": "String renderValue(String x)", "source": "render normalized value", "usage_frequency": 1},
        ]
        result = build_h1_tfidf_evidence(
            "return normalizeValue(value);",
            {"api_id": "target", "signature": "String run()", "description": "normalize value"},
            catalog,
            top_k=2,
            full_source_top_k=1,
        )
        self.assertEqual(len(result["candidate_pool"]), 2)
        self.assertEqual(result["candidate_pool"][0]["usage_frequency"], 0)
        self.assertIn("source", result["diagnosis_candidates"][0])
        self.assertNotIn("source", result["diagnosis_candidates"][1])

    def test_h2_resolves_definition_and_non_target_usage(self):
        code = "String run(String value) { return helper(value); }"
        target = {
            "file_path": "src/main/java/demo/Demo.java",
            "qualified_name": "Demo.run",
            "owner_class": "Demo",
            "package": "demo",
        }
        result = build_h2_evidence(code, self.state / "api_metadata.sqlite3", target, ast=self.ast)
        self.assertFalse(result["parse_error"])
        self.assertEqual(result["calls"][0]["name"], "helper")
        self.assertEqual(result["definitions"][0]["evidence_id"], "H2D1")
        self.assertEqual(result["definitions"][0]["qualified_name"], "Demo.helper")
        self.assertEqual(result["usages"][0]["evidence_id"], "H2C1")
        self.assertEqual(result["usages"][0]["qualified_name"], "Demo.other")

    def test_h1_reads_complete_sqlite_catalog(self):
        result = build_h1_evidence(
            "String run(String value) { return helper(value); }",
            self.state / "api_metadata.sqlite3",
            {"file_path": "src/main/java/demo/Demo.java", "qualified_name": "Demo.run", "signature": "String run(String value)"},
            top_k=10,
            full_source_top_k=1,
        )
        names = {item["name"] for item in result["candidate_pool"]}
        self.assertIn("helper", names)
        self.assertNotIn("run", names)

    def test_missing_database_is_not_created(self):
        missing = self.repo / "missing.sqlite3"
        with self.assertRaises(FileNotFoundError):
            build_h1_evidence("code", missing, {})
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
