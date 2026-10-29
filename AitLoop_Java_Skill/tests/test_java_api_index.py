from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from codesage_embedder import DeterministicTestEmbedder
from java_api_index import is_core_java, query_text, update_repository_index
from java_ast import DEFAULT_PARSER_JAR, JavaAst


SOURCE = '''package demo;
class Demo {
  String helper(String value) { return value.trim(); }
  String run(String value) {
    return helper(value) + helper("x");
  }
}
'''


@unittest.skipUnless(DEFAULT_PARSER_JAR.is_file(), "JavaParser JAR unavailable")
class JavaIndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        source = self.repo / "src" / "main" / "java" / "demo" / "Demo.java"
        source.parent.mkdir(parents=True)
        source.write_text(SOURCE, encoding="utf-8")
        self.state = self.repo / ".codex" / "java-api-completion" / "index"
        self.ast = JavaAst(cache_dir=self.repo / "parser-cache")
        self.writes = []

    def tearDown(self):
        self.temporary.cleanup()

    def writer(self, path, ids, vectors, dimension):
        self.writes.append((path, ids.copy(), vectors.copy(), dimension))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-index")

    def test_frequency_gate_call_edges_and_incremental_hash(self):
        first = update_repository_index(
            self.repo,
            self.state,
            DeterministicTestEmbedder(),
            ast=self.ast,
            index_writer=self.writer,
        )
        self.assertEqual(first["api_count"], 2)
        self.assertEqual(first["call_edge_count"], 2)
        self.assertEqual(first["vector_api_count"], 1)
        database = sqlite3.connect(self.state / "api_metadata.sqlite3")
        rows = dict(database.execute("SELECT name,usage_frequency FROM apis"))
        api_ids = dict(database.execute("SELECT name,api_id FROM apis"))
        database.close()
        self.assertEqual(rows, {"helper": 2, "run": 0})
        second = update_repository_index(
            self.repo,
            self.state,
            DeterministicTestEmbedder(),
            ast=self.ast,
            index_writer=self.writer,
        )
        self.assertEqual(second["mode"], "incremental")
        self.assertEqual(second["changed_files"], [])
        database = sqlite3.connect(self.state / "api_metadata.sqlite3")
        self.assertEqual(api_ids, dict(database.execute("SELECT name,api_id FROM apis")))
        database.close()

    def test_query_contract(self):
        self.assertEqual(
            query_text("String load(Path path)", "load project text"),
            "String load(Path path)\n\nload project text",
        )

    def test_core_filter(self):
        self.assertTrue(is_core_java("src/main/java/demo/Demo.java"))
        self.assertFalse(is_core_java("src/test/java/demo/DemoTest.java"))
        self.assertFalse(is_core_java("target/generated/Foo.java"))


if __name__ == "__main__":
    unittest.main()
