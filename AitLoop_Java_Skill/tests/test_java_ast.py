from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from java_ast import DEFAULT_PARSER_JAR, JavaAst, mask_target_body, replace_target_callable
from target_context import build_target_context


SOURCE = '''package demo;
import java.util.List;

class Demo extends Base {
  /* comment with misleading { braces }\n+     over two lines */
  private final String prefix = "{";

  /** Render a normalized value. */
  String render(String value) {
    String block = """
        not a } method {
        """;
    return helper(value.trim());
  }

  String helper(String value) { return prefix + value; }
  void untouched() {}
}
'''


@unittest.skipUnless(DEFAULT_PARSER_JAR.is_file(), "JavaParser JAR unavailable")
class JavaAstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.ast = JavaAst(cache_dir=Path(cls.temporary.name) / "cache")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_parser_preserves_ranges_calls_and_parents(self):
        parsed = self.ast.parse(SOURCE)
        self.assertFalse(parsed["parse_error"])
        render = next(item for item in parsed["apis"] if item["name"] == "render")
        self.assertEqual(render["owner_class"], "Demo")
        self.assertEqual([call["name"] for call in render["calls"]], ["helper", "trim"])
        self.assertEqual(parsed["classes"][0]["parents"], ["Base"])
        self.assertGreater(render["body_end_line"], render["body_start_line"])

    def test_mask_replaces_only_target_body(self):
        masked = mask_target_body(SOURCE, {"method": "render"}, ast=self.ast)
        self.assertIn("String render(String value) {", masked)
        self.assertIn("/* TARGET METHOD BODY OMITTED */", masked)
        self.assertIn("String helper(String value) { return prefix + value; }", masked)
        self.assertNotIn("return helper(value.trim())", masked)

    def test_complete_method_replacement(self):
        candidate = "String render(String value) {\n  return value.strip();\n}"
        revised = replace_target_callable(SOURCE, {"method": "render"}, candidate, ast=self.ast)
        self.assertIn("return value.strip();", revised)
        self.assertIn("void untouched() {}", revised)
        self.assertNotIn("return helper(value.trim())", revised)
        self.assertFalse(self.ast.parse(revised)["parse_error"])

    def test_build_context_stays_inside_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            path = repo / "src" / "Demo.java"
            path.parent.mkdir()
            path.write_text(SOURCE, encoding="utf-8")
            target = {"file_path": "src/Demo.java", "method": "render"}
            context = build_target_context(repo, target, ast=self.ast)
            self.assertIn("TARGET METHOD BODY OMITTED", context)
            with self.assertRaises(ValueError):
                build_target_context(repo, {"file_path": "../Demo.java", "method": "render"}, ast=self.ast)

    def test_signature_disambiguates_overloads_and_path_alias_is_supported(self):
        source = """class Overloaded {
  String render(String value) { return value; }
  String render(String value, int count) { return value.repeat(count); }
}
"""
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            path = repo / "src" / "Overloaded.java"
            path.parent.mkdir()
            path.write_text(source, encoding="utf-8")
            context = build_target_context(
                repo,
                {
                    "path": "src/Overloaded.java",
                    "method": "render",
                    "signature": "String render(String value, int count)",
                },
                ast=self.ast,
            )
            self.assertIn("String render(String value) { return value; }", context)
            self.assertIn("String render(String value, int count) {", context)
            self.assertNotIn("return value.repeat(count)", context)


if __name__ == "__main__":
    unittest.main()
