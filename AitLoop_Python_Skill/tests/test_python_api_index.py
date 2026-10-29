import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from python_api_index import exact_query_contract, extract_python_apis, is_core_python


SOURCE = '''
def _private(x: int = 1) -> int:
    """private still belongs to the repository API catalog"""
    return helper(x)

async def helper(x):
    return x

class Base:
    pass

class Child(Base):
    LIMIT = 3

    def __init__(self):
        self.value = helper(1)

    async def run(self):
        return self.value

class Empty:
    """marker"""
    pass
'''


class ExtractionTests(unittest.TestCase):
    def test_query_contract_preserves_fields_byte_for_byte(self):
        result = exact_query_contract(" def target(): ", " brief ", " detail\n")
        self.assertEqual(result["text"], " def target(): \n\n brief \n\n detail\n")

    def test_research_scope_and_async_extension(self):
        records, calls, error = extract_python_apis("pkg/mod.py", SOURCE)
        self.assertEqual(error, "")
        by_key = {(item.qualified_name, item.api_type): item for item in records}
        expected = {
            ("_private", "module_function"),
            ("helper", "async_module_function"),
            ("Base", "empty_class"),
            ("Child.LIMIT", "class_variable"),
            ("Child.__init__", "class_method"),
            ("Child.value", "instance_variable"),
            ("Child.run", "async_class_method"),
            ("Empty", "empty_class"),
        }
        self.assertEqual(set(by_key), expected)
        self.assertEqual(by_key[("Child.__init__", "class_method")].direct_parents, ("Base",))
        self.assertIn("private still belongs", by_key[("_private", "module_function")].docstring)
        self.assertTrue(any(call.expression == "helper" for call in calls))
        again, _, _ = extract_python_apis("pkg/mod.py", SOURCE)
        self.assertEqual([item.api_id for item in records], [item.api_id for item in again])

    def test_syntax_error(self):
        records, calls, error = extract_python_apis("broken.py", "def broken(:\n")
        self.assertEqual(records, [])
        self.assertEqual(calls, [])
        self.assertIn("SyntaxError", error)

    def test_core_filter(self):
        self.assertTrue(is_core_python("src/pkg/mod.py"))
        self.assertFalse(is_core_python("tests/test_mod.py"))
        self.assertFalse(is_core_python("docs/conf.py"))
        self.assertFalse(is_core_python("setup.py"))


if __name__ == "__main__":
    unittest.main()
