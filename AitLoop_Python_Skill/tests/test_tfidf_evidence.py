import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tfidf_evidence import build_h1_evidence


class TfidfEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "apis.sqlite3"
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE apis(api_id TEXT, qualified_name TEXT, name TEXT, api_type TEXT, "
                       "signature TEXT, module TEXT, owner_class TEXT, path TEXT, docstring TEXT, "
                       "source TEXT, usage_frequency INTEGER)")
            for ident, name, path, source, freq in [
                ("TARGET", "normalize", "target.py", "def normalize(x): return TARGET_SECRET", 999),
                ("TARGET2", "normalize", "target.py", "def normalize(x): return OTHER_TARGET_SECRET", 999),
                ("LOW", "normalize_values", "helpers.py", "def normalize_values(values): return [value.strip() for value in values]", 0),
                ("UNRELATED", "socket_send", "network.py", "def socket_send(sock, packet): return sock.send(packet)", 10),
            ]:
                db.execute("INSERT INTO apis VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (ident, name, name, "module_function", "def " + name + "(values)", "pkg", "", path, "", source, freq))
        self.target = {"api_id": "TARGET", "signature": "def normalize(values)", "docstring": "normalize and strip values"}
        self.code = "def normalize(values):\n    return [value.strip() for value in values]"

    def test_low_frequency_included_and_all_target_identities_excluded(self):
        before = self.db.read_bytes()
        result = build_h1_evidence(self.code, self.db, self.target)
        self.assertEqual(result["strategy"], "tfidf_semantic_api_retrieval")
        self.assertEqual(result["candidate_pool"][0]["api_id"], "LOW")
        self.assertEqual(result["excluded_target_api_count"], 2)
        self.assertNotIn("TARGET_SECRET", json.dumps(result))
        self.assertEqual(self.db.read_bytes(), before)

    def test_source_flags_and_evidence_ids(self):
        result = build_h1_evidence(self.code, self.db, self.target, top_k=2, full_source_top_k=1)
        self.assertEqual([x["evidence_id"] for x in result["candidate_pool"]], ["H1A1", "H1A2"])
        self.assertEqual([x["include_source_in_diagnosis"] for x in result["candidate_pool"]], [True, False])
        self.assertTrue(all(x["source"] for x in result["candidate_pool"]))

    def test_missing_database_does_not_create_a_file(self):
        absent = self.root / "missing.sqlite3"
        with self.assertRaises(sqlite3.OperationalError):
            build_h1_evidence(self.code, absent, self.target)
        self.assertFalse(absent.exists())

    def test_target_identity_required_and_explicit_new_symbol_supported(self):
        with self.assertRaises(ValueError):
            build_h1_evidence(self.code, self.db, {})
        result = build_h1_evidence(self.code, self.db, {"path": "new.py", "qualified_name": "new_target"})
        self.assertEqual(result["excluded_target_api_count"], 0)

    def test_invalid_limits_rejected(self):
        for top, full in [(0, 0), (1, 2), (2, -1)]:
            with self.assertRaises(ValueError):
                build_h1_evidence(self.code, self.db, self.target, top, full)

    def test_cli_needs_no_clone_installation(self):
        code = self.root / "candidate.py"
        target = self.root / "target.json"
        code.write_text(self.code)
        target.write_text(json.dumps(self.target))
        result = subprocess.run([sys.executable, str(ROOT / "scripts/tfidf_evidence.py"),
                                 "--database", str(self.db), "--code", str(code), "--target-json", str(target)],
                                text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)["candidate_pool"][0]["api_id"], "LOW")


if __name__ == "__main__":
    unittest.main()
