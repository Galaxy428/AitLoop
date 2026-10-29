import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from codesage_embedder import DeterministicTestEmbedder
from repository_index_builder import (
    REPOSITORY_INDEX_ORIGIN,
    build_repository_index,
    select_import_overlap_files,
)


def write(repo: Path, path: str, source: str) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


class GenericRepositoryBuildTests(unittest.TestCase):
    def make_repo(self, root: Path) -> Path:
        repo = root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        write(repo, "pkg/__init__.py", "")
        write(repo, "pkg/shared.py", "def helper(value):\n    return value\n")
        write(repo, "pkg/extra.py", "def extra(value):\n    return value\n")
        write(
            repo,
            "pkg/target.py",
            "from pkg.shared import helper\n"
            "from pkg.extra import extra\n\n"
            "def target(value):\n    return helper(extra(value))\n",
        )
        write(
            repo,
            "pkg/a.py",
            "from pkg.shared import helper\n\ndef use_a(value):\n    return helper(value)\n",
        )
        write(
            repo,
            "pkg/b.py",
            "from pkg.shared import helper\n\ndef use_b(value):\n    return helper(value)\n",
        )
        write(
            repo,
            "pkg/c.py",
            "from pkg.extra import extra\n\ndef use_c(value):\n    return extra(value)\n",
        )
        write(
            repo,
            "pkg/both.py",
            "from pkg.shared import helper\nfrom pkg.extra import extra\n\n"
            "def use_both(value):\n    return helper(extra(value))\n",
        )
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        return repo

    def test_import_overlap_keeps_every_file_with_at_least_one_shared_import(self):
        with tempfile.TemporaryDirectory() as value:
            repo = self.make_repo(Path(value))
            paths = [
                "pkg/__init__.py",
                "pkg/a.py",
                "pkg/b.py",
                "pkg/both.py",
                "pkg/c.py",
                "pkg/extra.py",
                "pkg/shared.py",
                "pkg/target.py",
            ]
            selection = select_import_overlap_files(
                repo=repo,
                paths=paths,
                target_file="pkg/target.py",
            )
            self.assertEqual(
                selection.selected_files,
                ("pkg/a.py", "pkg/b.py", "pkg/both.py", "pkg/c.py"),
            )

    def test_full_library_api_ids_hf2_and_target_exclusion(self):
        with tempfile.TemporaryDirectory() as value:
            repo = self.make_repo(Path(value))
            state = repo / ".codex/python-api-completion/index"

            def writer(path, ids, vectors, dimension):
                self.assertEqual(len(ids), 2)
                self.assertEqual(vectors.shape, (2, dimension))
                path.write_bytes(b"test-faiss")

            manifest = build_repository_index(
                repo=repo,
                state_dir=state,
                target_file="pkg/target.py",
                target_signature="def target(value)",
                embedder=DeterministicTestEmbedder(),
                min_frequency=2,
                index_writer=writer,
            )
            self.assertEqual(manifest["index_origin"], REPOSITORY_INDEX_ORIGIN)
            self.assertEqual(manifest["effective_min_overlap"], 1)
            self.assertEqual(manifest["selected_file_count"], 4)
            self.assertEqual(manifest["vector_api_count"], 2)
            self.assertEqual(len(manifest["target_api_ids_removed"]), 1)
            db = sqlite3.connect(state / "api_metadata.sqlite3")
            target_count = db.execute(
                "SELECT COUNT(*) FROM apis WHERE path='pkg/target.py' AND name='target'"
            ).fetchone()[0]
            helper = db.execute(
                "SELECT usage_frequency,vector_id FROM apis WHERE path='pkg/shared.py' AND name='helper'"
            ).fetchone()
            extra = db.execute(
                "SELECT usage_frequency,vector_id FROM apis WHERE path='pkg/extra.py' AND name='extra'"
            ).fetchone()
            api_ids = [row[0] for row in db.execute("SELECT api_id FROM apis")]
            db.close()
            self.assertEqual(target_count, 0)
            self.assertEqual(helper[0], 3)
            self.assertIsNotNone(helper[1])
            self.assertEqual(extra[0], 2)
            self.assertIsNotNone(extra[1])
            self.assertEqual(len(api_ids), len(set(api_ids)))
            self.assertTrue(all(len(api_id) == 24 for api_id in api_ids))


if __name__ == "__main__":
    unittest.main()
