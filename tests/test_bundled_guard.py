"""Tests for the resource guard used by standalone numerical workers."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nbody_uldm._solvers import resources


@unittest.skipUnless(sys.platform in {"darwin", "linux"}, "requires the macOS/Linux run guard")
class BundledGuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        lock_base = patch.object(resources, "_LOCK_BASE", self.root)
        lock_base.start()
        self.addCleanup(lock_base.stop)

    def run_worker(self, path, setup=""):
        script = """import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from nbody_uldm._solvers import resources

resources._LOCK_BASE = Path(sys.argv[2])
""" + setup + """
with resources.Run(sys.argv[3]):
    pass
"""
        search_path = Path(resources.__file__).resolve().parents[2]
        return subprocess.run(
            [sys.executable, "-B", "-c", script, str(search_path), str(self.root), str(path)],
            capture_output=True, text=True, timeout=20,
        )

    def test_cross_process_lock_leaves_no_output_on_contention(self):
        first_parent, other_parent = self.root / "first", self.root / "other"
        first_parent.mkdir()
        other_parent.mkdir()
        first, other = first_parent / "run", other_parent / "run"

        with resources.Run(first):
            blocked = self.run_worker(other)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("already running", blocked.stderr)
            self.assertFalse(other.exists())

        retried = self.run_worker(other)
        self.assertEqual(retried.returncode, 0, retried.stderr)
        receipt = json.loads((other / "resource.json").read_text())
        self.assertTrue(receipt["source_hashes_unchanged"])
        self.assertTrue(receipt["serial"])
        self.assertEqual(receipt["numerical_threads"], 1)
        self.assertEqual(receipt["memory_stop_GB"], 4.3)
        self.assertGreater(receipt["peak_RSS_bytes"], 0)
        self.assertIsNone(receipt["exception"])
        snapshot = json.loads((other / "source_snapshot.json").read_text())
        self.assertIn("_solvers/resources.py", snapshot)
        self.assertFalse(any(Path(name).is_absolute() for name in snapshot))
        self.assertEqual(
            json.loads((other / "source_integrity.json").read_text()),
            dict.fromkeys(snapshot, True),
        )

    def test_output_preserves_existing_locations(self):
        existing = self.root / "existing"
        existing.mkdir()
        evidence = existing / "marker"
        evidence.write_text("keep")
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "target")
        package_child = Path(resources.__file__).resolve().parent / "unwritten-output"
        for path in (existing, dangling, self.root / "missing" / "run", package_child):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "fresh work_dir"):
                resources.Run(path)
        self.assertEqual(evidence.read_text(), "keep")
        self.assertFalse((self.root / "target").exists())

    def test_checkout_worker_respects_bundled_run_lock(self):
        worker = Path(resources.__file__).resolve().parents[1] / "_worker.py"
        script = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from nbody_uldm._solvers import resources
resources._LOCK_BASE = Path(sys.argv[2])
sys.argv = [sys.argv[3], sys.argv[2]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        path = self.root / "checkout-output"
        payload = {"backend": "four_layer", "problem": {}, "work_dir": str(path)}
        with resources.Run(self.root / "standalone-output"):
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(worker.parents[1]), str(self.root), str(worker)],
                input=json.dumps(payload), capture_output=True, text=True, timeout=20,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already running", result.stderr)
        self.assertFalse(path.exists())

    def test_memory_stop_releases_lock(self):
        stopped_at = self.root / "limited"
        stopped = self.run_worker(stopped_at, "resources._MEMORY_LIMIT_BYTES = 1\n")
        self.assertEqual(stopped.returncode, 88, stopped.stderr)
        receipt = json.loads((stopped_at / "MEMORY_STOP.json").read_text())
        self.assertGreater(receipt["rss_bytes"], 1)
        retry = self.run_worker(self.root / "retry")
        self.assertEqual(retry.returncode, 0, retry.stderr)

    def test_source_change_fails_run_and_records_integrity(self):
        output = self.root / "changed"
        before = {"_solvers/example.py": "original"}
        after = {"_solvers/example.py": "changed"}
        with patch.object(resources, "source_hashes", side_effect=[before, after]):
            with self.assertRaisesRegex(RuntimeError, "changed during the calculation"):
                with resources.Run(output):
                    pass

        receipt = json.loads((output / "resource.json").read_text())
        self.assertFalse(receipt["source_hashes_unchanged"])
        self.assertIn("changed", receipt["exception"])
        self.assertEqual(
            json.loads((output / "source_integrity.json").read_text()),
            {"_solvers/example.py": False},
        )
        followup = self.run_worker(self.root / "followup")
        self.assertEqual(followup.returncode, 0, followup.stderr)
