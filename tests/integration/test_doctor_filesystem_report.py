"""The doctor report must not state more about the filesystem than it establishes.

`doctor` writes no configuration or state, but the interpreter that runs it may
write bytecode caches beside the modules it imports. A run that created such
files still reported an unqualified `filesystem_changes: none` (external review
of 0.1.0a3, finding F01). The report now names the scope of that field and says
whether bytecode writing was disabled.

Each test runs the command as a subprocess against a private copy of the
package, so any bytecode it writes lands in a temporary directory.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src"


class DoctorFilesystemReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root / "src"
        shutil.copytree(SOURCE, self.source, ignore=shutil.ignore_patterns("__pycache__"))
        self.home = root / "home"
        self.home.mkdir()
        self.cwd = root / "cwd"
        self.cwd.mkdir()

    def _files(self) -> set[Path]:
        return {path.relative_to(self.source) for path in self.source.rglob("*") if path.is_file()}

    def _run_doctor(self, *interpreter_flags: str) -> tuple[dict, set[Path]]:
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in {"PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX"}
        }
        environment["PYTHONPATH"] = str(self.source)
        environment["HOME"] = str(self.home)
        before = self._files()
        result = subprocess.run(
            [sys.executable, *interpreter_flags, "-m", "plag_in", "doctor", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            cwd=self.cwd,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)["inspection"], self._files() - before

    def test_bytecode_written_during_doctor_is_not_reported_as_no_change(self):
        inspection, created = self._run_doctor()
        self.assertTrue(created, "this control wrote no bytecode, so it establishes nothing")
        self.assertEqual({path.suffix for path in created}, {".pyc"})
        self.assertEqual(
            inspection.get("filesystem_changes_scope"), "plag_in_configuration_and_state"
        )
        self.assertEqual(inspection.get("interpreter_bytecode_cache"), "unassessed")

    def test_disabled_bytecode_writing_is_reported_and_leaves_nothing(self):
        inspection, created = self._run_doctor("-B")
        self.assertEqual(created, set())
        self.assertEqual(
            inspection.get("filesystem_changes_scope"), "plag_in_configuration_and_state"
        )
        self.assertEqual(inspection.get("interpreter_bytecode_cache"), "writes_disabled")

    def test_the_human_report_names_the_scope(self):
        environment = dict(os.environ, PYTHONPATH=str(self.source), HOME=str(self.home))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "plag_in", "doctor"],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            cwd=self.cwd,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Filesystem changes: none", result.stdout)
        self.assertIn("Filesystem changes by PLAG IN (configuration and state): none", result.stdout)
        self.assertIn("Interpreter bytecode cache: writes_disabled", result.stdout)


if __name__ == "__main__":
    unittest.main()
