import subprocess
import tempfile
import unittest
from pathlib import Path

from plag_in.errors import ConfigurationError
from plag_in.resource_safety import (
    GIB,
    evaluate_model_admission,
    resource_preflight,
    _smallest_hard_limit,
    verify_chat_cgroup,
)


class ResourceSafetyTests(unittest.TestCase):
    def _host_files(self, root: Path, available_gib: int, full_avg10: float):
        meminfo = root / "meminfo"
        pressure = root / "pressure"
        meminfo.write_text(
            f"MemTotal:       {64 * 1024 * 1024} kB\n"
            f"MemAvailable:   {available_gib * 1024 * 1024} kB\n",
            encoding="utf-8",
        )
        pressure.write_text(
            "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
            f"full avg10={full_avg10:.2f} avg60=0.00 avg300=0.00 total=0\n",
            encoding="utf-8",
        )
        return meminfo, pressure

    @staticmethod
    def _gpu(free_mib=12000):
        def run(command, **kwargs):
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=f"Fixture GPU, 16376, {free_mib}\n",
                stderr="",
            )

        return run

    def test_preflight_passes_with_measured_ram_pressure_and_vram_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo, pressure = self._host_files(Path(tmp), 32, 0.0)
            report = resource_preflight(
                2 * GIB,
                "all",
                meminfo_path=meminfo,
                pressure_path=pressure,
                command_runner=self._gpu(),
            )
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["policy_validation_status"], "provisional_unvalidated")
        self.assertEqual(
            report["enforcement_boundary"], "cgroup_memory_and_swap_limits"
        )
        self.assertGreaterEqual(report["required_available_ram_bytes"], 20 * GIB)

    def test_preflight_refuses_low_system_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo, pressure = self._host_files(Path(tmp), 4, 0.0)
            report = resource_preflight(
                2 * GIB,
                "all",
                meminfo_path=meminfo,
                pressure_path=pressure,
                command_runner=self._gpu(),
            )
        self.assertEqual(report["status"], "fail")
        self.assertTrue(any("system RAM" in item for item in report["failures"]))

    def test_preflight_refuses_memory_pressure_and_low_vram(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo, pressure = self._host_files(Path(tmp), 32, 1.0)
            report = resource_preflight(
                2 * GIB,
                "all",
                meminfo_path=meminfo,
                pressure_path=pressure,
                command_runner=self._gpu(free_mib=2048),
            )
        self.assertEqual(report["status"], "fail")
        self.assertEqual(len(report["failures"]), 2)

    def test_preflight_refuses_unmeasured_gpu_headroom(self):
        def failed(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            meminfo, pressure = self._host_files(Path(tmp), 32, 0.0)
            with self.assertRaises(ConfigurationError):
                resource_preflight(
                    2 * GIB,
                    "all",
                    meminfo_path=meminfo,
                    pressure_path=pressure,
                    command_runner=failed,
                )

    def test_cgroup_verification_requires_hard_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "self.cgroup"
            proc.write_text("0::/user.slice/plag.scope\n", encoding="utf-8")
            scope = root / "cgroup" / "user.slice" / "plag.scope"
            scope.mkdir(parents=True)
            (scope / "memory.high").write_text(str(10 * GIB), encoding="utf-8")
            (scope / "memory.max").write_text(str(12 * GIB), encoding="utf-8")
            (scope / "memory.swap.max").write_text(str(2 * GIB), encoding="utf-8")
            observed = verify_chat_cgroup(proc_cgroup_path=proc, cgroup_root=root / "cgroup")
        self.assertEqual(observed["memory.max"], 12 * GIB)

    def test_cgroup_verification_refuses_unbounded_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "self.cgroup"
            proc.write_text("0::/user.slice/plag.scope\n", encoding="utf-8")
            scope = root / "cgroup" / "user.slice" / "plag.scope"
            scope.mkdir(parents=True)
            (scope / "memory.high").write_text(str(10 * GIB), encoding="utf-8")
            (scope / "memory.max").write_text("max", encoding="utf-8")
            (scope / "memory.swap.max").write_text(str(2 * GIB), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                verify_chat_cgroup(proc_cgroup_path=proc, cgroup_root=root / "cgroup")


class ModelAdmissionEvaluationTests(unittest.TestCase):
    """Probe 8: insufficient cgroup, RAM or VRAM refuses before the loader.

    The refusal is reported with its measured inputs and thresholds so a
    matrix can record why an entry was not started, rather than leaving it
    untried.
    """

    _host_files = ResourceSafetyTests._host_files
    _gpu = staticmethod(ResourceSafetyTests._gpu)

    def _cgroup(self, root: Path, memory_max: int = 12 * GIB) -> tuple[Path, Path]:
        proc = root / "self.cgroup"
        proc.write_text("0::/user.slice/plag.scope\n", encoding="utf-8")
        scope = root / "cgroup" / "user.slice" / "plag.scope"
        scope.mkdir(parents=True)
        (scope / "memory.high").write_text(str(10 * GIB), encoding="utf-8")
        (scope / "memory.max").write_text(str(memory_max), encoding="utf-8")
        (scope / "memory.swap.max").write_text(str(2 * GIB), encoding="utf-8")
        return proc, root / "cgroup"

    def _evaluate(self, root: Path, *, size=2 * GIB, available=32, avg10=0.0, free_mib=12000,
                  runner=None, memory_max=12 * GIB):
        meminfo, pressure = self._host_files(root, available, avg10)
        proc, cgroup_root = self._cgroup(root, memory_max)
        return evaluate_model_admission(
            size,
            "all",
            meminfo_path=meminfo,
            pressure_path=pressure,
            command_runner=runner or self._gpu(free_mib=free_mib),
            proc_cgroup_path=proc,
            cgroup_root=cgroup_root,
        )

    def test_admits_a_model_within_every_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp))
        self.assertEqual(record["outcome"], "admitted")
        self.assertEqual(record["failures"], [])
        self.assertEqual(record["policy_validation_status"], "provisional_unvalidated")
        self.assertEqual(record["preflight"]["status"], "pass")

    def test_low_system_ram_is_a_recorded_resource_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), available=4)
        self.assertEqual(record["outcome"], "resource_refused")
        self.assertTrue(any("system RAM" in item for item in record["failures"]))
        self.assertIsNotNone(record["preflight"]["available_ram_bytes"])
        self.assertIsNotNone(record["preflight"]["required_available_ram_bytes"])

    def test_low_free_vram_is_a_recorded_resource_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), free_mib=512)
        self.assertEqual(record["outcome"], "resource_refused")
        self.assertTrue(any("GPU memory" in item for item in record["failures"]))

    def test_a_working_set_beyond_the_cgroup_maximum_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), size=20 * GIB, available=128)
        self.assertEqual(record["outcome"], "resource_refused")
        self.assertTrue(
            any("cgroup memory maximum" in item for item in record["failures"])
        )

    def test_a_working_set_beyond_a_tighter_verified_maximum_is_refused(self):
        # The verified hard limit, not the declared ceiling, bounds the estimate:
        # 2 GiB of model is a 6 GiB estimate, above a 5 GiB memory.max.
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), size=2 * GIB, memory_max=5 * GIB)
        self.assertEqual(record["cgroup"]["memory.max"], 5 * GIB)
        self.assertEqual(record["outcome"], "resource_refused")
        self.assertTrue(
            any("cgroup memory maximum" in item for item in record["failures"])
        )
        self.assertEqual(record["preflight"]["cgroup_memory_max_bytes"], 5 * GIB)

    def test_a_working_set_within_a_tighter_verified_maximum_is_admitted(self):
        # 1 GiB of model is a 4 GiB estimate, inside the same 5 GiB memory.max.
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), size=1 * GIB, memory_max=5 * GIB)
        self.assertEqual(record["outcome"], "admitted")
        self.assertEqual(record["failures"], [])

    def _evaluate_below(self, root: Path, parent_limit: str, *, size=2 * GIB, at_root=False):
        """The declared limits on the process's own group, and `parent_limit` on a group above."""
        above = root / "cgroup" if at_root else root / "cgroup" / "user.slice"
        above.mkdir(parents=True)
        (above / "memory.max").write_text(parent_limit, encoding="utf-8")
        return self._evaluate(root, size=size)

    def test_a_tighter_maximum_on_a_group_above_is_refused(self):
        # The same 6 GiB estimate and 5 GiB limit, with the limit one level up,
        # and then on the visible root, where a container shows its own limit.
        for at_root in (False, True):
            with self.subTest(at_root=at_root), tempfile.TemporaryDirectory() as tmp:
                record = self._evaluate_below(Path(tmp), str(5 * GIB), at_root=at_root)
                self.assertEqual(record["cgroup"]["memory.max"], 5 * GIB)
                self.assertEqual(record["outcome"], "resource_refused")
                self.assertTrue(
                    any("cgroup memory maximum" in item for item in record["failures"])
                )

    def test_a_working_set_within_the_maximum_of_a_group_above_is_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate_below(Path(tmp), str(5 * GIB), size=1 * GIB)
        self.assertEqual(record["cgroup"]["memory.max"], 5 * GIB)
        self.assertEqual(record["outcome"], "admitted")

    def test_a_group_above_without_a_tighter_maximum_changes_nothing(self):
        for limit in ("max", str(64 * GIB)):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as tmp:
                record = self._evaluate_below(Path(tmp), limit)
                self.assertEqual(record["cgroup"]["memory.max"], 12 * GIB)
                self.assertEqual(record["outcome"], "admitted")

    def test_a_maximum_above_that_cannot_be_read_is_unavailable_not_headroom(self):
        def not_a_number(place):
            place.write_text("not a number", encoding="utf-8")

        def not_text(place):
            place.write_bytes(b"\xff\xfe")

        # Reading a directory raises OSError for every user, root included.
        for put, words in ((not_a_number, "invalid"), (not_text, "unreadable"), (Path.mkdir, "unreadable")):
            with self.subTest(case=put.__name__), tempfile.TemporaryDirectory() as tmp:
                above = Path(tmp) / "cgroup" / "user.slice"
                above.mkdir(parents=True)
                put(above / "memory.max")
                record = self._evaluate(Path(tmp))
                self.assertEqual(record["outcome"], "measurement_unavailable")
                self.assertEqual(record["unassessed"], ["chat_cgroup"])
                self.assertIn(words, record["failures"][0])

    def test_a_group_outside_the_hierarchy_ends_in_a_refusal_not_a_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigurationError):
                _smallest_hard_limit(Path(tmp) / "elsewhere", Path(tmp) / "cgroup", 12 * GIB)

    def test_preflight_never_compares_against_more_than_the_declared_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo, pressure = self._host_files(Path(tmp), 128, 0.0)
            report = resource_preflight(
                6 * GIB,
                "0",
                meminfo_path=meminfo,
                pressure_path=pressure,
                memory_max_bytes=64 * GIB,
            )
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["cgroup_memory_max_bytes"], 12 * GIB)

    def test_an_unbounded_cgroup_is_unavailable_not_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meminfo, pressure = self._host_files(root, 32, 0.0)
            proc = root / "self.cgroup"
            proc.write_text("0::/user.slice/plag.scope\n", encoding="utf-8")
            scope = root / "cgroup" / "user.slice" / "plag.scope"
            scope.mkdir(parents=True)
            (scope / "memory.high").write_text(str(10 * GIB), encoding="utf-8")
            (scope / "memory.max").write_text("max", encoding="utf-8")
            (scope / "memory.swap.max").write_text(str(2 * GIB), encoding="utf-8")
            record = evaluate_model_admission(
                2 * GIB,
                "all",
                meminfo_path=meminfo,
                pressure_path=pressure,
                command_runner=self._gpu(),
                proc_cgroup_path=proc,
                cgroup_root=root / "cgroup",
            )
        self.assertEqual(record["outcome"], "measurement_unavailable")
        self.assertIn("chat_cgroup", record["unassessed"])
        self.assertIsNone(record["preflight"])

    def test_unmeasurable_gpu_headroom_is_unavailable_not_headroom(self):
        def failed(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            record = self._evaluate(Path(tmp), runner=failed)
        self.assertEqual(record["outcome"], "measurement_unavailable")
        self.assertIn("host_headroom", record["unassessed"])


if __name__ == "__main__":
    unittest.main()
