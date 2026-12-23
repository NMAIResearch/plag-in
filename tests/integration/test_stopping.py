"""Ending `serve` ends the gateway and the engine, however the end is asked for."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tests.support import FAKE_ENGINE_PATH, free_port

ROOT = Path(__file__).resolve().parents[2]
COMMAND = [sys.executable, str(ROOT / "tests" / "fixtures" / "plag_in_on_any_host.py")]


def start_serve(arguments: list[str]) -> tuple[subprocess.Popen, dict]:
    """Start the command in a process group of its own and return its first line of output."""
    env = {k: v for k, v in os.environ.items() if k != "PLAG_IN_BOUNDED_CHAT"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    process = subprocess.Popen(
        [*COMMAND, *arguments], env=env, text=True, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    line = process.stdout.readline()
    if not line:
        raise AssertionError(f"serve did not start: {process.communicate()[1]}")
    return process, json.loads(line)


def end_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.communicate()


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class StoppingServeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "m.gguf").write_bytes(b"model")
        config = root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "model_roots": [str(root)],
                    "engines": {"llama_server": {"executable": str(FAKE_ENGINE_PATH)}},
                    "security": {"auth_mode": "none"},
                }
            )
        )
        self.arguments = [
            "serve", "--config", str(config), "--alias", "a", "--model-path", str(root / "m.gguf"),
            "--engine-port", str(free_port()), "--state-dir", str(root / "state"),
            "--confirm-runtime-profile",
        ]

    def assert_everything_ends(self, send) -> None:
        process, info = start_serve(self.arguments)
        self.addCleanup(end_group, process)
        self.assertTrue(_alive(info["engine_pid"]))
        send(process)
        self.assertEqual(process.wait(timeout=20), 0)
        deadline = time.monotonic() + 5
        while _alive(info["engine_pid"]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_alive(info["engine_pid"]), "the engine is still running")
        with self.assertRaises(urllib.error.URLError):
            urllib.request.urlopen(info["gateway_base_url"] + "/health", timeout=2)  # noqa: S310

    def test_sigterm_to_the_started_process_ends_all_and_a_second_start_works(self):
        self.assert_everything_ends(lambda process: process.send_signal(signal.SIGTERM))
        self.assert_everything_ends(lambda process: process.send_signal(signal.SIGTERM))

    def test_ctrl_c_ends_all(self):
        self.assert_everything_ends(lambda process: os.killpg(process.pid, signal.SIGINT))

    def test_sigterm_to_every_process_ends_all(self):
        self.assert_everything_ends(lambda process: os.killpg(process.pid, signal.SIGTERM))


if __name__ == "__main__":
    unittest.main()
