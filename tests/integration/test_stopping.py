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


def launch(arguments: list[str]) -> subprocess.Popen:
    """Start the command in a process group of its own."""
    env = {k: v for k, v in os.environ.items() if k != "PLAG_IN_BOUNDED_CHAT"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    return subprocess.Popen(
        [*COMMAND, *arguments], env=env, text=True, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def start_serve(arguments: list[str]) -> tuple[subprocess.Popen, dict]:
    """Start the command and return it with its first line of output."""
    process = launch(arguments)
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
        self.root = root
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

    def test_a_stop_while_the_model_loads_ends_all_without_a_traceback(self):
        engine = self.root / "engine.sh"
        engine.write_text(f'#!/bin/sh\necho $$ > "{self.root}/pid"\nexec sleep 60\n')
        engine.chmod(0o755)
        config = self.root / "config.json"
        config.write_text(config.read_text().replace(str(FAKE_ENGINE_PATH), str(engine)))
        for stop in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(stop):
                pid_file = self.root / "pid"
                pid_file.unlink(missing_ok=True)
                process = launch([*self.arguments, "--ready-timeout", "60"])
                self.addCleanup(end_group, process)
                deadline = time.monotonic() + 20
                while not (pid_file.exists() and pid_file.read_text().strip()):
                    self.assertLess(time.monotonic(), deadline, "the engine was not started")
                    time.sleep(0.05)
                if stop == signal.SIGINT:
                    os.killpg(process.pid, stop)
                else:
                    process.send_signal(stop)
                _out, errors = process.communicate(timeout=20)
                self.assertEqual((process.returncode, errors), (130, "Stopped.\n"))
                self.assertFalse(_alive(int(pid_file.read_text())), "the engine is still running")

    def test_a_stop_while_the_first_line_is_printed_ends_the_engine(self):
        # The line is out, and the stop comes before `print` has returned.
        script = (
            "import builtins, runpy, sys\n"
            "from plag_in import cli\n"
            "def printed(*args, **kwargs):\n"
            "    cli.print = builtins.print\n"
            "    builtins.print(*args, **kwargs)\n"
            "    raise KeyboardInterrupt\n"
            "cli.print = printed\n"
            "sys.argv.pop(0)\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        env = os.environ | {
            "PLAG_IN_BOUNDED_CHAT": "1",
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        }
        result = subprocess.run(
            [sys.executable, "-c", script, COMMAND[1], *self.arguments],
            env=env, capture_output=True, text=True, timeout=30,
        )
        lines = result.stdout.splitlines()
        engine = json.loads(lines[0])["engine_pid"]
        try:
            self.assertFalse(_alive(engine), "the engine is still running")
        finally:
            if _alive(engine):
                os.kill(engine, signal.SIGKILL)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(json.loads(lines[1])["state"], "stopped")

    def test_ctrl_c_ends_a_child_that_does_not_end_and_its_engine_too(self):
        # The inner process ignores Ctrl+C and has started an engine that does the same.
        child = (
            "import signal, subprocess, time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "quiet = subprocess.DEVNULL\n"
            "engine = subprocess.Popen(['sleep', '60'], stdout=quiet, stderr=quiet)\n"
            "print(engine.pid, flush=True)\n"
            "time.sleep(60)\n"
        )
        script = (
            "import signal, sys\n"
            "from plag_in import cli\n"
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "cli._CLOSE_TIMEOUT_S = 0.5\n"
            "child = sys.argv.pop(1)\n"
            "cli._bounded_command = lambda _argv: [sys.executable, '-c', child]\n"
            "sys.exit(cli.main())\n"
        )
        for presses in (1, 2):  # wait for the time limit, or press again before it
            with self.subTest(presses=presses):
                process = subprocess.Popen(
                    [sys.executable, "-c", script, child, *self.arguments],
                    env={k: v for k, v in os.environ.items() if k != "PLAG_IN_BOUNDED_CHAT"}
                    | {"PYTHONPATH": str(ROOT / "src")},
                    text=True, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self.addCleanup(end_group, process)
                engine = int(process.stdout.readline())
                for _ in range(presses):
                    os.killpg(process.pid, signal.SIGINT)
                    time.sleep(0.1)
                self.assertEqual(process.wait(timeout=20), 130)
                self.assertEqual(process.stderr.read(), "Stopped.\n")
                deadline = time.monotonic() + 5
                while _alive(engine) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertFalse(_alive(engine), "the engine is still running")

    def test_sigterm_to_every_process_ends_all(self):
        self.assert_everything_ends(lambda process: os.killpg(process.pid, signal.SIGTERM))


if __name__ == "__main__":
    unittest.main()
