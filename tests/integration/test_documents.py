"""What the documents tell a reader to type or to have must match the program."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import tempfile
import unittest
import urllib.request
from pathlib import Path

from plag_in import resource_safety
from plag_in.cli import build_parser
from plag_in.native_profiles import REGISTERED_NATIVE_ABI_PROFILES
from plag_in.setup_flow import WANTED_BUNDLE
from tests.integration.test_stopping import end_group, start_serve
from tests.support import FAKE_ENGINE_PATH, free_port

ROOT = Path(__file__).resolve().parents[2]


def fenced_lines(name: str) -> list[str]:
    blocks = re.findall(r"^```\w*\n(.*?)^```", (ROOT / name).read_text(encoding="utf-8"), re.S | re.M)
    return [line for block in blocks for line in block.splitlines()]


class CommandsInTheDocumentsTest(unittest.TestCase):
    def test_the_program_accepts_every_command_line(self):
        for name in ("README.md", "PRODUCT_SPEC.md", "CLIENT_INTERFACE.md"):
            commands = [
                line for line in fenced_lines(name) if re.match(r"(\.venv/bin/)?plag-in\b", line)
            ]
            self.assertTrue(commands, name)
            for line in commands:
                with self.subTest(document=name, line=line):
                    message = io.StringIO()
                    with contextlib.redirect_stderr(message):
                        try:
                            build_parser().parse_args(shlex.split(line)[1:])
                        except SystemExit:
                            self.fail(message.getvalue())


class NeedsInTheReadmeTest(unittest.TestCase):
    def test_the_limits_are_those_of_the_program(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        needs = text.split("## What you need\n")[1].split("### Route A")[0]
        gib = resource_safety.GIB
        largest = (resource_safety.CHAT_MEMORY_MAX_BYTES - 2 * gib) // 2
        self.assertIn(f"{resource_safety.MIN_AVAILABLE_RAM_BYTES // gib} GiB of RAM", needs)
        self.assertIn(f"at most {largest // gib} GiB", needs)
        self.assertIn(f"at least {resource_safety.MIN_FREE_VRAM_MIB // 1024} GiB", needs)
        # The largest model does not need more free RAM than the README says.
        self.assertLessEqual(
            largest * 2 + 2 * gib + resource_safety.DESKTOP_RAM_RESERVE_BYTES,
            resource_safety.MIN_AVAILABLE_RAM_BYTES,
        )

    def test_the_wanted_version_is_the_registered_one(self):
        route_b = (ROOT / "README.md").read_text(encoding="utf-8").split("### Route B")[1]
        profile = REGISTERED_NATIVE_ABI_PROFILES[0]
        for part in (*re.findall(r"v[\d.]+\d|b\d+", profile.upstream_identity), "qwen2.5:3b",
                     "/usr/local/lib/ollama"):
            self.assertIn(part, route_b)
            self.assertIn(part, WANTED_BUNDLE)


class RouteAOfTheReadmeTest(unittest.TestCase):
    def test_the_configuration_and_the_commands_lead_to_an_answer(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        config = json.loads(re.search(r"^```json\n(.*?)^```", text, re.S | re.M).group(1))
        serve = next(line for line in fenced_lines("README.md") if " serve " in line)
        ask = shlex.split(next(line for line in fenced_lines("README.md") if line.startswith("curl")))
        address, key, port = config["bind"], "k" * 64, free_port()
        self.assertIn(f"http://{address['host']}:{address['port']}/v1/chat/completions", ask)

        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            (models / "model.gguf").write_bytes(b"model")
            config["model_roots"] = [str(models)]
            config["engines"]["llama_server"]["executable"] = str(FAKE_ENGINE_PATH)
            config["security"]["api_keys"][0]["secret"] = key
            address["port"] = port
            serve = serve.replace("/path/to/models", str(models)).replace("19081", str(free_port()))
            before = os.getcwd()
            os.chdir(tmp)  # the README's paths are relative to the reader's folder
            try:
                Path("config.json").write_text(json.dumps(config), encoding="utf-8")
                process, info = start_serve(shlex.split(serve)[1:])
            finally:
                os.chdir(before)
            try:
                self.assertEqual(info["gateway_base_url"], f"http://127.0.0.1:{port}")
                headers = dict(
                    ask[i + 1].replace("YOUR-KEY", key).split(": ")
                    for i, part in enumerate(ask) if part == "-H"
                )
                request = urllib.request.Request(  # noqa: S310
                    f"{info['gateway_base_url']}/v1/chat/completions",
                    data=ask[ask.index("-d") + 1].encode(), headers=headers,
                )
                with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
                    self.assertEqual(response.status, 200)
                    self.assertIn("choices", json.loads(response.read()))
            finally:
                end_group(process)


if __name__ == "__main__":
    unittest.main()
