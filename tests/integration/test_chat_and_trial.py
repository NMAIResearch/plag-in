"""Chat and trial, started from the configuration that setup writes."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plag_in import cli
from plag_in.config import load_config, with_trial_profile
from plag_in.errors import ConfigurationError, NativeRuntimeError
from plag_in.identity import hash_file
from plag_in.setup_flow import WANTED_BUNDLE, build_config
from tests.integration.test_embedded_serve import _FakeEmbedded
from tests.support import (
    FAKE_ENGINE_PATH,
    abi_profile_from_native_files,
    free_port,
    registered_fixture_compatibility,
)
from tests.unit.test_cli import _ADMITTED_RESOURCES, _SAFETY
from tests.unit.test_gguf_metadata import build_gguf
from tests.unit import test_setup_flow


class _EngineWithAFullContext(_FakeEmbedded):
    """Refuses a conversation that holds a long message, and otherwise repeats the questions."""

    def chat_completion(self, body: dict) -> dict:
        questions = [item["content"] for item in body["messages"] if item["role"] == "user"]
        if "a long message" in questions:
            raise NativeRuntimeError("prompt and requested output exceed the effective context")
        message = {"role": "assistant", "content": f"answer to {', '.join(questions)}"}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {}}


class WrittenConfigurationCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        candidate = test_setup_flow.SetupFlowTests()._candidate(self.root)  # noqa: SLF001
        self.store = Path(candidate["manifest_root"])
        self._hold_another_model()
        self.enterContext(
            registered_fixture_compatibility(
                model_sha256=candidate["model"]["declared_sha256"],
                abi_profile=abi_profile_from_native_files(
                    candidate["native_files"], candidate["upstream_identity"]
                ),
            )
        )
        self.data = build_config(candidate, "s" * 64)
        self.data["bind"]["port"] = 0
        self.config_path = self.root / "config.json"
        self.write()
        _FakeEmbedded.instances = []
        self.output = io.StringIO()
        for target, value in (
            ("_model_load_safety", _SAFETY),
            ("evaluate_model_admission", dict(_ADMITTED_RESOURCES)),
        ):
            self.enterContext(patch(f"plag_in.cli.{target}", return_value=value))
        self.enterContext(patch("plag_in.cli.EmbeddedLibLlama", _EngineWithAFullContext))

    def write(self) -> None:
        self.config_path.write_text(json.dumps(self.data), encoding="utf-8")

    def _hold_another_model(self) -> None:
        model = build_gguf(self.root / "other.gguf")
        digest = hash_file(model)
        size = model.stat().st_size
        model.rename(self.store / "blobs" / f"sha256-{digest}")
        manifest = self.store / "manifests" / "registry.example" / "library" / "other" / "latest"
        manifest.parent.mkdir(parents=True)
        layer = {
            "mediaType": "application/vnd.ollama.image.model",
            "digest": f"sha256:{digest}",
            "size": size,
        }
        manifest.write_text(json.dumps({"layers": [layer]}), encoding="utf-8")

    def run_command(self, command, *answers: str, **options) -> str:
        remaining = iter(answers)
        command(
            self.config_path, lambda _: next(remaining), self.output,
            state_dir=self.root / "state", **options,
        )
        return self.output.getvalue()

    def model_was_closed(self) -> list[bool]:
        return [engine.close_called for engine in _FakeEmbedded.instances]


class ChatStaysOpenTest(WrittenConfigurationCase):
    def test_a_refused_request_leaves_the_chat_open_without_that_message(self):
        text = self.run_command(cli.run_private_chat, "y", "one", "a long message", "two", "/exit")
        self.assertEqual(text.count("No answer: "), 1)
        self.assertIn("exceed the effective context", text)
        self.assertIn("If the conversation is too long, type /exit and start again.", text)
        self.assertIn("model> answer to one, two\n", text)
        self.assertIn("Requests recorded: 3", text)
        self.assertEqual(self.model_was_closed(), [True])


class TrialFromAWrittenConfigurationTest(WrittenConfigurationCase):
    def test_a_trial_chat_answers(self):
        text = self.run_command(
            cli.run_private_chat, "y", "y", "/exit", trial_model="other:latest"
        )
        self.assertIn("Local chat ready", text)
        self.assertEqual(self.model_was_closed(), [True])

    def test_a_trial_gateway_becomes_ready(self):
        with patch("plag_in.cli.time.sleep", side_effect=KeyboardInterrupt):
            text = self.run_command(
                cli.run_profile_gateway, "y", "y", trial_model="other:latest"
            )
        self.assertIn("Gateway ready", text)
        self.assertEqual(self.model_was_closed(), [True])

    def test_a_trial_does_not_change_the_written_keys(self):
        before = self.config_path.read_bytes()
        self.run_command(cli.run_private_chat, "y", "y", "/exit", trial_model="other:latest")
        self.assertEqual(self.config_path.read_bytes(), before)

    def test_only_one_key_gets_the_trial_model(self):
        def key(name, **limits):
            return {"id": name, "secret": f"{name}-secret", **limits}

        old = "2020-01-01T00:00:00Z"
        for keys, expected in (
            # The first one that works, which is the one PLAG IN prints and uses.
            ([key("a", aliases=["x"]), key("b", aliases=["y"])], [("x", "trial"), ("y",)]),
            ([key("a", aliases=["x"], expiry=old), key("b", aliases=["y"])], [("x",), ("y", "trial")]),
            # A key without a list can use it already.
            ([key("a", aliases=["x"]), key("b")], [("x",), ()]),
        ):
            with self.subTest(keys):
                self.data["security"]["api_keys"] = keys
                config = load_config(self.data)
                engine = next(iter(config.engines))
                trial = with_trial_profile(config, "trial", self.root / "m.gguf", engine, "m")
                self.assertEqual([k.aliases for k in trial.security.api_keys], expected)
                self.assertIn(
                    cli._profile_api_key(trial, "trial"), ("a-secret", "b-secret")  # noqa: SLF001
                )

    def test_a_key_for_other_aliases_stops_before_the_model_loads(self):
        self.data["security"]["api_keys"][0]["aliases"] = ["another"]
        self.write()
        for command in (cli.run_private_chat, cli.run_profile_gateway):
            with self.assertRaisesRegex(ConfigurationError, "no API key permits this alias"):
                self.run_command(command, "y")
        self.assertEqual(_FakeEmbedded.instances, [])


class KeyByDefaultTest(WrittenConfigurationCase):
    def test_a_start_without_a_key_stops_and_says_what_to_do(self):
        del self.data["security"]
        self.write()
        for command in (cli.run_private_chat, cli.run_profile_gateway):
            with self.assertRaisesRegex(ConfigurationError, 'add one.*auth_mode "none"'):
                self.run_command(command, "y")
        self.assertEqual(_FakeEmbedded.instances, [])

    def test_a_key_that_cannot_ask_stops_the_start_or_is_passed_over(self):
        good = self.data["security"]["api_keys"][0]
        for limit in ({"expiry": "2020-01-01T00:00:00Z"}, {"endpoints": ["models_list"]}):
            useless = {**good, "id": "old", "secret": "useless", **limit}
            with self.subTest(limit):
                self.data["security"]["api_keys"] = [useless]
                self.write()
                for command in (cli.run_private_chat, cli.run_profile_gateway):
                    with self.assertRaisesRegex(ConfigurationError, "expired"):
                        self.run_command(command, "y")
                self.assertEqual(_FakeEmbedded.instances, [])
                self.data["security"]["api_keys"] = [useless, good]
                self.write()
                text = self.run_command(cli.run_private_chat, "y", "one", "/exit")
                self.assertIn("model> answer to one", text)
                _FakeEmbedded.instances = []

    def test_the_chat_takes_a_key_that_may_chat(self):
        good = self.data["security"]["api_keys"][0]
        other = {**good, "id": "r", "secret": "for-responses", "endpoints": ["responses"]}
        for limits in ({}, {"endpoints": ["chat_completions"]}):
            with self.subTest(limits):
                self.data["security"]["api_keys"] = [other, {**good, **limits}]
                self.write()
                text = self.run_command(cli.run_private_chat, "y", "one", "/exit")
                self.assertIn("model> answer to one", text)
        # The trial model goes to the key that can chat, not to the first one.
        self.data["security"]["api_keys"] = [
            {**other, "aliases": ["x"]}, {**good, "aliases": ["y"]}
        ]
        self.write()
        text = self.run_command(
            cli.run_private_chat, "y", "y", "one", "/exit", trial_model="other:latest"
        )
        self.assertIn("model> answer to one", text)
        _FakeEmbedded.instances = []
        self.data["security"]["api_keys"] = [other]
        self.write()
        with self.assertRaisesRegex(ConfigurationError, "leave out chat_completions, does not"):
            self.run_command(cli.run_private_chat, "y")
        self.assertEqual(_FakeEmbedded.instances, [])

    def test_a_key_for_responses_alone_may_serve(self):
        self.data["security"]["api_keys"][0]["endpoints"] = ["responses"]
        config = load_config(self.data)
        alias = next(iter(config.profiles))
        self.assertEqual(cli._profile_api_key(config, alias), "s" * 64)  # noqa: SLF001

    def test_serve_without_a_key_starts_no_engine(self):
        (self.root / "models" / "m.gguf").write_bytes(b"x")
        config = {
            "model_roots": [str(self.root / "models")],
            "engines": {"llama_server": {"executable": str(FAKE_ENGINE_PATH)}},
        }
        self.config_path.write_text(json.dumps(config), encoding="utf-8")
        args = cli.build_parser().parse_args([
            "serve", "--config", str(self.config_path), "--alias", "a",
            "--model-path", str(self.root / "models" / "m.gguf"),
            "--engine-port", str(free_port()), "--state-dir", str(self.root / "state"),
            "--confirm-runtime-profile",
        ])
        with patch("plag_in.cli.Supervisor.start") as start:
            with self.assertRaisesRegex(ConfigurationError, "has no API key"):
                cli.cmd_serve(args)
        start.assert_not_called()

    def test_none_written_out_still_runs_without_a_key(self):
        self.data["security"] = {"auth_mode": "none"}
        self.write()
        text = self.run_command(cli.run_private_chat, "y", "one", "/exit")
        self.assertIn("model> answer to one", text)


class AdviceFromSetupTest(WrittenConfigurationCase):
    def choose_other_model(self, config_path: Path | None) -> str:
        self.enterContext(patch("plag_in.cli.Path.home", return_value=self.root / "home"))
        (self.root / "home" / ".ollama").mkdir(parents=True)
        (self.root / "home" / ".ollama" / "models").symlink_to(self.store)

        def pick(_prompt: str) -> str:
            lines = self.output.getvalue().splitlines()
            return next(line.split(".")[0].strip() for line in lines if "other:latest" in line)

        cli._setup_configure(config_path, pick, self.output)  # noqa: SLF001
        return self.output.getvalue()

    def test_without_a_configuration_the_missing_part_is_named(self):
        text = self.choose_other_model(None)
        self.assertNotIn("--trial-model", text)
        self.assertIn(WANTED_BUNDLE, text)
        self.assertIn("route A in the README", text)

    def test_with_a_configuration_the_trial_command_is_given(self):
        text = self.choose_other_model(self.config_path)
        self.assertIn("plag-in chat --trial-model other:latest", text)
        # Said before the files are read, not after.
        self.assertLess(text.index("can take minutes"), text.index("Local model inventory"))


if __name__ == "__main__":
    unittest.main()
