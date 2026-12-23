"""Requests that used to get no answer, half an answer, or an answer to another question."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from plag_in import gateway
from plag_in.config import ApiKey
from plag_in.engines import libllama
from tests.integration.test_security import _post
from tests.support import build_gateway_stack

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"


class _RecordingEmbedded:
    """An embedded engine that answers at once and keeps what it was asked."""

    def __init__(self):
        self.bodies: list[dict] = []

    def ready(self) -> bool:
        return True

    def chat_completion(self, body: dict) -> dict:
        self.bodies.append(body)
        message = {"role": "assistant", "content": "ok"}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {}}


class _Engine(BaseHTTPRequestHandler):
    """A llama-server stand-in: keeps the body, waits, then answers as it was told to."""

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass

    def do_POST(self):  # noqa: N802 - stdlib method name
        self.server.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        time.sleep(self.server.delay_s)
        if self.server.raw is not None:
            self.wfile.write(self.server.raw)
            return
        data = json.dumps(self.server.answer).encode()
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the gateway has given up, which is what one test is about


class _GatewayCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        key = ApiKey(id="k", secret="local-key")
        self.stack = build_gateway_stack(Path(self.tmp.name), auth_mode="api_key", api_keys=(key,))
        self.addCleanup(self.stack.stop)

    def use_embedded(self) -> _RecordingEmbedded:
        engine = _RecordingEmbedded()
        self._replace_backend(inference_mode="embedded", inference_backend=engine)
        return engine

    def use_engine(self, *, status: int = 200, answer: dict | None = None, delay_s: float = 0,
                   raw: bytes | None = None):
        engine = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
        engine.bodies, engine.status, engine.delay_s, engine.raw = [], status, delay_s, raw
        engine.answer = answer or {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "whole answer"}}]
        }
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        self.addCleanup(engine.server_close)
        self.addCleanup(engine.shutdown)
        self._replace_backend(port=engine.server_port)
        return engine

    def _replace_backend(self, **changes) -> None:
        backends = self.stack.context.backends
        backends[self.stack.alias] = replace(backends[self.stack.alias], **changes)

    def post(self, path: str = CHAT, *, raw: bytes | None = None, key: str = "local-key", **fields):
        body = {"model": self.stack.alias, **fields}
        if path == CHAT:
            body.setdefault("messages", [{"role": "user", "content": "hi"}])
        status, answer, _headers = _post(
            self.stack.server.base_url, path, body, {"Authorization": f"Bearer {key}"}, raw_body=raw
        )
        return status, answer


class OddRequestsGetATypedAnswerTest(_GatewayCase):
    def test_bodies_that_closed_the_connection_are_refused(self):
        def say(content, role="user"):
            return {"messages": [{"role": role, "content": content}]}

        self.use_embedded()
        for name, path, fields in (
            ("role as a list", CHAT, say("x", role=["user"])),
            ("half an emoji", CHAT, say("cut \ud83d")),
            ("huge temperature", CHAT, {"temperature": 10**400}),
            ("too many digits", CHAT, {"raw": b'{"seed": ' + b"1" * 5000 + b"}"}),
            ("deep nesting", CHAT, {"raw": b"[" * 200_000}),
            ("role as a list", RESPONSES, {"input": [{"role": ["user"], "content": "x"}]}),
            ("half an emoji", RESPONSES, {"input": "cut \ud83d"}),
        ):
            with self.subTest(name, path=path):
                status, answer = self.post(path, **fields)
                self.assertEqual(status, 400)
                self.assertEqual(answer["error"]["type"], "invalid_request")

    def test_a_content_type_given_as_a_list_is_refused(self):
        item = {"role": "user", "content": [{"type": ["input_text"], "text": "x"}]}
        self.assertEqual(self.post(RESPONSES, input=[item])[0], 501)

    def test_a_foreign_page_without_a_key_is_refused(self):
        headers = {"Host": "example.invalid", "Origin": "https://example.invalid"}
        body = {"model": self.stack.alias, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(_post(self.stack.server.base_url, CHAT, body, headers)[0], 401)

    def test_a_key_with_an_accent_is_a_wrong_key(self):
        self.assertEqual(self.post(key="cl\u00e9")[0], 401)

    def test_a_configured_key_with_an_accent_works(self):
        headers = {"Authorization": "Bearer " + "cl\u00e9".encode().decode("latin-1")}
        security = replace(
            self.stack.context.config.security, api_keys=(ApiKey(id="k", secret="cl\u00e9"),)
        )
        self.stack.context.config = replace(self.stack.context.config, security=security)
        self.assertEqual(self.stack.context.authenticate(headers, "127.0.0.1").id, "k")

    def test_an_unexpected_error_is_answered_without_its_text(self):
        with patch.object(
            self.stack.context, "_forward_chat", side_effect=RuntimeError("private words")
        ):
            status, answer = self.post()
        self.assertEqual((status, answer["error"]["type"]), (500, "internal_error"))
        self.assertNotIn("private words", json.dumps(answer))

    def test_a_nul_is_refused_where_it_would_cut_the_message(self):
        message = [{"role": "user", "content": "first\0second"}]
        engine = self.use_embedded()
        self.assertEqual(self.post(messages=message)[0], 400)
        self.assertEqual(self.post(RESPONSES, input="first\0second")[0], 400)
        self.assertEqual(engine.bodies, [])

    def test_a_nul_reaches_llama_server_whole(self):
        engine = self.use_engine()
        self.assertEqual(self.post(messages=[{"role": "user", "content": "first\0second"}])[0], 200)
        self.assertEqual(engine.bodies[0]["messages"][0]["content"], "first\0second")


class FieldsOfTheEmbeddedRouteTest(_GatewayCase):
    REFUSED = {
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "required",
        "response_format": {"type": "json_object"},
        "stop": ["end"],
        "n": 3,
    }

    def test_the_newer_name_of_the_token_limit_counts(self):
        engine = self.use_embedded()
        self.assertEqual(self.post(max_completion_tokens=500)[0], 200)
        self.assertEqual(engine.bodies[0]["max_tokens"], 500)
        self.assertEqual(self.post(max_completion_tokens=0)[0], 400)

    def test_what_the_engine_cannot_do_is_refused_by_name(self):
        engine = self.use_embedded()
        for field, value in (*self.REFUSED.items(), ("n", True)):
            with self.subTest(field=field, value=value):
                status, answer = self.post(**{field: value})
                self.assertEqual(status, 501)
                self.assertEqual(answer["error"]["type"], "unsupported_capability")
                self.assertEqual(answer["error"]["field"], field)
        self.assertEqual(engine.bodies, [])
        self.assertEqual(
            list(self.REFUSED), gateway.CHAT_COMPLETIONS_SUBSET["unsupported_on_the_embedded_route"]
        )

    def test_values_that_ask_for_nothing_are_let_through(self):
        self.use_embedded()
        for fields in (
            {field: None for field in (*self.REFUSED, "max_completion_tokens")},
            {"tools": [], "tool_choice": "none", "stop": [], "n": 1},
            {"tool_choice": "auto", "response_format": {"type": "text"}, "stop": ""},
        ):
            with self.subTest(fields):
                self.assertEqual(self.post(**fields)[0], 200)

    def test_llama_server_receives_the_same_fields_unchanged(self):
        engine = self.use_engine()
        fields = {**self.REFUSED, "max_completion_tokens": 500}
        self.assertEqual(self.post(**fields)[0], 200)
        self.assertEqual({name: engine.bodies[0].get(name) for name in fields}, fields)
        self.assertNotIn("max_tokens", engine.bodies[0])


class ToolCallsTakeTwoTurnsTest(_GatewayCase):
    CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    RESULT = {"role": "tool", "tool_call_id": "c1", "content": "42"}

    def second_turn(self, message: dict) -> list[dict]:
        return [{"role": "user", "content": "hi"}, message, self.RESULT]

    def test_llama_server_gets_its_own_answer_back_with_the_result(self):
        message = {"role": "assistant", "content": None, "tool_calls": [self.CALL]}
        engine = self.use_engine(answer={"choices": [{"index": 0, "message": message}]})
        status, answer = self.post(tools=[{"type": "function", "function": {"name": "f"}}])
        self.assertEqual((status, answer["choices"][0]["message"]), (200, message))
        without_content = {k: v for k, v in message.items() if k != "content"}
        for sent in (message, without_content):
            with self.subTest(sent):
                self.assertEqual(self.post(messages=self.second_turn(sent))[0], 200)
                self.assertEqual(engine.bodies[-1]["messages"], self.second_turn(sent))

    def test_content_may_be_missing_only_beside_tool_calls(self):
        self.use_engine()
        for message in (
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": None, "tool_calls": []},
            {"role": "user", "content": None, "tool_calls": [self.CALL]},
        ):
            with self.subTest(message):
                self.assertEqual(self.post(messages=[message])[0], 400)

    def test_the_embedded_engine_refuses_earlier_tool_calls_by_name(self):
        engine = self.use_embedded()
        for content in (None, "", "I will look it up"):
            message = {"role": "assistant", "content": content, "tool_calls": [self.CALL]}
            with self.subTest(content):
                status, answer = self.post(messages=self.second_turn(message))
                self.assertEqual((status, answer["error"]["field"]), (501, "tool_calls"))
        self.assertEqual(engine.bodies, [])


class AnswersFromLlamaServerTest(_GatewayCase):
    def test_both_routes_share_one_time_limit(self):
        self.assertEqual(gateway.GENERATION_TIMEOUT_S, 120)
        self.assertIs(gateway.GENERATION_TIMEOUT_S, libllama.GENERATION_TIMEOUT_S)

    def test_a_slow_answer_arrives_within_the_limit_and_not_after_it(self):
        self.use_engine(delay_s=0.6)
        for limit_s, expected in ((5, 200), (0.2, 502)):
            with patch("plag_in.gateway.GENERATION_TIMEOUT_S", limit_s):
                self.assertEqual(self.post()[0], expected)

    def test_the_engines_own_refusal_is_passed_on_and_kept_out_of_the_receipt(self):
        reason = "the request exceeds the available context size"
        self.use_engine(status=400, answer={"error": {"message": reason + "!" * 5000}})
        status, answer = self.post()
        self.assertEqual((status, answer["error"]["type"]), (400, "backend_refused"))
        self.assertIn(reason, answer["error"]["message"])
        self.assertEqual(len(answer["error"]["message"]), 500)
        receipt = self.stack.receipts_path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(receipt)["status"], "failed")
        self.assertNotIn(reason, receipt)

    def test_a_refusal_without_a_readable_reason_keeps_its_status(self):
        self.use_engine(status=413, answer=["no reason here"])
        self.assertEqual(self.post()[0], 413)

    def test_a_broken_answer_is_a_502_and_leaves_a_receipt(self):
        for name, raw in (
            ("cut short", b"HTTP/1.0 200 OK\r\nContent-Length: 900\r\n\r\n{"),
            ("not HTTP", b"garbage\r\n\r\n"),
        ):
            with self.subTest(name):
                self.use_engine(raw=raw)
                status, answer = self.post()
                self.assertEqual((status, answer["error"]["type"]), (502, "backend_unavailable"))
                last = self.stack.receipts_path.read_text(encoding="utf-8").splitlines()[-1]
                self.assertEqual(json.loads(last)["request_id"], answer["error"]["receipt_id"])

    def test_an_answer_without_readable_usage_still_arrives(self):
        for usage in (None, 5):
            with self.subTest(usage):
                self.use_engine(answer={"choices": [], "usage": usage})
                self.assertEqual(self.post()[0], 200)
                last = self.stack.receipts_path.read_text(encoding="utf-8").splitlines()[-1]
                self.assertEqual(json.loads(last)["status"], "completed")

    def test_other_engine_errors_stay_a_502(self):
        # 401 is about the key PLAG IN holds for the engine, so it is not the client's.
        for engine_status in (401, 500):
            with self.subTest(engine_status):
                self.use_engine(status=engine_status, answer={"error": "x"})
                status, answer = self.post()
                self.assertEqual((status, answer["error"]["type"]), (502, "backend_unavailable"))


if __name__ == "__main__":
    unittest.main()
