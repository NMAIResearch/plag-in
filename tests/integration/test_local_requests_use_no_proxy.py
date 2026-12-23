"""With `http_proxy` set, nothing PLAG IN sends to this computer may reach the proxy.

A local request that goes through a proxy hands the prompt and the local key
to another computer. Every case runs in a fresh process that starts with the
variable set, because `urllib` keeps the first opener it builds.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from plag_in.connect import emit
from tests.support import build_gateway_stack

ROOT = Path(__file__).resolve().parents[2]

# One start, one readiness check and one chat message, over all four places
# that open a local address: the engine start, `/ready`, the forward to the
# engine and the private chat.
_CHILD = """
import sys, tempfile
from pathlib import Path
from plag_in.cli import _local_chat_request
from tests.support import build_gateway_stack
with tempfile.TemporaryDirectory() as tmp:
    stack = build_gateway_stack(Path(tmp))
    try:
        print(stack.context.handle("GET", "/ready", {}, b"", "127.0.0.1")[0])
        answer = _local_chat_request(
            stack.server.base_url, "local-key", stack.alias,
            [{"role": "user", "content": "private"}], 8,
        )
        print(answer["content"])
    finally:
        stack.stop()
"""


class _RecordingProxy(BaseHTTPRequestHandler):
    """Answers as an engine would, so a request sent here is recorded and not only refused."""

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass

    def _answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.server.seen.append((self.command, self.path, body))
        data = json.dumps(
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": "from the proxy"}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _answer


class LocalRequestsUseNoProxyTest(unittest.TestCase):
    def setUp(self):
        self.proxy = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingProxy)
        self.proxy.seen = []
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()
        self.addCleanup(self.proxy.server_close)
        self.addCleanup(self.proxy.shutdown)
        self.env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        self.env["http_proxy"] = f"http://127.0.0.1:{self.proxy.server_port}"
        self.env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])

    def test_engine_start_readiness_forward_and_private_chat(self):
        result = subprocess.run(
            [sys.executable, "-c", _CHILD],
            env=self.env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(self.proxy.seen, [])
        self.assertEqual(
            result.stdout.splitlines(), ["200", "fake response (7 chars received)"], result.stderr
        )

    def test_printed_curl_line(self):
        self.assertIn("--noproxy '*'", emit("curl", "http://127.0.0.1:1/v1", "k", "a"))
        if shutil.which("curl") is None:
            self.skipTest("curl is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            stack = build_gateway_stack(Path(tmp))
            try:
                line = emit(
                    "curl", stack.server.base_url + "/v1", "local-key", stack.alias, reveal_secret=True
                )
                result = subprocess.run(
                    ["sh", "-c", line], env=self.env, capture_output=True, text=True, timeout=30
                )
            finally:
                stack.stop()
        self.assertEqual(self.proxy.seen, [])
        self.assertIn("fake response (5 chars received)", result.stdout)


if __name__ == "__main__":
    unittest.main()
