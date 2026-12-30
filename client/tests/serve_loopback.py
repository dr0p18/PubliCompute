#!/usr/bin/env python3
"""Exercise the real serve command with a local coordinator, mock agent socket, and ROOM_E2E_V1."""

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from room_fixture import RoomFixture, TURNS


ROOT = Path(__file__).resolve().parents[2]
BINARY = (Path(sys.argv.pop(1)).resolve()
          if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
          else ROOT / "target/debug/publicompute")
MODEL = "qwen4-35b-a3b"
CUSTOM_MODEL = "custom-fixture"
ROOM = "room-fixture"
NODE_ID = "node_serve_fixture_01"
TOKEN = "pcn1.node_serve_fixture_01.9999999999.sig_serve_fixture"
PATH = "/v1/chat/completions"
MESSAGES = "/v1/messages"
COUNT_TOKENS = MESSAGES + "/count_tokens"
SONNET = "claude-sonnet-4-6"
HAIKU = "claude-haiku-4-5"
CODE = '\n    print("<think>literal</think></tool_call>")\n    next()\n'
THINKING = "\n  inspect first \n"
TOOL_TEXT = (
    "\n\nBefore the call. \n"
    '<tool_call>\n<function=edit>\n<parameter=z>\n{"right":2,"left":1}\n</parameter>\n'
    f"<parameter=code>\n{CODE}\n</parameter>\n</function>\n</tool_call>"
    '<tool_call>{"name":"edit","arguments":{"code":"another","z":{"right":3,"left":2}}}</tool_call>'
)
TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}, "z": {"type": "object"}},
}}}]
ANTHROPIC_TOOLS = [{"name": "edit", "input_schema": TOOLS[0]["function"]["parameters"]}]


def tool_history(deltas):
    """The assistant message a client sends back, reformatted the way clients do."""
    assistant = {"role": "assistant",
                 "reasoning_content": "".join(d.get("reasoning_content", "") for d in deltas).strip(),
                 "content": "".join(d.get("content", "") for d in deltas).strip(),
                 "tool_calls": [call.copy() for d in deltas for call in d.get("tool_calls", [])]}
    for call in assistant["tool_calls"]:
        del call["index"]
        args = json.loads(call["function"]["arguments"])
        call["function"]["arguments"] = json.dumps(dict(reversed(list(args.items()))), indent=2)
    return assistant


def private_parts(request):
    """The head of the private chain, choosing an answer from the last message."""
    last = request["messages"][-1]["content"]
    if last == "use tools":
        return list(THINKING + "</think>" + TOOL_TEXT)
    if last.startswith("<tool_response>"):
        return ["checked</think>", "done"]
    if last.startswith("hidden "):
        return ["hidden</think>", "\n\nvisible \n"]
    return ["<th", "ink>check ", "twice</thi", "nk>\n", "all ", "good"]


class MockAgent:
    """Unix socket stub implementing sign_api_token and status."""

    def __init__(self, path):
        self.path = path
        self.token = TOKEN
        self.node_id = NODE_ID
        self.stop = threading.Event()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(path))
        self.sock.listen(16)
        self.sock.settimeout(0.05)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2)
                buf = b""
                while b"\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                if not buf:
                    continue
                req = json.loads(buf.split(b"\n", 1)[0])
                op = req.get("op")
                if op == "sign_api_token":
                    reply = {
                        "ok": True,
                        "token": self.token,
                        "node_id": self.node_id,
                        "expires_at": int(time.time()) + 600,
                    }
                elif op == "status":
                    reply = {
                        "ok": True,
                        "status": {
                            "node_id": self.node_id,
                            "connected": True,
                            "paused": False,
                            "preference": {"mode": "idle"},
                        },
                    }
                else:
                    reply = {"ok": False, "error": "unsupported_op", "text": f"unexpected {op}"}
                conn.sendall((json.dumps(reply) + "\n").encode())

    def close(self):
        self.stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self.thread.join(timeout=2)


class Coordinator(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format, *_args):
        pass

    def send_json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, code, message):
        self.send_json(status, {"error": {"code": code, "type": code, "message": message}})

    def authorized(self):
        return self.headers.get("Authorization") == f"Bearer {self.server.token}"

    def do_GET(self):
        if self.headers.get("Cookie") is not None:
            return self.error(400, "cookie_forbidden", "Cookies are not supported.")
        if not self.authorized():
            return self.error(401, "unauthorized", "Node token required.")
        room = self.server.fixture
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": room.catalog()})
        if self.path == "/v1/custom":
            return self.send_json(200, {"room": room.room()})
        self.error(404, "unknown_url", "Unknown path.")

    def do_DELETE(self):
        if not self.path.startswith(TURNS + "/") or not self.authorized():
            return self.error(404, "unknown_url", "Unknown path.")
        self.server.fixture.cancel(self)

    def do_POST(self):
        if self.headers.get("Cookie") is not None:
            return self.error(400, "cookie_forbidden", "Cookies are not supported.")
        if self.path.startswith(TURNS):
            if not self.authorized():
                return self.error(401, "unauthorized", "Node token required.")
            return self.server.fixture.post(self)
        self.server.unexpected_posts.append(self.path)
        self.error(404, "unknown_url", "Unknown path.")


class RoomServeLoopback(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "target")))
        self.sock_path = self.directory / "agent.sock"
        self.agent = MockAgent(self.sock_path)
        self.addCleanup(self.agent.close)
        self.room = RoomFixture(CUSTOM_MODEL, "qwen4exp", "custom")
        self.room.parts = private_parts
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        self.upstream.token = TOKEN
        self.upstream.fixture = self.room
        self.upstream.unexpected_posts = []
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream.shutdown)
        threading.Thread(target=self.upstream.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        self.api = f"http://127.0.0.1:{self.upstream.server_port}"
        self.env = dict(
            os.environ,
            PUBLICOMPUTE_API=self.api,
            PUBLICOMPUTE_ROOM_DEV_PIN=self.room.pin,
        )
        self.env.pop("PUBLICOMPUTE_SERVE_KEY", None)

    def start(self, *args, key=None):
        env = dict(self.env)
        if key is not None:
            env["PUBLICOMPUTE_SERVE_KEY"] = key
        child = subprocess.Popen(
            [str(BINARY), "--socket", str(self.sock_path), "serve", "--listen", "127.0.0.1:0", *args],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        def stop():
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stderr.close()

        self.addCleanup(stop)
        deadline = time.monotonic() + 5
        startup = bytearray()
        while time.monotonic() < deadline:
            if select.select([child.stderr], [], [], max(0, deadline - time.monotonic()))[0]:
                data = os.read(child.stderr.fileno(), 4096)
                if not data:
                    break
                startup.extend(data)
                address = re.search(rb"listening on http://127\.0\.0\.1:(\d+)", startup)
                if address:
                    self.port = int(address.group(1))
                    return child, startup.decode()
        self.fail(f"serve failed to start: {startup.decode(errors='replace')}")

    def request(self, method, path, body=None, headers=None):
        connection = self.connection()
        try:
            connection.request(method, path, None if body is None else json.dumps(body), headers or {})
            reply = connection.getresponse()
            return reply.status, dict(reply.getheaders()), reply.read()
        finally:
            connection.close()

    def connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)

    def stream(self, raw):
        lines = [line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(lines.pop(), b"[DONE]")
        return [json.loads(line) for line in lines]

    def post(self, path, text, stream=False, history=()):
        body = {"messages": [*history, {"role": "user", "content": text}], "stream": stream}
        if path == MESSAGES:
            body.update(model=SONNET, max_tokens=64, thinking={"type": "disabled"})
        return self.request("POST", path, body)

    def messages(self, text="plain", **fields):
        return self.request("POST", MESSAGES, {
            "model": SONNET, "max_tokens": 64, "messages": [{"role": "user", "content": text}],
            **fields,
        })

    def anthropic_events(self, raw):
        self.assertTrue(raw.endswith(b"\n\n"))
        events = []
        for frame in raw[:-2].split(b"\n\n"):
            event, data = frame.split(b"\n")
            self.assertTrue(event.startswith(b"event: "))
            self.assertTrue(data.startswith(b"data: "))
            payload = json.loads(data[6:])
            self.assertEqual(event[7:].decode(), payload["type"])
            events.append(payload)
        return events

    def assert_sealed(self, *sentinels):
        self.assertEqual(self.upstream.unexpected_posts, [], "unexpected plaintext endpoint hit")
        for blob in self.room.uploads + [json.dumps(entry).encode() for entry in self.room.reservations]:
            for sentinel in sentinels:
                self.assertNotIn(sentinel.encode(), blob)

    def test_ui_config_and_route_security(self):
        _, startup = self.start()
        self.assertIn(f"model {CUSTOM_MODEL}, room {ROOM}", startup)
        self.assertNotIn("OPEN chain", startup)

        # GET /ui/config.json returns local node_id and coordinator_pubkey.
        status, headers, raw = self.request("GET", "/ui/config.json")
        self.assertEqual(status, 200, raw)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        cfg = json.loads(raw)
        self.assertEqual(cfg, {"node_id": NODE_ID, "coordinator_pubkey": self.room.pin})

        # Same-origin browser requests allowed on /ui/config.json and /v1/models; cross-origin denied.
        origin_ok = {"Host": f"127.0.0.1:{self.port}", "Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin"}
        origin_bad = {"Host": f"127.0.0.1:{self.port}", "Origin": "http://evil.example"}
        self.assertEqual(self.request("GET", "/ui/config.json", headers=origin_ok)[0], 200)
        self.assertEqual(self.request("GET", "/ui/config.json", headers=origin_bad)[0], 403)
        self.assertEqual(self.request("POST", "/ui/config.json")[0], 405)

        # Legacy account endpoints are no longer proxied.
        for path in ("/v1/me", "/v1/contribution"):
            self.assertEqual(self.request("GET", path)[0], 404, path)

        # /v1/chat/completions rejects browser Origin headers but works without Origin for local coding tools.
        self.assertEqual(
            self.request("POST", PATH, {"messages": [{"role": "user", "content": "hi"}]}, headers=origin_ok)[0],
            403,
        )

    def test_discovery_host_key_and_listen(self):
        for address in ("0.0.0.0:8421", "[::]:8421", "192.0.2.1:8421", "localhost:8421"):
            with self.subTest(address=address):
                child = subprocess.run(
                    [str(BINARY), "--socket", str(self.sock_path), "serve", "--listen", address],
                    env=self.env, capture_output=True, timeout=4,
                )
                self.assertEqual(child.returncode, 1)
                self.assertIn(b"loopback IP", child.stderr)
        self.start(key="api-key-fixture")
        for headers, status in (({"Host": "evil.com"}, 403), ({"Origin": ""}, 403),
                                ({}, 401), ({"Authorization": "Bearer bogus"}, 401),
                                ({"Authorization": "Bearer api-key-fixture"}, 200),
                                ({"x-api-key": "api-key-fixture", "Host": "localhost:8421"}, 200)):
            with self.subTest(headers=headers):
                actual, _, raw = self.request("GET", "/health", headers=headers)
                self.assertEqual(actual, status)
                if status == 200:
                    self.assertEqual(json.loads(raw), {"ok": True, "model": CUSTOM_MODEL})
        status, _, raw = self.request("GET", "/v1/models", headers={"x-api-key": "api-key-fixture"})
        listing = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(listing["object"], "list")
        self.assertEqual([model["id"] for model in listing["data"]], [CUSTOM_MODEL])

    def test_private_openai_replies(self):
        self.start()
        status, _, raw = self.request("POST", PATH, {"max_tokens": 23, "stop": ["1", "2", "3", "4", "5"],
            "messages": [{"role": "developer", "content": "secret rules"},
                         {"role": "user", "content": "secret question"}]})
        self.assertEqual(status, 200, raw)
        reply = json.loads(raw)
        self.assertEqual(reply["choices"][0]["message"],
                         {"role": "assistant", "reasoning_content": "check twice", "content": "\nall good"})
        self.assertEqual(reply["usage"], {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12,
                                          "prompt_tokens_details": {"cached_tokens": 2}})
        self.assertEqual(self.room.prompts[0], {"max_tokens": 23, "stop": ["1", "2", "3", "4"], "messages": [
            {"role": "system", "content": "secret rules"}, {"role": "user", "content": "secret question"}]})

        status, headers, raw = self.post(PATH, "secret question", stream=True)
        self.assertEqual(status, 200, raw)
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        self.assertIn(b": keepalive\n\n", raw)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "\nall good")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(self.room.cancels, [])
        self.assert_sealed("secret", "all good")

    def test_private_openai_tools_and_replay(self):
        self.start()
        status, _, raw = self.request("POST", PATH, {"tools": TOOLS, "stream": True,
            "messages": [{"role": "user", "content": "use tools"}]})
        self.assertEqual(status, 200, raw)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        assistant = tool_history([choice["delta"] for choice in choices])
        first, second = [call["id"] for call in assistant["tool_calls"]]
        status, _, raw = self.request("POST", PATH, {"tools": TOOLS, "messages": [
            {"role": "user", "content": "use tools"}, assistant,
            {"role": "tool", "tool_call_id": second, "content": "second"},
            {"role": "tool", "tool_call_id": first, "content": "first"},
        ]})
        self.assertEqual(status, 200, raw)
        before, after = [prompt["messages"] for prompt in self.room.prompts]
        self.assertEqual(after[:2], before)
        self.assertEqual(after[2]["content"], "<think>" + THINKING + "</think>" + TOOL_TEXT)
        self.assert_sealed("use tools", "Before the call", "another")

    def test_private_anthropic_tools_thinking_and_replay(self):
        self.start()
        status, _, raw = self.messages("use tools", tools=ANTHROPIC_TOOLS, stream=True)
        self.assertEqual(status, 200, raw)
        events = self.anthropic_events(raw)
        self.assertEqual(events[-1], {"type": "message_stop"})
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        blocks = []
        for event in events:
            if event["type"] == "content_block_start":
                blocks.append(dict(event["content_block"], partial=""))
            elif event["type"] == "content_block_delta":
                delta = event["delta"]
                if delta["type"] == "signature_delta":
                    blocks[-1]["signature"] = delta["signature"]
                else:
                    blocks[-1]["partial"] += delta.get("thinking", delta.get("text", delta.get("partial_json", "")))
        self.assertEqual([block["type"] for block in blocks], ["thinking", "text", "tool_use", "tool_use"])
        thinking, text, *calls = blocks
        self.assertEqual(thinking.pop("partial"), THINKING)
        thinking["thinking"] = THINKING
        text["text"] = text.pop("partial").strip()
        for call in calls:
            call["input"] = json.loads(call.pop("partial"))
        results = [{"type": "tool_result", "tool_use_id": call["id"], "content": "ok"} for call in calls]
        status, _, raw = self.messages(tools=ANTHROPIC_TOOLS, messages=[
            {"role": "user", "content": "use tools"}, {"role": "assistant", "content": blocks},
            {"role": "user", "content": results}])
        self.assertEqual(status, 200, raw)
        reply = json.loads(raw)
        self.assertEqual([block["type"] for block in reply["content"]], ["thinking", "text"])
        self.assertEqual(reply["usage"], {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 2})
        before, after = [prompt["messages"] for prompt in self.room.prompts]
        self.assertEqual(after[:2], before)
        self.assertEqual(after[2]["content"], "<think>" + THINKING + "</think>" + TOOL_TEXT)
        self.assert_sealed("use tools", "Before the call", "another")

    def test_private_count_tokens_stays_local(self):
        self.start()
        status, _, raw = self.request("POST", COUNT_TOKENS,
                                      {"model": HAIKU, "messages": [{"role": "user", "content": "secret"}]})
        self.assertEqual(status, 200, raw)
        self.assertGreater(json.loads(raw)["input_tokens"], 0)
        self.assertEqual(self.room.reservations, [])
        self.assert_sealed("secret")

    def test_private_server_refuses_destination_overrides(self):
        self.start()
        message = [{"role": "user", "content": "secret"}]
        for path in (PATH, MESSAGES, COUNT_TOKENS):
            body = {"model": SONNET, "max_tokens": 8, "messages": message}
            for field in ({"room_id": "other"}, {"mode": "OPEN"}, {"quantization": "Q8"},
                          {"weights_sha256": "x"}, {"room_id": None}):
                with self.subTest(path=path, field=field):
                    self.assertEqual(self.request("POST", path, {**body, **field})[0], 400)
            with self.subTest(path=path):
                self.assertEqual(self.request("POST", path, body, {"X-Chat-Mode": "OPEN"})[0], 400)
                self.assertEqual(self.request("POST", path, {**body, "model": "custom-other"})[0], 404)
        self.assertEqual(self.room.reservations, [])
        self.assert_sealed("secret")

    def test_private_disconnect_while_queued_and_shutdown(self):
        child, _ = self.start()
        self.room.wait_in_queue = True
        for stop in ("disconnect", "shutdown"):
            with self.subTest(stop=stop):
                self.room.queued.clear()
                self.room.cancelled.clear()
                connection = self.connection()
                self.addCleanup(connection.close)
                connection.request("POST", PATH, json.dumps({"messages": [{"role": "user", "content": "secret"}]}))
                self.assertTrue(self.room.queued.wait(2))
                start = time.monotonic()
                if stop == "disconnect":
                    connection.sock.shutdown(socket.SHUT_RDWR)
                    connection.close()
                else:
                    child.send_signal(signal.SIGINT)
                self.assertTrue(self.room.cancelled.wait(0.5))
                self.assertLess(time.monotonic() - start, 0.5)
                self.assertEqual(self.room.cancels[-1], self.room.reservations[-1]["turn_id"])
        self.assertEqual(child.wait(timeout=3), 0)
        self.assertEqual(self.room.uploads, [])

    def test_private_broken_answers_fail_and_are_not_cached(self):
        self.start()
        history = [{"role": "user", "content": "hidden question"}, {"role": "assistant", "content": "visible"}]
        for path in (PATH, MESSAGES):
            for mutation in ("tag", "truncated", "done", "duplicate", "partial_line", "error"):
                for stream in (False, True):
                    with self.subTest(path=path, mutation=mutation, stream=stream):
                        self.room.bad_stream = mutation
                        status, _, raw = self.post(path, "hidden question", stream=stream)
                        if not stream:
                            self.assertEqual(status, 529 if (mutation, path) == ("error", MESSAGES)
                                             else 503 if mutation == "error" else 502, raw)
                            self.assertNotIn(b"visible", raw)
                        else:
                            self.assertEqual(status, 200, raw)
                            self.assertIn(b'"error"', raw)
                            self.assertNotIn(b'"finish_reason":"stop"', raw)
                            self.assertNotIn(b"message_stop", raw)
                        if mutation == "tag":
                            self.assertNotIn(b"hidden", raw)
                        self.room.bad_stream = None
                        self.assertEqual(self.post(path, "again", history=history)[0], 200)
                        self.assertEqual(self.room.prompts[-1]["messages"][1]["content"], "visible")
        self.assert_sealed("hidden question")

    def test_private_untrusted_offer_uploads_nothing(self):
        self.start()
        for mutation in ("grant", "signature", "head_key", "head_signature", "room"):
            for path in (PATH, MESSAGES):
                with self.subTest(mutation=mutation, path=path):
                    self.room.bad_offer = mutation
                    status, _, raw = self.post(path, "secret", stream=True)
                    self.assertEqual(status, 502, raw)
        self.assertEqual(self.room.uploads, [])
        self.assertEqual(len(self.room.cancels), 10)
        self.assert_sealed("secret")

    def test_private_destination_change_blocks_before_the_reservation(self):
        self.start()
        self.room.weights = bytes(32)
        for path in (PATH, MESSAGES):
            self.assertEqual(self.post(path, "secret")[0], 403)
        self.room.membership = self.room.catalog_room = False
        for path in (PATH, MESSAGES):
            self.assertEqual(self.post(path, "secret")[0], 403)
        self.assertEqual(self.room.reservations, [])
        self.assert_sealed("secret")

    def test_private_server_needs_a_room_and_trusted_key(self):
        del self.env["PUBLICOMPUTE_ROOM_DEV_PIN"]
        child = subprocess.run(
            [str(BINARY), "--socket", str(self.sock_path), "serve", "--listen", "127.0.0.1:0"],
            env=self.env, capture_output=True, timeout=4,
        )
        self.assertEqual(child.returncode, 1)
        self.assertIn(b"room_disabled", child.stderr)

        self.env["PUBLICOMPUTE_ROOM_DEV_PIN"] = self.room.pin
        self.room.membership = self.room.catalog_room = False
        child = subprocess.run(
            [str(BINARY), "--socket", str(self.sock_path), "serve", "--listen", "127.0.0.1:0"],
            env=self.env, capture_output=True, timeout=4,
        )
        self.assertEqual(child.returncode, 1)
        self.assertIn(b"not_in_room", child.stderr)
        self.assertEqual(self.room.reservations, [])


if __name__ == "__main__":
    unittest.main()
