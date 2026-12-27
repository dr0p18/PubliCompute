#!/usr/bin/env python3
"""Exercise the real serve command with a local coordinator and no model weights."""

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
SESSION = "fixture_session_secret"
PATH = "/v1/chat/completions"
MESSAGES = "/v1/messages"
COUNT_TOKENS = MESSAGES + "/count_tokens"
SONNET = "claude-sonnet-4-6"
HAIKU = "claude-haiku-4-5"
USAGE = {"prompt_tokens": 70, "completion_tokens": 15, "total_tokens": 85,
         "prompt_tokens_details": {"cached_tokens": 0}}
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
ANTHROPIC_USAGE = {"input_tokens": 70, "output_tokens": 15, "cache_read_input_tokens": 0}


def qwen_prompt(messages):
    """Render the assistant prefix used by the head for the fixture transcript."""
    prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    for message in messages:
        role, content = message["role"], message["content"]
        prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return (prompt + "<|im_start|>assistant\n<think>").encode()


class Hold:
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()
        self.release = threading.Event()
        self.closed_at = None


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

    def do_GET(self):
        if self.headers.get("Cookie") != f"pc_session={self.server.session}":
            return self.error(401, "unauthorized", "Sign in first.")
        room = self.server.fixture
        if self.path == "/v1/models":
            data = [{"id": MODEL}, {"id": "public-other"}]
            if room:
                data = [entry for entry in data if entry["id"] != room.model] + room.catalog()
            return self.send_json(200, {"object": "list", "data": data})
        if self.path == "/v1/custom":
            return self.send_json(200, {"room": room.room() if room else None})
        self.error(404, "unknown_url", "Unknown path.")

    def do_DELETE(self):
        if not self.path.startswith(TURNS + "/") or self.headers.get("Cookie") != f"pc_session={self.server.session}":
            return self.error(404, "unknown_url", "Unknown path.")
        self.server.fixture.cancel(self)

    def do_POST(self):
        if self.path.startswith(TURNS) and self.server.fixture:
            return self.server.fixture.post(self)
        if self.path != PATH:
            return self.error(404, "unknown_url", "Unknown path.")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cookie = self.headers.get("Cookie")
        self.server.requests.append((cookie, body))
        if self.headers.get("X-Chat-Mode") != "OPEN":
            return self.error(400, "invalid_request", "The chat mode is missing.")
        if cookie != f"pc_session={self.server.session}":
            return self.error(401, "unauthorized", "Sign in again.")
        if not body.get("stream"):
            return self.error(400, "invalid_request", "Expected an upstream stream.")
        if self.server.room_error:
            status, code = self.server.room_error
            return self.error(status, code, "The private room is unavailable.")

        last = body["messages"][-1]["content"]
        if last in self.server.holds:
            hold = self.server.holds[last]
            if last == "streaming hold":
                return self.answer(["checking</think>", "partial"], hold=hold)
            if self.wait_for_disconnect(hold):
                return
        if last == "use tools":
            self.server.prefix = qwen_prompt(body["messages"]) + (THINKING + "</think>" + TOOL_TEXT).encode()
            self.server.first_messages = body["messages"]
            return self.answer(list(THINKING + "</think>" + TOOL_TEXT))
        if last.startswith("<tool_response>"):
            self.server.prefix_hit = qwen_prompt(body["messages"]).startswith(self.server.prefix)
            cached = 64 if self.server.prefix_hit else 0
            return self.answer(["checked</think>", "done"], cached=cached)
        if last == "reasoning limit":
            return self.answer(["still ", "thinking</th"], finish="length")
        if last == "tool limit":
            return self.answer(["thought</think>ok<tool_", "call>\n<function=edit>"], finish="length")
        if last == "stream error":
            return self.answer(["thought</think>ok"],
                               error={"code": "no_capacity", "message": f"Unavailable: {SESSION}"})
        if last == "echo session":
            token = self.server.session
            midpoint = len(token) // 2
            return self.answer([token[:midpoint], token[midpoint:], "</think>pc_session=",
                                token[:midpoint], token[midpoint:], f" previous={SESSION}"])
        self.answer(["<th", "ink>check ", "twice</thi", "nk>\n", "all ", "good"])

    def wait_for_disconnect(self, hold):
        hold.started.set()
        until = time.monotonic() + 5
        while not hold.release.is_set() and time.monotonic() < until:
            if select.select([self.connection], [], [], 0.01)[0]:
                try:
                    closed = not self.connection.recv(1, socket.MSG_PEEK)
                except (ConnectionResetError, BrokenPipeError):
                    closed = True
                if closed:
                    hold.closed_at = time.monotonic()
                    hold.closed.set()
                    self.close_connection = True
                    return True
        return False

    def answer(self, pieces, finish="stop", cached=0, hold=None, error=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def event(value):
            payload = value if isinstance(value, str) else json.dumps(value)
            self.wfile.write(f"data: {payload}\n\n".encode())

        try:
            self.wfile.write(b": ok\n\nevent: publicompute.route\ndata: {}\n\n: keepalive\n\n")
            for part in pieces:
                event({"choices": [{"delta": {"content": part}}]})
            if hold is not None and self.wait_for_disconnect(hold):
                return
            if error is not None:
                event({"error": error})
                event("[DONE]")
                return
            usage = dict(USAGE, prompt_tokens_details={"cached_tokens": cached})
            event({"choices": [{"delta": {}, "finish_reason": finish}], "usage": usage,
                   "publicompute": {"seat_kind": "borrowed"}})
            event("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass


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


class Server(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "target")))
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        self.upstream.session = SESSION
        self.upstream.fixture = None
        self.upstream.room_error = None
        self.upstream.requests = []
        self.upstream.holds = {}
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream.shutdown)
        threading.Thread(target=self.upstream.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        self.api = f"http://127.0.0.1:{self.upstream.server_port}"
        self.config = self.directory / "publicompute"
        self.config.mkdir(mode=0o700)
        self.write_session(SESSION)
        self.env = dict(os.environ, XDG_CONFIG_HOME=str(self.directory), PUBLICOMPUTE_API=self.api)
        self.env.pop("PUBLICOMPUTE_SERVE_KEY", None)

    def write_session(self, token):
        draft = self.config / "session.new"
        with os.fdopen(os.open(draft, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as file:
            json.dump({"token": token, "api": self.api, "expires_at": int(time.time()) + 600}, file)
        draft.replace(self.config / "session")

    def start(self, *args, key=None):
        env = dict(self.env)
        if key is not None:
            env["PUBLICOMPUTE_SERVE_KEY"] = key
        child = subprocess.Popen([str(BINARY), "--socket", str(self.directory / "agent.sock"),
                                  "serve", "--listen", "127.0.0.1:0", *args],
                                 env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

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

    def chat(self, text, **fields):
        return self.request("POST", PATH, {"messages": [{"role": "user", "content": text}], **fields})

    def stream(self, raw):
        lines = [line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(lines.pop(), b"[DONE]")
        return [json.loads(line) for line in lines]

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

class ServeLoopback(Server):
    def test_discovery_host_origin_key_and_listen(self):
        for address in ("0.0.0.0:8421", "[::]:8421", "192.0.2.1:8421", "localhost:8421"):
            with self.subTest(address=address):
                child = subprocess.run([str(BINARY), "serve", "--listen", address],
                                       env=self.env, capture_output=True, timeout=4)
                self.assertEqual(child.returncode, 1)
                self.assertIn(b"loopback IP", child.stderr)
        _, startup = self.start("--model", "qwen4", key="api-key-fixture")
        self.assertIn("privacy: OPEN chain (head and tail hosts can read prompts; use a custom room for private code)", startup)
        for headers, status in (({"Host": "evil.com"}, 403), ({"Origin": ""}, 403),
                                ({}, 401), ({"Authorization": "Bearer bogus"}, 401),
                                ({"Authorization": "Bearer api-key-fixture"}, 200),
                                ({"x-api-key": "api-key-fixture", "Host": "localhost:8421"}, 200)):
            with self.subTest(headers=headers):
                actual, _, raw = self.request("GET", "/health", headers=headers)
                self.assertEqual(actual, status)
                if status == 200:
                    self.assertEqual(json.loads(raw), {"ok": True, "model": MODEL})
        status, _, raw = self.request("GET", "/v1/models", headers={"x-api-key": "api-key-fixture"})
        listing = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(listing["object"], "list")
        self.assertEqual([model["id"] for model in listing["data"]], [MODEL, "public-other"])

    def test_plain_streaming_and_request_normalization(self):
        child, _ = self.start("-v")
        status, headers, raw = self.request("POST", PATH, {
            "messages": [{"role": "developer", "content": [{"type": "text", "text": "rules"}]},
                         {"role": "user", "content": [{"type": "text", "text": "plain"}]}],
            "max_tokens": 32, "max_completion_tokens": 23, "stop": ["1", "2", "3", "4", "5"],
        })
        result = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(int(headers["Content-Length"]), len(raw))
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["choices"], [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "reasoning_content": "check twice", "content": "\nall good",
        }}])
        self.assertEqual(result["usage"], USAGE)
        _, upstream = self.upstream.requests[-1]
        self.assertEqual(upstream["messages"], [{"role": "system", "content": "rules"},
                                               {"role": "user", "content": "plain"}])
        self.assertEqual(upstream["max_tokens"], 23)
        self.assertEqual(upstream["stop"], ["1", "2", "3", "4"])
        self.assertTrue(upstream["stream"])

        status, headers, raw = self.chat("plain", stream=True, stream_options={"include_usage": True})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        self.assertIn(b": keepalive\n\n", raw)
        chunks = self.stream(raw)
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"], USAGE)
        self.assertTrue(all(chunk["object"] == "chat.completion.chunk" for chunk in chunks))
        choices = [chunk["choices"][0] for chunk in chunks[:-1]]
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in choices), "check twice")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "\nall good")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertTrue(all(chunk["usage"] is None for chunk in chunks[:-1]))

        for fields, message in (({"n": 2}, "n=1"),
                                ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "Images")):
            status, _, raw = self.chat("plain", **fields)
            self.assertEqual(status, 400)
            self.assertIn(message, json.loads(raw)["error"]["message"])
        child.terminate()
        self.assertEqual(child.wait(timeout=3), 0)
        self.assertRegex(child.stderr.read().decode(), r"conv=[0-9a-f]{16} turn=1 prompt=70 cached=0 seat=borrowed")

    def test_tool_call_history_replays_the_generated_prefix(self):
        self.start()
        status, _, raw = self.chat("use tools", tools=TOOLS, stream=True)
        self.assertEqual(status, 200)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.assertTrue(all("usage" not in chunk for chunk in self.stream(raw)))
        deltas = [choice["delta"] for choice in choices]
        calls = [call for d in deltas for call in d.get("tool_calls", [])]
        self.assertEqual([call["index"] for call in calls], [0, 1])
        for index, call in enumerate(calls):
            self.assertRegex(call["id"], r"^call_[0-9a-f]{16}$")
            self.assertEqual(json.loads(call["function"]["arguments"])["code"], CODE if index == 0 else "another")
        assistant = tool_history(deltas)
        self.assertEqual(assistant["content"], "Before the call.")
        first, second = [call["id"] for call in assistant["tool_calls"]]
        self.assertNotEqual(first, second)
        status, _, raw = self.request("POST", PATH, {"tools": TOOLS, "messages": [
            {"role": "user", "content": "use tools"}, assistant,
            {"role": "tool", "tool_call_id": second, "content": "second"},
            {"role": "tool", "tool_call_id": first, "content": "first"},
        ]})
        self.assertEqual(status, 200, raw)
        messages = self.upstream.requests[-1][1]["messages"]
        self.assertEqual(messages[:2], self.upstream.first_messages)
        self.assertEqual(messages[-2]["content"], "<think>" + THINKING + "</think>" + TOOL_TEXT)
        self.assertEqual(messages[-1], {"role": "user", "content":
            "<tool_response>\nfirst\n</tool_response>\n<tool_response>\nsecond\n</tool_response>"})
        self.assertTrue(self.upstream.prefix_hit)
        self.assertEqual(json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"], 64)

    def test_length_during_reasoning_and_tool_call(self):
        self.start()
        status, _, raw = self.chat("reasoning limit")
        self.assertEqual(status, 200)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["message"]["reasoning_content"], "still thinking</th")
        status, _, raw = self.chat("tool limit", tools=TOOLS, stream=True)
        self.assertEqual(status, 200)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual(choices[-1]["finish_reason"], "length")
        self.assertEqual("".join(ch["delta"].get("content", "") for ch in choices), "ok<tool_call>\n<function=edit>")
        self.assertTrue(all("tool_calls" not in ch["delta"] for ch in choices))

    def test_parallel_requests_and_disconnect_while_waiting_for_headers(self):
        self.start()
        first, second = Hold(), Hold()
        self.upstream.holds.update(first=first, second=second)
        self.addCleanup(first.release.set)
        self.addCleanup(second.release.set)
        one, two = self.connection(), self.connection()
        self.addCleanup(one.close)
        self.addCleanup(two.close)
        for connection, name in ((one, "first"), (two, "second")):
            connection.request("POST", PATH, json.dumps({"messages": [{"role": "user", "content": name}]}))
        self.assertTrue(first.started.wait(2))
        self.assertTrue(second.started.wait(2))
        start = time.monotonic()
        one.sock.shutdown(socket.SHUT_RDWR)
        one.close()
        self.assertTrue(first.closed.wait(0.5), "the coordinator connection survived local cancellation")
        self.assertLess(first.closed_at - start, 0.5)
        self.assertFalse(second.closed.is_set())
        second.release.set()
        reply = two.getresponse()
        self.assertEqual(reply.status, 200)
        self.assertEqual(json.loads(reply.read())["choices"][0]["message"]["content"], "\nall good")

    def test_disconnect_during_streaming(self):
        self.start("--reasoning=inline")
        hold = Hold()
        self.upstream.holds["streaming hold"] = hold
        self.addCleanup(hold.release.set)
        connection = self.connection()
        self.addCleanup(connection.close)
        connection.request("POST", PATH, json.dumps({"stream": True,
            "messages": [{"role": "user", "content": "streaming hold"}]}))
        local_socket = connection.sock
        reply = connection.getresponse()
        self.assertEqual(reply.status, 200)
        result = bytearray()
        while b"partial" not in result:
            line = reply.readline()
            self.assertTrue(line, "the completion ended before the expected delta")
            result.extend(line)
        self.assertIn(b"<think>", result)
        self.assertTrue(hold.started.wait(2))
        start = time.monotonic()
        local_socket.shutdown(socket.SHUT_RDWR)
        reply.close()
        connection.close()
        self.assertTrue(hold.closed.wait(0.5))
        self.assertLess(hold.closed_at - start, 0.5)

    def test_chunked_request_with_continue(self):
        self.start(key="key-fixture")
        raw = json.dumps({"messages": [{"role": "user", "content": "plain"}]}).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as client:
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                           b"Transfer-Encoding: chunked\r\nExpect: 100-continue\r\n"
                           b"X-API-Key: key-fixture\r\n\r\n")
            with client.makefile("rb") as reader:
                self.assertEqual(reader.read(25), b"HTTP/1.1 100 Continue\r\n\r\n")
                for piece in (raw[:10], raw[10:]):
                    client.sendall(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                client.sendall(b"0\r\n\r\n")
                self.assertEqual(reader.readline(), b"HTTP/1.1 200 OK\r\n")
                for line in reader:
                    if line == b"\r\n":
                        break
                self.assertEqual(json.load(reader)["object"], "chat.completion")

    def test_shutdown_cancels_waiting_requests(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig):
                child, _ = self.start()
                hold = Hold()
                self.upstream.holds["shutdown"] = hold
                self.addCleanup(hold.release.set)
                connection = self.connection()
                self.addCleanup(connection.close)
                connection.request("POST", PATH, json.dumps({"messages": [{"role": "user", "content": "shutdown"}]}))
                self.assertTrue(hold.started.wait(2))
                child.send_signal(sig)
                self.assertEqual(child.wait(timeout=3), 0)
                self.assertTrue(hold.closed.wait(0.5))
                with self.assertRaises(OSError):
                    socket.create_connection(("127.0.0.1", self.port), timeout=0.5)

    def test_session_redaction_and_no_repost_after_login_changes(self):
        child, _ = self.start("-v")
        status, _, raw = self.chat("echo session", stream=True)
        self.assertEqual(status, 200)
        self.assertNotIn(SESSION.encode(), raw)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices),
                         "pc_session=[redacted] previous=[redacted]")
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in choices), "[redacted]")

        self.upstream.room_error = (401, "unauthorized")
        status, _, raw = self.chat("plain")
        self.assertEqual(status, 401, raw)
        self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")
        self.assertEqual(len(self.upstream.requests), 2)

        self.upstream.room_error = None
        new_token = "new_session_secret"
        self.upstream.session = new_token
        self.write_session(new_token)
        status, _, raw = self.chat("plain")
        self.assertEqual(status, 401, raw)
        self.assertIn("restart publicompute serve", json.loads(raw)["error"]["message"])
        self.assertEqual(len(self.upstream.requests), 2)
        child.terminate()
        self.assertEqual(child.wait(timeout=3), 0)
        logs = child.stderr.read()
        self.assertNotIn(SESSION.encode(), logs)
        self.assertNotIn(new_token.encode(), logs)

    def test_anthropic_stream_and_exact_transcript_replay(self):
        _, startup = self.start("-v")
        self.assertIn("POST /v1/chat/completions", startup)
        self.assertIn("POST /v1/messages", startup)
        system = [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}]
        tools = [*ANTHROPIC_TOOLS, {"type": "web_search_20250305", "name": "web_search"}]
        status, headers, raw = self.messages("use tools", tools=tools, system=system, stream=True)
        self.assertEqual(status, 200, raw)
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        events = iter(self.anthropic_events(raw))
        start = next(events)["message"]
        self.assertRegex(start.pop("id"), r"^msg_[0-9a-f]{16}$")
        self.assertEqual(start, {
            "type": "message", "role": "assistant", "model": SONNET, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0},
        })
        self.assertEqual(next(events), {"type": "ping"})

        blocks = []
        for index, (kind, delta_type, key) in enumerate((
            ("thinking", "thinking_delta", "thinking"), ("text", "text_delta", "text"),
            ("tool_use", "input_json_delta", "partial_json"),
            ("tool_use", "input_json_delta", "partial_json"),
        )):
            start = next(events)
            self.assertEqual(start["type"], "content_block_start")
            self.assertEqual(start["index"], index)
            block = start["content_block"]
            self.assertEqual(block["type"], kind)
            if kind == "tool_use":
                self.assertEqual(block["name"], "edit")
                self.assertRegex(block["id"], r"^toolu_[0-9a-f]{16}$")
                self.assertEqual(block["input"], {})
            else:
                self.assertEqual(block[key], "")
            parts = []
            event = next(events)
            while event["type"] == "content_block_delta" and event["delta"]["type"] == delta_type:
                self.assertEqual(event["index"], index)
                parts.append(event["delta"][key])
                event = next(events)
            self.assertTrue(parts)
            value = "".join(parts)
            if kind == "thinking":
                self.assertEqual(value, THINKING)
                self.assertEqual(event["type"], "content_block_delta")
                self.assertEqual(event["index"], index)
                self.assertEqual(event["delta"]["type"], "signature_delta")
                signature = event["delta"]["signature"]
                self.assertRegex(signature, r"^pc_v1_[0-9a-f]{16}$")
                block.update(thinking=value.strip().replace(" ", "  "), signature=signature)
                event = next(events)
            elif kind == "text":
                self.assertEqual(value, "\n\nBefore the call. \n")
                block["text"] = value.strip()
            else:
                block["input"] = json.loads(value)
                self.assertEqual(block["input"]["code"], CODE if index == 2 else "another")
                block["input"]["z"] = dict(reversed(list(block["input"]["z"].items())))
                block["input"] = dict(reversed(list(block["input"].items())))
            self.assertEqual(event, {"type": "content_block_stop", "index": index})
            blocks.append(block)
        self.assertEqual(list(events), [
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
             "usage": ANTHROPIC_USAGE},
            {"type": "message_stop"},
        ])
        first, second = [block["id"] for block in blocks[-2:]]
        self.assertNotEqual(first, second)
        status, _, raw = self.messages(system="rules", tools=tools, messages=[
            {"role": "user", "content": "use tools"},
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": second, "content": "second"},
                {"type": "tool_result", "tool_use_id": first, "is_error": True,
                 "content": [{"type": "text", "text": "first"}, {"type": "text", "text": " failed"}]},
            ]},
        ])
        self.assertEqual(status, 200, raw)
        messages = self.upstream.requests[-1][1]["messages"]
        self.assertEqual(messages[:2], self.upstream.first_messages)
        self.assertEqual(messages[2]["content"], "<think>" + THINKING + "</think>" + TOOL_TEXT)
        self.assertEqual(messages[3], {"role": "user", "content":
            "<tool_response>\n[error]\nfirst failed\n</tool_response>\n<tool_response>\nsecond\n</tool_response>"})
        self.assertTrue(self.upstream.prefix_hit)
        self.assertEqual(json.loads(raw)["usage"],
                         {"input_tokens": 6, "output_tokens": 15, "cache_read_input_tokens": 64})

    def test_anthropic_nonstream_aliases_options_and_tool_input(self):
        self.start()
        for model in (SONNET, HAIKU, "qwen4", "public-other"):
            with self.subTest(model=model):
                status, headers, raw = self.messages(model=model, system="rules", temperature=0.4,
                    top_p=0.8, top_k=10, stop_sequences=["a", "b", "c", "d", "e"],
                    thinking={"type": "disabled"})
                self.assertEqual(status, 200, raw)
                self.assertEqual(headers["Content-Type"], "application/json")
                reply = json.loads(raw)
                self.assertRegex(reply.pop("id"), r"^msg_[0-9a-f]{16}$")
                self.assertEqual(reply, {
                    "type": "message", "role": "assistant", "model": model,
                    "content": [{"type": "text", "text": "\nall good"}],
                    "stop_reason": "end_turn", "stop_sequence": None, "usage": ANTHROPIC_USAGE,
                })
                _, upstream = self.upstream.requests[-1]
                self.assertEqual(upstream, {
                    "model": "public-other" if model == "public-other" else MODEL,
                    "stream": True, "messages": [{"role": "system", "content": "rules"},
                        {"role": "user", "content": "plain"}],
                    "max_tokens": 64, "temperature": 0.4, "top_p": 0.8, "top_k": 10,
                    "stop": ["a", "b", "c", "d"],
                })

        status, _, raw = self.messages("use tools", tools=ANTHROPIC_TOOLS, tool_choice={"type": "any"})
        self.assertEqual(status, 200, raw)
        reply = json.loads(raw)
        self.assertEqual(reply["stop_reason"], "tool_use")
        reasoning, text, first, second = reply["content"]
        self.assertEqual(reasoning["thinking"], THINKING)
        self.assertRegex(reasoning["signature"], r"^pc_v1_[0-9a-f]{16}$")
        self.assertEqual(text, {"type": "text", "text": "\n\nBefore the call. \n"})
        for block, code in ((first, CODE), (second, "another")):
            self.assertRegex(block["id"], r"^toolu_[0-9a-f]{16}$")
            self.assertEqual(block["type"], "tool_use")
            self.assertEqual(block["name"], "edit")
            self.assertEqual(block["input"]["code"], code)

        for text, reason in (("plain", "end_turn"), ("reasoning limit", "max_tokens")):
            status, _, raw = self.messages(text)
            self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(raw)["stop_reason"], reason)

        self.start("--model", "qwen4", "--strict-model")
        status, _, raw = self.messages(model="public-other")
        self.assertEqual(status, 200, raw)
        self.assertEqual(self.upstream.requests[-1][1]["model"], MODEL)
        status, _, raw = self.messages(model=HAIKU)
        self.assertEqual(status, 404, raw)
        self.assertEqual(json.loads(raw)["error"]["type"], "not_found_error")

    def test_anthropic_count_tokens_and_validation(self):
        self.start(key="key-fixture")
        headers = {"x-api-key": "key-fixture"}
        body = {"model": HAIKU, "system": [{"type": "text", "text": "café rules"}],
                "tools": ANTHROPIC_TOOLS, "messages": [{"role": "user", "content": "hello ☕"}]}
        status, _, raw = self.request("POST", COUNT_TOKENS, body, headers=headers)
        self.assertEqual(status, 200, raw)
        size = len("café rules".encode()) + sum(
            len(json.dumps(body[field], ensure_ascii=False, separators=(",", ":")).encode())
            for field in ("tools", "messages")
        )
        self.assertEqual(json.loads(raw), {"input_tokens": (2 * size + 6) // 7})
        status, _, raw = self.request("POST", MESSAGES, body)
        self.assertEqual(status, 401, raw)
        self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")
        status, _, raw = self.request("POST", MESSAGES, body, headers=headers)
        self.assertEqual(status, 400, raw)
        self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")
        for kind in ("image", "document"):
            body.update(max_tokens=64, messages=[{"role": "user", "content": [{"type": kind}]}])
            status, _, raw = self.request("POST", MESSAGES, body, headers=headers)
            self.assertEqual(status, 400, raw)
            self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")
            self.assertIn("Images and documents", json.loads(raw)["error"]["message"])
        self.assertEqual(self.upstream.requests, [])

    def test_anthropic_upstream_errors(self):
        self.start()
        cases = [
            (503, "network_full", 529, "overloaded_error"),
            (503, "room_chain_not_ready", 529, "overloaded_error"),
            (400, "context_length_exceeded", 400, "invalid_request_error"),
            (403, "room_access_revoked", 403, "permission_error"),
            (429, "too_many_chats", 429, "rate_limit_error"),
        ]
        for upstream, code, expected, kind in cases:
            with self.subTest(code=code):
                self.upstream.room_error = (upstream, code)
                status, _, raw = self.messages(stream=True)
                self.assertEqual(status, expected, raw)
                payload = json.loads(raw)
                self.assertEqual(payload["type"], "error")
                self.assertEqual(payload["error"]["type"], kind)
                if code == "context_length_exceeded":
                    self.assertIn("prompt is too long:", payload["error"]["message"])
        self.assertEqual(len(self.upstream.requests), len(cases))

        self.upstream.room_error = None
        status, _, raw = self.messages("stream error", stream=True)
        self.assertEqual(status, 200, raw)
        events = self.anthropic_events(raw)
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-1], {"type": "error",
            "error": {"type": "overloaded_error", "message": "Unavailable: [redacted]"}})
        self.assertFalse(any(event["type"] == "message_stop" for event in events))

    def test_anthropic_redaction_and_new_login(self):
        self.start()
        status, _, raw = self.messages("echo session", stream=True, model=SESSION)
        self.assertEqual(status, 200, raw)
        self.assertNotIn(SESSION.encode(), raw)
        self.assertEqual(self.anthropic_events(raw)[0]["message"]["model"], "[redacted]")
        new_token = "new_session_secret"
        self.upstream.session = new_token
        self.write_session(new_token)
        status, _, raw = self.messages("echo session", stream=True)
        self.assertEqual(status, 401, raw)
        self.assertEqual(len(self.upstream.requests), 1)

    def test_anthropic_disconnect_during_streaming(self):
        self.start()
        hold = Hold()
        self.upstream.holds["streaming hold"] = hold
        self.addCleanup(hold.release.set)
        connection = self.connection()
        self.addCleanup(connection.close)
        connection.request("POST", MESSAGES, json.dumps({"model": SONNET, "max_tokens": 64,
            "stream": True, "messages": [{"role": "user", "content": "streaming hold"}]}))
        local_socket = connection.sock
        with connection.getresponse() as reply:
            self.assertEqual(reply.status, 200)
            while True:
                line = reply.readline()
                self.assertTrue(line, "the completion ended before the expected delta")
                if b"partial" in line:
                    break
            self.assertTrue(hold.started.wait(2))
            start = time.monotonic()
            local_socket.shutdown(socket.SHUT_RDWR)
        connection.close()
        self.assertTrue(hold.closed.wait(0.5))
        self.assertLess(hold.closed_at - start, 0.5)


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


class RoomLoopback(Server):
    def setUp(self):
        super().setUp()
        self.room = RoomFixture(CUSTOM_MODEL, "qwen4exp", "custom")
        self.room.parts = private_parts
        self.upstream.fixture = self.room
        self.env["PUBLICOMPUTE_ROOM_DEV_PIN"] = self.room.pin

    def assert_sealed(self, *sentinels):
        self.assertEqual(self.upstream.requests, [], "a private server used the public endpoint")
        for blob in self.room.uploads + [json.dumps(entry).encode() for entry in self.room.reservations]:
            for sentinel in sentinels:
                self.assertNotIn(sentinel.encode(), blob)

    def post(self, path, text, stream=False, history=()):
        body = {"messages": [*history, {"role": "user", "content": text}], "stream": stream}
        if path == MESSAGES:
            # With thinking hidden there is no signature, so plain history can hit the cache.
            body.update(model=SONNET, max_tokens=64, thinking={"type": "disabled"})
        return self.request("POST", path, body)

    def test_private_openai_replies(self):
        _, startup = self.start()
        self.assertIn(f"model {CUSTOM_MODEL}, room {ROOM}", startup)
        self.assertNotIn("privacy: OPEN chain", startup)
        _, _, raw = self.request("GET", "/v1/models")
        self.assertEqual([model["id"] for model in json.loads(raw)["data"]], [CUSTOM_MODEL])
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
                for model in (MODEL, "public-other", "custom-other"):
                    self.assertEqual(self.request("POST", path, {**body, "model": model})[0], 404, model)
        self.assertEqual(self.room.reservations, [])
        self.assert_sealed("secret")

    def test_private_disconnect_cancels_the_turn_and_caches_nothing(self):
        self.start()
        for path in (PATH, MESSAGES):
            with self.subTest(path=path):
                question = f"hidden {path}"
                history = [{"role": "user", "content": question}, {"role": "assistant", "content": "visible"}]
                self.room.wait_in_stream = True
                self.room.cancelled.clear()
                connection = self.connection()
                self.addCleanup(connection.close)
                body = {"model": SONNET, "max_tokens": 64, "stream": True, "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": question}]}
                connection.request("POST", path, json.dumps(body))
                local_socket = connection.sock
                reply = connection.getresponse()
                self.assertEqual(reply.status, 200)
                while True:
                    line = reply.readline()
                    self.assertTrue(line, "the completion ended before the expected delta")
                    if b"visible" in line:
                        break
                start = time.monotonic()
                local_socket.shutdown(socket.SHUT_RDWR)
                reply.close()
                connection.close()
                self.assertTrue(self.room.cancelled.wait(0.5))
                self.assertLess(time.monotonic() - start, 0.5)
                self.assertEqual(self.room.cancels[-1], self.room.reservations[-1]["turn_id"])

                # The aborted answer was not remembered; a complete one is.
                self.room.wait_in_stream = False
                self.assertEqual(self.post(path, "again", history=history)[0], 200)
                self.assertEqual(self.room.prompts[-1]["messages"][1]["content"], "visible")
                self.assertEqual(self.post(path, question)[0], 200)
                self.assertEqual(self.post(path, "again", history=history)[0], 200)
                self.assertEqual(self.room.prompts[-1]["messages"][1]["content"], "\n\nvisible \n")
        self.assertEqual(len(self.room.cancels), 2)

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

    def test_private_refusals_are_never_reposted(self):
        self.start()
        for path in (PATH, MESSAGES):
            for phase in ("reservation", "upload"):
                with self.subTest(path=path, phase=phase):
                    self.room.reservation_error = (401, "unauthorized") if phase == "reservation" else None
                    self.room.upload_error = (401, "unauthorized") if phase == "upload" else None
                    reserved, uploaded = len(self.room.reservations), len(self.room.uploads)
                    status, _, raw = self.post(path, "secret", stream=True)
                    self.assertEqual(status, 401, raw)
                    self.assertNotIn(b"remote sentinel", raw)
                    self.assertEqual(len(self.room.reservations), reserved + 1)
                    self.assertEqual(len(self.room.uploads), uploaded + (phase == "upload"))
        self.assert_sealed("secret")

    def test_private_server_needs_a_trusted_key(self):
        del self.env["PUBLICOMPUTE_ROOM_DEV_PIN"]
        child = subprocess.run([str(BINARY), "serve", "--listen", "127.0.0.1:0"],
                               env=self.env, capture_output=True, timeout=4)
        self.assertEqual(child.returncode, 1)
        self.assertIn(b"room_disabled", child.stderr)
        self.assertEqual(self.room.reservations, [])


if __name__ == "__main__":
    unittest.main()
