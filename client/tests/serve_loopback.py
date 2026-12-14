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
        if self.path == "/v1/models":
            data = [{"id": MODEL}, {"id": "public-other"}]
            if self.server.room:
                data.append({"id": CUSTOM_MODEL, "architecture": "qwen4exp", "room_id": ROOM})
            return self.send_json(200, {"object": "list", "data": data})
        if self.path == "/v1/custom":
            return self.send_json(200, {"room": self.server.room})
        self.error(404, "unknown_url", "Unknown path.")

    def do_POST(self):
        if self.path != PATH:
            return self.error(404, "unknown_url", "Unknown path.")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cookie = self.headers.get("Cookie")
        self.server.requests.append((cookie, body))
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


class ServeLoopback(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "target")))
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        self.upstream.session = SESSION
        self.upstream.room = None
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
        assistant = {"role": "assistant",
                     "reasoning_content": "".join(d.get("reasoning_content", "") for d in deltas).strip(),
                     "content": "".join(d.get("content", "") for d in deltas).strip(),
                     "tool_calls": [call.copy() for d in deltas for call in d.get("tool_calls", [])]}
        self.assertEqual(assistant["content"], "Before the call.")
        self.assertEqual(len(assistant["tool_calls"]), 2)
        for index, call in enumerate(assistant["tool_calls"]):
            self.assertEqual(call.pop("index"), index)
            self.assertRegex(call["id"], r"^call_[0-9a-f]{16}$")
            args = json.loads(call["function"]["arguments"])
            self.assertEqual(args["code"], CODE if index == 0 else "another")
            args["z"] = dict(reversed(list(args["z"].items())))
            call["function"]["arguments"] = json.dumps(dict(reversed(list(args.items()))), indent=2)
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

    def test_session_redaction_and_reload_once(self):
        child, _ = self.start("-v")
        status, _, raw = self.chat("echo session", stream=True)
        self.assertEqual(status, 200)
        self.assertNotIn(SESSION.encode(), raw)
        choices = [chunk["choices"][0] for chunk in self.stream(raw)]
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices),
                         "pc_session=[redacted] previous=[redacted]")
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in choices), "[redacted]")

        new_token = "new_session_secret"
        self.upstream.session = new_token
        self.write_session(new_token)
        status, _, raw = self.chat("echo session")
        self.assertEqual(status, 200, raw)
        self.assertEqual([cookie for cookie, _ in self.upstream.requests],
                         [f"pc_session={token}" for token in (SESSION, SESSION, new_token)])
        self.assertNotIn(SESSION.encode(), raw)
        self.assertNotIn(new_token.encode(), raw)
        self.upstream.session = "not-on-disk"
        status, _, raw = self.chat("echo session")
        self.assertEqual(status, 401, raw)
        self.assertEqual(len(self.upstream.requests), 5)
        self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")
        child.terminate()
        self.assertEqual(child.wait(timeout=3), 0)
        logs = child.stderr.read()
        self.assertNotIn(SESSION.encode(), logs)
        self.assertNotIn(new_token.encode(), logs)

    def test_custom_room_binding_and_errors_without_fallback(self):
        self.upstream.room = {"id": ROOM, "role": "member", "ctx_per_slot": 8192, "members": [],
                              "model": {"id": CUSTOM_MODEL, "kind": "custom", "display_name": "Fixture",
                                        "architecture": "qwen4exp", "quantization": "Q4", "license": "MIT",
                                        "total_bytes": 100}}
        _, startup = self.start()
        self.assertNotIn("privacy: OPEN chain", startup)
        status, _, raw = self.chat("private")
        self.assertEqual(status, 200, raw)
        self.assertEqual(self.upstream.requests[-1][1]["room_id"], ROOM)
        self.assertEqual(self.upstream.requests[-1][1]["model"], CUSTOM_MODEL)

        self.start("--room", ROOM, "--strict-model")
        for code, error in ((403, "room_access_revoked"), (503, "room_chain_not_ready")):
            self.upstream.room_error = (code, error)
            status, _, raw = self.chat("private", model=CUSTOM_MODEL, stream=True)
            self.assertEqual(status, code)
            self.assertEqual(json.loads(raw)["error"]["code"], error)
        status, _, raw = self.chat("private", model="public-other")
        self.assertEqual(status, 404, raw)
        self.assertEqual(len(self.upstream.requests), 3)
        self.assertTrue(all(body["room_id"] == ROOM for _, body in self.upstream.requests))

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

    def test_anthropic_upstream_errors_and_private_room_binding(self):
        _, startup = self.start("--room", ROOM, "--model", CUSTOM_MODEL)
        self.assertIn(f"model {CUSTOM_MODEL}, room {ROOM}", startup)
        self.assertNotIn("privacy: OPEN chain", startup)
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
        self.assertTrue(all(body["room_id"] == ROOM and body["model"] == CUSTOM_MODEL
                            for _, body in self.upstream.requests))

        self.upstream.room_error = None
        status, _, raw = self.messages("stream error", stream=True)
        self.assertEqual(status, 200, raw)
        events = self.anthropic_events(raw)
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-1], {"type": "error",
            "error": {"type": "overloaded_error", "message": "Unavailable: [redacted]"}})
        self.assertFalse(any(event["type"] == "message_stop" for event in events))

    def test_anthropic_session_reload_and_redaction(self):
        self.start()
        new_token = "new_session_secret"
        self.upstream.session = new_token
        self.write_session(new_token)
        status, _, raw = self.messages("echo session", stream=True, model=SESSION)
        self.assertEqual(status, 200, raw)
        self.assertEqual([cookie for cookie, _ in self.upstream.requests],
                         [f"pc_session={token}" for token in (SESSION, new_token)])
        self.assertNotIn(SESSION.encode(), raw)
        self.assertNotIn(new_token.encode(), raw)
        self.assertEqual(self.anthropic_events(raw)[0]["message"]["model"], "[redacted]")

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


if __name__ == "__main__":
    unittest.main()
