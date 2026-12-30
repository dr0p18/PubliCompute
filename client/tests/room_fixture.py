"""A loopback coordinator and head with independent room protocol encoding."""

import base64
import hashlib
import json
import os
import struct
import threading
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, utils
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand
from cryptography.hazmat.primitives.hmac import HMAC


TURNS = "/v1/custom/turns"
MODE = "ROOM_E2E_V1"
ROOM = "room-fixture"
Q4 = "Q4"
WEIGHTS = bytes(range(32))


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def decode(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def point(key):
    return key.public_key().public_bytes(serialization.Encoding.X962,
                                         serialization.PublicFormat.UncompressedPoint)


def identifier(text):
    data = text.encode()
    return struct.pack(">H", len(data)) + data


class RoomFixture:
    def __init__(self, model, architecture="llama", kind="custom"):
        self.model = model
        self.architecture = architecture
        self.kind = kind
        self.signer = ed25519.Ed25519PrivateKey.generate()
        self.identity = ec.generate_private_key(ec.SECP256R1())
        self.pin = b64(self.signer.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw))
        self.entries = {}
        self.reservations = []
        self.uploads = []
        self.prompts = []
        self.cancels = []
        self.cancelled = threading.Event()
        self.queued = threading.Event()
        self.streaming = threading.Event()
        self.wait_in_queue = False
        self.wait_in_stream = False
        self.bad_offer = None
        self.bad_stream = None
        self.reservation_error = None
        self.upload_error = None
        self.membership = True
        self.catalog_room = True
        self.weights = WEIGHTS
        self.parts = lambda request: ["private ", "answer"]
        self.usage = {"prompt_tokens": 9, "completion_tokens": 3, "cached_tokens": 2}

    def room(self):
        if not self.membership:
            return None
        return {"id": ROOM, "role": "member", "ctx_per_slot": 8192, "members": [],
                "model": {"id": self.model, "kind": self.kind, "display_name": "Fixture",
                          "architecture": self.architecture, "quantization": Q4, "license": "MIT",
                          "total_bytes": 100}}

    def catalog(self):
        if not self.catalog_room:
            return []
        return [{"id": self.model, "room_id": ROOM, "mode": MODE, "architecture": self.architecture,
                 "quantization": Q4, "weights_sha256": b64(self.weights), "availability": {MODE: "READY"}}]

    def post(self, handler):
        payload = handler.rfile.read(int(handler.headers["Content-Length"]))
        assert handler.headers.get("X-Chat-Mode") is None
        assert handler.headers["Cache-Control"] == "no-store"
        if handler.path == TURNS:
            self.reserve(handler, payload)
        else:
            self.stream(handler, payload)

    def reserve(self, handler, payload):
        assert handler.headers["Content-Type"] == "application/json"
        meta = json.loads(payload)
        self.reservations.append(meta)
        self.queued.set()
        assert set(meta) == {"mode", "room_id", "model_id", "quantization", "weights_sha256",
                             "turn_id", "client_key"}
        assert (meta["mode"], meta["room_id"], meta["model_id"], meta["quantization"], meta["weights_sha256"]) == (
            MODE, ROOM, self.model, Q4, b64(WEIGHTS))
        assert len(decode(meta["turn_id"])) == 32
        if self.reservation_error:
            status, code = self.reservation_error
            return self.send_json(handler, status, {"error": {"code": code, "message": "remote sentinel"}})
        if self.wait_in_queue:
            self.cancelled.wait(5)
            return self.send_json(handler, 418, {})
        head = ec.generate_private_key(ec.SECP256R1())
        head_key = point(head)
        client_key = decode(meta["client_key"])
        now = int(time.time())
        ends = now + (2 if self.bad_stream == "expired" else 120)
        grant = (b"publicompute/room/grant/1" + decode(meta["turn_id"]) + os.urandom(32)
                 + identifier("lease") + identifier(ROOM if self.bad_offer != "room" else "other-room")
                 + identifier("chain") + struct.pack(">Q", 1) + identifier("head") + point(self.identity)
                 + identifier(self.model) + identifier(Q4) + WEIGHTS + client_key
                 + struct.pack(">BIIQQQ", 2, 8192, 4096, now, min(now + 30, ends), ends))
        signature = self.signer.sign(grant)
        transcript = hashlib.sha256(b"publicompute/room/handshake/1" + grant + signature + head_key).digest()
        head_signature = self.identity.sign(transcript, ec.ECDSA(hashes.SHA256()))
        r, s = utils.decode_dss_signature(head_signature)
        proof = r.to_bytes(32, "big") + s.to_bytes(32, "big")
        peer = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), client_key)
        shared = head.exchange(ec.ECDH(), peer)
        extract = HMAC(transcript, hashes.SHA256())
        extract.update(shared)
        key = extract.finalize()

        def expand(direction):
            info = f"publicompute/room/{direction}/1".encode()
            return AESGCM(HKDFExpand(hashes.SHA256(), 32, info).derive(key))

        self.entries[meta["turn_id"]] = (expand("request"), expand("response"), transcript, ends, handler.headers["Authorization"])
        offer = {"grant": b64(grant), "signature": b64(signature),
                 "head_key": b64(head_key), "head_signature": b64(proof)}
        if self.bad_offer in offer:
            offer[self.bad_offer] = b64(bytes(len(decode(offer[self.bad_offer]))))
        self.send_json(handler, 200, offer)

    def stream(self, handler, record):
        assert handler.headers["Content-Type"] == "application/octet-stream"
        turn = handler.path.split("/")[-2]
        key_in, key_out, transcript, ends, auth = self.entries.pop(turn)
        assert handler.headers["Authorization"] == auth
        self.uploads.append(record)
        if self.upload_error:
            status, code = self.upload_error
            return self.send_json(handler, status, {"error": {"code": code, "message": "remote sentinel"}})
        kind, seq, size = struct.unpack(">BQI", record[:13])
        assert (kind, seq, size) == (1, 0, len(record) - 13 - 16)
        plaintext = key_in.decrypt(bytes(12), record[13:], transcript + record[:13])
        request = json.loads(plaintext)
        assert set(request) <= {"messages", "temperature", "top_p", "top_k", "max_tokens", "stop"}
        self.prompts.append(request)
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True

        def event(kind, seq, value, corrupt=False):
            data = json.dumps(value, ensure_ascii=False).encode()
            prefix = struct.pack(">BQI", kind, seq, len(data))
            blob = prefix + key_out.encrypt(seq.to_bytes(12, "big"), data, transcript + prefix)
            if corrupt:
                blob = blob[:-1] + bytes([blob[-1] ^ 1])
            return f"event: room.record\r\ndata: {b64(blob)}\r\n\r\n".encode()

        def write(data):
            handler.wfile.write(data)
            handler.wfile.flush()

        try:
            write(b": keepalive\r\n\r\n")
            if self.bad_stream == "expired":
                time.sleep(max(0, ends - time.time() + 0.05))
            for i, part in enumerate(self.parts(request)):
                chunk = event(2, i, {"text": part}, self.bad_stream == "tag" and i == 0)
                write(chunk[:11])
                write(chunk[11:])
            self.streaming.set()
            if self.wait_in_stream:
                self.cancelled.wait(5)
                return
            if self.bad_stream == "truncated":
                return
            if self.bad_stream == "error":
                return write(event(4, i + 1, {"code": "capacity_unavailable"}))
            final = event(3, i + 1, {"finish_reason": "stop", "usage": self.usage})
            write(final)
            if self.bad_stream == "done":
                write(b"data: [DONE]\n\n")
            if self.bad_stream == "duplicate":
                write(final)
            if self.bad_stream == "partial_line":
                write(b"event: unknown")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def cancel(self, handler):
        self.cancels.append(handler.path.split("/")[-1])
        self.cancelled.set()
        handler.send_response(204)
        handler.send_header("Connection", "close")
        handler.close_connection = True
        handler.end_headers()

    @staticmethod
    def send_json(handler, status, value):
        try:
            raw = json.dumps(value).encode()
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(raw)))
            handler.send_header("Connection", "close")
            handler.close_connection = True
            handler.end_headers()
            handler.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass
