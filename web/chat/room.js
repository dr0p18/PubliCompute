// PubliCompute chat: end-to-end encrypted private rooms (ROOM_E2E_V1). No DOM and no network calls here:
// the page sends the requests that this module describes and hands back what it receives.
// Contract: ROOM_E2E_V1 encrypted turn protocol.
(function (root) {
  "use strict";

  var subtle = root.crypto && root.crypto.subtle;

  var MODE = "ROOM_E2E_V1";
  var TURNS_PATH = "/v1/custom/turns";
  var GRANT_DOMAIN = "publicompute/room/grant/1";
  var HANDSHAKE_DOMAIN = "publicompute/room/handshake/1";
  var REQUEST_INFO = "publicompute/room/request/1";
  var RESPONSE_INFO = "publicompute/room/response/1";

  var KIND_REQUEST = 1, KIND_DELTA = 2, KIND_FINAL = 3, KIND_ERROR = 4;
  var HEADER_LEN = 13, TAG_LEN = 16;
  var MAX_REQUEST = 2 * 1024 * 1024;
  var MAX_RESPONSE_CONTENT = 16 * 1024;
  var MAX_TURN_CONTENT = 16 * 1024 * 1024;
  var MAX_RECORDS = 65536;
  var MAX_HANDSHAKE = 8 * 1024;
  var MAX_GRANT = 4096;
  var MAX_ID = 256;
  // Longest base64url response record plus the field name.
  var MAX_SSE_LINE = Math.ceil((HEADER_LEN + MAX_RESPONSE_CONTENT + TAG_LEN) * 4 / 3) + 16;

  var START_WINDOW_S = 30, TURN_WINDOW_S = 15 * 60, CLOCK_SKEW_S = 5;

  var ERROR_CODES = ["invalid_request", "context_too_long", "engine_error", "out_of_memory", "capacity_unavailable"];
  var ROLES = ["system", "developer", "user", "assistant"];

  // ---------------------------------------------------------------- errors

  // Messages are fixed strings: text coming from the server must never reach logs or the page through an error.
  function RoomError(code) {
    var e = new Error("private room: " + code);
    e.name = "RoomError";
    e.code = code;
    return e;
  }
  function check(cond, code) { if (!cond) throw RoomError(code); }
  function asRoomError(e, code) { return e && e.name === "RoomError" ? e : RoomError(code); }
  async function guard(promise, code) {
    try { return await promise; } catch (e) { throw asRoomError(e, code); }
  }

  // ---------------------------------------------------------------- bytes and text

  var encoder = new TextEncoder();
  // ignoreBOM keeps a leading BOM in the output, so it is rejected later instead of silently dropped.
  var decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  // With the u flag this class matches only unpaired surrogates, which have no UTF-8 form.
  var LONE_SURROGATE = /[\ud800-\udfff]/u;

  function utf8(s) { return encoder.encode(s); }
  function fromUtf8(bytes, code) {
    try { return decoder.decode(bytes); } catch (e) { throw RoomError(code); }
  }
  function concat() {
    var n = 0, i, at = 0;
    for (i = 0; i < arguments.length; i++) n += arguments[i].length;
    var out = new Uint8Array(n);
    for (i = 0; i < arguments.length; i++) { out.set(arguments[i], at); at += arguments[i].length; }
    return out;
  }
  function equal(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function toBase64Url(bytes) {
    var s = "";
    for (var i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  // Only the canonical unpadded form is accepted, so each value has exactly one spelling.
  function fromBase64Url(s, code) {
    check(typeof s === "string" && /^[A-Za-z0-9_-]*$/.test(s) && s.length % 4 !== 1, code);
    var bin = atob(s.replace(/-/g, "+").replace(/_/g, "/"));
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    check(toBase64Url(out) === s, code);
    return out;
  }
  function fixedBytes(value, length, code) {
    var b = value instanceof Uint8Array ? value.slice() : fromBase64Url(value, code);
    check(b.length === length, code);
    return b;
  }

  // ---------------------------------------------------------------- strict JSON

  // JSON.parse keeps the last of two equal keys, which would let two readers disagree on the same bytes.
  function parseJson(text, code) {
    var value;
    try { value = JSON.parse(text); } catch (e) { throw RoomError(code); }
    // The syntax is already known to be valid: only strings and nesting matter from here.
    var token = /"[^"\\]*(?:\\[\s\S][^"\\]*)*"|[{}\[\]]/g, colon = /\s*:/y, stack = [], m;
    while ((m = token.exec(text))) {
      var t = m[0];
      if (t === "{") stack.push(new Set());
      else if (t === "[") stack.push(null);
      else if (t === "}" || t === "]") stack.pop();
      else {
        var s = JSON.parse(t);
        check(!LONE_SURROGATE.test(s), code);
        colon.lastIndex = token.lastIndex;
        if (colon.test(text)) {
          var keys = stack[stack.length - 1];
          check(!keys.has(s), code);
          keys.add(s);
        }
      }
    }
    return value;
  }
  function isObject(v) { return v !== null && typeof v === "object" && !Array.isArray(v); }
  function exactKeys(v, names, code) {
    check(isObject(v) && Object.keys(v).length === names.length, code);
    names.forEach(function (n) { check(Object.prototype.hasOwnProperty.call(v, n), code); });
  }
  function isU32(n) { return Number.isInteger(n) && n >= 0 && n <= 0xffffffff; }

  // ---------------------------------------------------------------- grant

  function identifier(value) {
    check(typeof value === "string" && value.length > 0 && value.indexOf("\0") < 0 && !LONE_SURROGATE.test(value) &&
      utf8(value).length <= MAX_ID, "bad_destination");
    return value;
  }

  function decodeGrant(bytes) {
    var at = 0, view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    function take(n) {
      check(at + n <= bytes.length, "bad_grant");
      var out = bytes.slice(at, at + n);
      at += n;
      return out;
    }
    function u8() { return take(1)[0]; }
    function u16() { take(2); return view.getUint16(at - 2); }
    function u32() { take(4); return view.getUint32(at - 4); }
    function u64() { take(8); return view.getBigUint64(at - 8); }
    function seconds() {
      var v = u64();
      check(v <= BigInt(Number.MAX_SAFE_INTEGER), "bad_grant");
      return Number(v);
    }
    function text() {
      var n = u16();
      check(n > 0 && n <= MAX_ID, "bad_grant");
      var s = fromUtf8(take(n), "bad_grant");
      check(s.indexOf("\0") < 0, "bad_grant");
      return s;
    }
    function point() {
      var p = take(65);
      // Browsers may also import compressed points, which the format does not allow.
      check(p[0] === 4, "bad_grant");
      return p;
    }

    check(equal(take(GRANT_DOMAIN.length), utf8(GRANT_DOMAIN)), "bad_grant");
    var g = {};
    g.turnId = take(32);
    g.nonce = take(32);
    g.leaseId = text();
    g.roomId = text();
    g.chainId = text();
    g.assignEpoch = u64();
    g.nodeId = text();
    g.identityKey = point();
    g.modelId = text();
    g.quantization = text();
    g.weightsSha256 = take(32);
    g.clientKey = point();
    g.seatClass = u8();
    g.ctxPerSlot = u32();
    g.maxOutput = u32();
    g.issuedAt = seconds();
    g.startBefore = seconds();
    g.endBefore = seconds();
    check(at === bytes.length, "bad_grant");
    check(g.seatClass >= 1 && g.seatClass <= 3 && g.ctxPerSlot > 0 && g.maxOutput > 0, "bad_grant");
    return g;
  }

  function checkWindow(g) {
    var now = Date.now() / 1000;
    check(g.startBefore > g.issuedAt && g.startBefore <= g.issuedAt + START_WINDOW_S &&
      g.startBefore <= g.endBefore && g.endBefore <= g.issuedAt + TURN_WINDOW_S, "bad_grant");
    check(g.issuedAt <= now + CLOCK_SKEW_S && now < g.startBefore, "expired");
  }

  // A second, monotonic deadline: moving the system clock back must not extend a grant.
  function deadline(unixSeconds) {
    var wall = unixSeconds * 1000;
    var mono = performance.now() + (wall - Date.now());
    return function () { check(Date.now() < wall && performance.now() < mono, "expired"); };
  }

  // ---------------------------------------------------------------- key schedule and records

  async function handshakeHash(grant, signature, headKey) {
    return new Uint8Array(await subtle.digest("SHA-256", concat(utf8(HANDSHAKE_DOMAIN), grant, signature, headKey)));
  }

  async function deriveTraffic(privateKey, headPublic, transcript) {
    var z = new Uint8Array(await subtle.deriveBits({ name: "ECDH", public: headPublic }, privateKey, 256));
    var ikm;
    try { ikm = await subtle.importKey("raw", z, "HKDF", false, ["deriveKey"]); } finally { z.fill(0); }
    function expand(info, usage) {
      return subtle.deriveKey({ name: "HKDF", hash: "SHA-256", salt: transcript, info: utf8(info) }, ikm,
        { name: "AES-GCM", length: 256 }, false, [usage]);
    }
    return { request: await expand(REQUEST_INFO, "encrypt"), response: await expand(RESPONSE_INFO, "decrypt") };
  }

  function recordHeader(kind, seq, length) {
    var h = new Uint8Array(HEADER_LEN), v = new DataView(h.buffer);
    v.setUint8(0, kind);
    v.setBigUint64(1, BigInt(seq));
    v.setUint32(9, length);
    return h;
  }
  function gcmParams(transcript, header) {
    var iv = new Uint8Array(12);
    iv.set(header.subarray(1, 9), 4);
    return { name: "AES-GCM", iv: iv, additionalData: concat(transcript, header), tagLength: TAG_LEN * 8 };
  }

  // ---------------------------------------------------------------- request

  function buildRequest(request) {
    var code = "bad_request";
    var allowed = ["messages", "temperature", "top_p", "top_k", "max_tokens", "stop"];
    // Unknown fields are refused so that page state is never uploaded by accident.
    check(isObject(request) && Object.keys(request).every(function (k) { return allowed.indexOf(k) >= 0; }), code);
    function text(s) { check(typeof s === "string" && !LONE_SURROGATE.test(s), code); return s; }
    var messages = request.messages;
    check(Array.isArray(messages) && messages.length >= 1 && messages.length <= 1000, code);
    var out = {
      messages: Array.from(messages, function (m) {
        exactKeys(m, ["role", "content"], code);
        check(ROLES.indexOf(m.role) >= 0, code);
        return { role: m.role, content: text(m.content) };
      })
    };
    var v = request.temperature;
    if (v !== undefined) { check(typeof v === "number" && v >= 0 && v <= 2, code); out.temperature = v; }
    v = request.top_p;
    if (v !== undefined) { check(typeof v === "number" && v > 0 && v <= 1, code); out.top_p = v; }
    v = request.top_k;
    if (v !== undefined) { check(Number.isInteger(v) && v >= 0 && v <= 1000, code); out.top_k = v; }
    v = request.max_tokens;
    if (v !== undefined) { check(isU32(v) && v >= 1, code); out.max_tokens = v; }
    v = request.stop;
    if (v !== undefined) {
      check(Array.isArray(v) && v.length <= 4, code);
      out.stop = Array.from(v, function (s) {
        var n = utf8(text(s)).length;
        check(n >= 1 && n <= 64, code);
        return s;
      });
    }
    var bytes = utf8(JSON.stringify(out));
    check(bytes.length <= MAX_REQUEST, "request_too_large");
    return bytes;
  }

  // ---------------------------------------------------------------- response

  function parseResponse(kind, bytes) {
    var code = "bad_record";
    var text = fromUtf8(bytes, code);
    var v = parseJson(text, code);
    if (kind === KIND_DELTA) {
      exactKeys(v, ["text"], code);
      check(typeof v.text === "string", code);
      return Object.freeze({ type: "delta", text: v.text });
    }
    if (kind === KIND_FINAL) {
      exactKeys(v, ["finish_reason", "usage"], code);
      check(v.finish_reason === "stop" || v.finish_reason === "length", code);
      var names = ["prompt_tokens", "completion_tokens", "cached_tokens"];
      exactKeys(v.usage, names, code);
      names.forEach(function (n) { check(isU32(v.usage[n]), code); });
      // JSON.parse turns 1.0, 1e0 and -0 into integers, which the Rust reader refuses.
      // Once strings are removed, only the three counts can still hold these characters.
      check(!/[-+.eE]/.test(text.replace(/"[^"\\]*(?:\\[\s\S][^"\\]*)*"/g, "")), code);
      return Object.freeze({ type: "final", finishReason: v.finish_reason, usage: Object.freeze(v.usage) });
    }
    exactKeys(v, ["code"], code);
    check(ERROR_CODES.indexOf(v.code) >= 0, code);
    return Object.freeze({ type: "error", code: v.code });
  }

  // Strict SSE reader: anything but room.record events and comments ends the turn as a failure.
  function sseReader(session, onDelta) {
    var line = [], event = null, data = null, queue = Promise.resolve();

    function serial(task) {
      var run = queue.then(async function () {
        session.alive();
        try { return await task(); } catch (e) { throw session.fail(asRoomError(e, "bad_stream")); }
      });
      queue = run.catch(function () {});
      return run;
    }

    async function takeLine() {
      if (line.length && line[line.length - 1] === 13) line.pop();
      check(line.every(function (b) { return b >= 0x20 && b <= 0x7e; }), "bad_stream");
      var s = String.fromCharCode.apply(null, line);
      line = [];
      if (s === "") {
        if (event === null && data === null) return;
        check(event === "room.record" && data !== null, "bad_stream");
        var record = fromBase64Url(data, "bad_stream");
        event = data = null;
        var out = await session.openRecord(record);
        session.alive();
        if (out.type === "delta") onDelta(out.text);
        return;
      }
      if (s.charAt(0) === ":") return;
      var i = s.indexOf(":");
      check(i > 0, "bad_stream");
      var field = s.slice(0, i), value = s.slice(i + 1);
      if (value.charAt(0) === " ") value = value.slice(1);
      if (field === "event" && event === null) event = value;
      else if (field === "data" && data === null) data = value;
      else throw RoomError("bad_stream");
    }

    return Object.freeze({
      push: function (chunk) {
        // Copied now because the caller may reuse the buffer while earlier chunks are still being decrypted.
        var copy = chunk instanceof Uint8Array ? chunk.slice() : null;
        return serial(async function () {
          check(copy, "bad_stream");
          for (var i = 0; i < copy.length; i++) {
            if (copy[i] === 10) await takeLine();
            else {
              check(line.length < MAX_SSE_LINE, "bad_stream");
              line.push(copy[i]);
            }
          }
        });
      },
      // Call only on a clean end of body. A transport error must call destroy() on the session instead.
      end: function () {
        return serial(function () {
          check(line.length === 0 && event === null && data === null, "truncated");
          return session.finish();
        });
      }
    });
  }

  // ---------------------------------------------------------------- session

  function createSession(turn, keys, transcript, grant) {
    var requestKey = keys.request, responseKey = keys.response;
    var sent = false, failure = null, terminal = null, nextSeq = 0, total = 0, streamTaken = false;
    var queue = Promise.resolve();
    var beforeStart = deadline(grant.startBefore), beforeEnd = deadline(grant.endBefore);

    function drop() { requestKey = responseKey = null; }
    function fail(error) {
      if (!failure) failure = error;
      drop();
      return failure;
    }
    function alive() { if (failure) throw failure; }
    function serial(task) {
      var run = queue.then(async function () {
        alive();
        try { return await task(); } catch (e) { throw fail(asRoomError(e, "crypto")); }
      });
      queue = run.catch(function () {});
      return run;
    }

    // Single use: the request key encrypts one record with one nonce, even if the upload fails.
    async function seal(request) {
      alive();
      check(!sent, "state");
      var plain = buildRequest(request);
      try {
        beforeStart();
        sent = true;
        var header = recordHeader(KIND_REQUEST, 0, plain.length), key = requestKey;
        requestKey = null;
        var sealed = new Uint8Array(await subtle.encrypt(gcmParams(transcript, header), key, plain));
        alive();
        beforeStart();
        return turn.call("POST", "/" + turn.id + "/stream", "application/octet-stream", concat(header, sealed));
      } catch (e) {
        throw fail(asRoomError(e, "crypto"));
      } finally {
        plain.fill(0);
      }
    }

    function openRecord(record) {
      var copy = new Uint8Array(record);
      return serial(async function () {
        check(sent && !terminal, "state");
        beforeEnd();
        check(copy.length >= HEADER_LEN + TAG_LEN, "bad_record");
        var header = copy.subarray(0, HEADER_LEN), view = new DataView(copy.buffer, 0, HEADER_LEN);
        var kind = view.getUint8(0), length = view.getUint32(9);
        check(kind === KIND_DELTA || kind === KIND_FINAL || kind === KIND_ERROR, "bad_record");
        check(view.getBigUint64(1) === BigInt(nextSeq), "bad_record");
        check(length === copy.length - HEADER_LEN - TAG_LEN && length <= MAX_RESPONSE_CONTENT, "bad_record");
        // The last allowed record is reserved for the terminal one.
        check(nextSeq < MAX_RECORDS - 1 || (nextSeq === MAX_RECORDS - 1 && kind !== KIND_DELTA), "bad_record");
        check(total + length <= MAX_TURN_CONTENT, "bad_record");
        var plain;
        try {
          plain = new Uint8Array(await subtle.decrypt(gcmParams(transcript, header), responseKey, copy.subarray(HEADER_LEN)));
        } catch (e) {
          throw RoomError("bad_tag");
        }
        var out;
        try {
          alive();
          beforeEnd();
          out = parseResponse(kind, plain);
        } finally {
          plain.fill(0);
        }
        nextSeq++;
        total += length;
        if (out.type !== "delta") { terminal = out; drop(); }
        return out;
      });
    }

    // The only place that reports how a turn ended: a terminal record alone is not success.
    function finish() {
      return serial(function () {
        check(terminal, "truncated");
        return terminal;
      });
    }

    var session = Object.freeze({
      turnId: turn.id,
      grant: Object.freeze({
        leaseId: grant.leaseId, chainId: grant.chainId, nodeId: grant.nodeId, assignEpoch: grant.assignEpoch,
        seatClass: grant.seatClass, ctxPerSlot: grant.ctxPerSlot, maxOutput: grant.maxOutput,
        startBefore: grant.startBefore, endBefore: grant.endBefore
      }),
      seal: seal,
      openRecord: openRecord,
      finish: finish,
      stream: function (onDelta) {
        check(!streamTaken && typeof onDelta === "function", "state");
        streamTaken = true;
        return sseReader({ alive: alive, fail: fail, openRecord: openRecord, finish: finish }, onDelta);
      },
      destroy: function () { fail(RoomError("aborted")); }
    });
    return session;
  }

  // ---------------------------------------------------------------- pins and turns

  var pins = new WeakMap();

  function isLoopbackOrigin(origin) {
    try {
      var u = new URL(origin);
      return u.origin === origin && (u.protocol === "http:" || u.protocol === "https:") &&
        (u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname === "[::1]");
    } catch (e) { return false; }
  }

  var PRODUCTION_ORIGIN = "https://api.publicompute.com:8444";
  var PRODUCTION_KEY = "677tobqICGUCPtJIV-1RFajz-Yp6K3Ty2XkvMalrJSA";

  function productionPin(apiOrigin) {
    if (apiOrigin !== PRODUCTION_ORIGIN) return null;
    var page = root.location && root.location.origin;
    var pin = Object.freeze({ apiOrigin: PRODUCTION_ORIGIN });
    pins.set(pin, {
      apiOrigin: PRODUCTION_ORIGIN,
      publicKey: fixedBytes(PRODUCTION_KEY, 32, "bad_pin"),
      credentials: page === PRODUCTION_ORIGIN ? "same-origin" : "include"
    });
    return pin;
  }

  // Coordinator Ed25519 key for a local loopback coordinator or local proxy (e.g. read from the loopback
  // /ui/config.json served by the local node process, or entered by a developer during testing).
  // Refused unless both the page and options.apiOrigin are loopback origins.
  function devPin(options) {
    var page = root.location && root.location.origin;
    check(options && isLoopbackOrigin(page) && isLoopbackOrigin(options.apiOrigin), "bad_pin");
    var pin = Object.freeze({ apiOrigin: options.apiOrigin });
    pins.set(pin, {
      apiOrigin: options.apiOrigin,
      publicKey: fixedBytes(options.publicKey, 32, "bad_pin"),
      credentials: options.apiOrigin === page ? "same-origin" : "include"
    });
    return pin;
  }

  async function supported() {
    try {
      var ecdh = await subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, false, ["deriveBits"]);
      await subtle.generateKey({ name: "Ed25519" }, false, ["sign", "verify"]);
      await deriveTraffic(ecdh.privateKey, ecdh.publicKey, new Uint8Array(32));
      return true;
    } catch (e) { return false; }
  }

  // Bounded read of the first response: the size limit has to apply before the body is in memory.
  async function readHandshake(response) {
    check(response.body, "bad_response");
    var reader = response.body.getReader(), parts = [], size = 0;
    for (;;) {
      var step = await reader.read();
      if (step.done) return concat.apply(null, parts);
      size += step.value.length;
      if (size > MAX_HANDSHAKE) {
        reader.cancel().catch(function () {});
        throw RoomError("bad_response");
      }
      parts.push(step.value);
    }
  }

  // destination: {roomId, modelId, quantization, weightsSha256}, as chosen locally before any text is serialized.
  async function prepareTurn(pin, destination) {
    var trust = pins.get(pin);
    check(trust, "no_pin");
    check(subtle, "unsupported");
    check(isObject(destination), "bad_destination");
    var roomId = identifier(destination.roomId), modelId = identifier(destination.modelId);
    var quantization = identifier(destination.quantization);
    var weights = fixedBytes(destination.weightsSha256, 32, "bad_destination");

    var rootKey = await guard(subtle.importKey("raw", trust.publicKey, { name: "Ed25519" }, false, ["verify"]), "unsupported");
    var pair = await guard(subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, false, ["deriveBits"]), "unsupported");
    var clientKey = new Uint8Array(await guard(subtle.exportKey("raw", pair.publicKey), "unsupported"));
    var turnId = root.crypto.getRandomValues(new Uint8Array(32));
    var privateKey = pair.privateKey, used = false, aborted = false, session = null;
    pair = null;

    var turn = {
      id: toBase64Url(turnId),
      // A fresh object each time, so the caller can add an abort signal. There are no retries and no redirects.
      call: function (method, path, contentType, body) {
        var options = {
          method: method, redirect: "error", cache: "no-store", referrerPolicy: "no-referrer",
          credentials: trust.credentials
        };
        if (contentType) options.headers = { "Content-Type": contentType };
        if (body !== undefined) options.body = body;
        return { url: trust.apiOrigin + TURNS_PATH + path, options: options };
      }
    };

    var initBody = JSON.stringify({
      mode: MODE, room_id: roomId, model_id: modelId, quantization: quantization,
      weights_sha256: toBase64Url(weights), turn_id: turn.id, client_key: toBase64Url(clientKey)
    });
    check(utf8(initBody).length <= MAX_HANDSHAKE, "bad_destination");

    async function verify(body, key) {
      var code = "bad_response";
      var bytes = typeof body === "string" ? utf8(body) : body;
      check(bytes instanceof Uint8Array && bytes.length <= MAX_HANDSHAKE, code);
      var reply = parseJson(fromUtf8(bytes, code), code);
      exactKeys(reply, ["grant", "signature", "head_key", "head_signature"], code);
      var grantBytes = fromBase64Url(reply.grant, code);
      check(grantBytes.length <= MAX_GRANT, code);
      var signature = fixedBytes(reply.signature, 64, code);
      var headKey = fixedBytes(reply.head_key, 65, code);
      var headSignature = fixedBytes(reply.head_signature, 64, code);

      // The coordinator signature is checked before any byte of the grant is interpreted.
      check(await guard(subtle.verify({ name: "Ed25519" }, rootKey, signature, grantBytes), "bad_signature"), "bad_signature");
      var g = decodeGrant(grantBytes);
      check(equal(g.turnId, turnId) && equal(g.clientKey, clientKey) && g.roomId === roomId && g.modelId === modelId &&
        g.quantization === quantization && equal(g.weightsSha256, weights), "grant_mismatch");
      checkWindow(g);
      // The head key must be fresh: neither our own point nor the long lived identity.
      check(!equal(headKey, clientKey) && !equal(headKey, g.identityKey), "bad_head_key");

      var identity = await guard(subtle.importKey("raw", g.identityKey, { name: "ECDSA", namedCurve: "P-256" }, false, ["verify"]), "bad_grant");
      check(headKey[0] === 4, "bad_head_key");
      var headPublic = await guard(subtle.importKey("raw", headKey, { name: "ECDH", namedCurve: "P-256" }, false, []), "bad_head_key");
      var transcript = await handshakeHash(grantBytes, signature, headKey);
      // Both s forms are valid; nothing here identifies a turn by its signature bytes.
      check(await guard(subtle.verify({ name: "ECDSA", hash: "SHA-256" }, identity, headSignature, transcript), "bad_head_signature"),
        "bad_head_signature");

      var keys = await guard(deriveTraffic(key, headPublic, transcript), "crypto");
      checkWindow(g);
      return createSession(turn, keys, transcript, g);
    }

    return Object.freeze({
      turnId: turn.id,
      init: Object.freeze(turn.call("POST", "", "application/json", initBody)),
      // body: the bytes or text of the first response.
      accept: async function (body) {
        check(!aborted, "aborted");
        check(!used, "state");
        used = true;
        var key = privateKey;
        privateKey = null;
        var result = await guard(verify(body, key), "bad_response");
        if (aborted) {
          result.destroy();
          throw RoomError("aborted");
        }
        session = result;
        return session;
      },
      // Forgets every secret and describes the DELETE to send on its own connection.
      cancel: function () {
        aborted = true;
        privateKey = null;
        if (session) session.destroy();
        var c = turn.call("DELETE", "/" + turn.id);
        c.options.keepalive = true;
        c.options.signal = AbortSignal.timeout(2000);
        return c;
      }
    });
  }

  var api = Object.freeze({
    MODE: MODE,
    supported: supported,
    productionPin: productionPin,
    devPin: devPin,
    prepareTurn: prepareTurn,
    readHandshake: readHandshake,
    // For interoperability vectors and tests only: these do not enforce single use of keys or nonces.
    internals: Object.freeze({
      decodeGrant: decodeGrant, handshakeHash: handshakeHash, deriveTraffic: deriveTraffic,
      recordHeader: recordHeader, gcmParams: gcmParams, parseJson: parseJson, isLoopbackOrigin: isLoopbackOrigin
    })
  });
  root.PCRoom = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
