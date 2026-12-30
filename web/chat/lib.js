// PubliCompute chat — pure helpers (no DOM): Markdown renderer and ROOM_E2E_V1 destinations.
// Model output is ALWAYS escaped: the renderer only emits HTML from a fixed allowlist of tags.
(function (root) {
  "use strict";

  // ---- Minimal Markdown
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function formatInline(text) { // input is already escaped and contains no inline code
    var saved = [];
    function hold(html) { saved.push(html); return "\u0001" + (saved.length - 1) + "\u0001"; }
    // links [text](https://...): http/https only; quotes are already escaped
    text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, function (_, t, url) {
      return hold('<a href="' + url + '" target="_blank" rel="noopener noreferrer nofollow">' + formatInline(t) + "</a>");
    });
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^\w])__([^_\n]+)__(?=[^\w]|$)/g, "$1<strong>$2</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*\n]*)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/(^|[^\w])_([^_\s][^_\n]*)_(?=[^\w]|$)/g, "$1<em>$2</em>");
    return text.replace(/\u0001(\d+)\u0001/g, function (_, n) { return saved[+n]; });
  }
  function inline(raw) {
    var out = "", last = 0, m, re = /`([^`\n]+)`/g;
    raw = raw.replace(/[\u0001]/g, "");
    while ((m = re.exec(raw))) {
      out += formatInline(esc(raw.slice(last, m.index))) + "<code>" + esc(m[1]) + "</code>";
      last = m.index + m[0].length;
    }
    return out + formatInline(esc(raw.slice(last)));
  }
  function renderMarkdown(src) {
    var lines = String(src).replace(/\r\n?/g, "\n").split("\n"), out = [], i = 0, m;
    function blank(r) { return /^\s*$/.test(r); }
    function blockStart(r) {
      return /^\s*```/.test(r) || /^#{1,4}\s/.test(r) || /^\s*[-*+]\s+/.test(r) || /^\s*\d+[.)]\s+/.test(r) ||
        /^>/.test(r) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(r);
    }
    while (i < lines.length) {
      var r = lines[i];
      if (blank(r)) { i++; continue; }
      if ((m = /^\s*```\s*([\w+#.-]*)/.exec(r))) { // fenced code block (also unclosed while streaming)
        var code = []; i++;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
        i++;
        out.push('<pre' + (m[1] ? ' data-lang="' + esc(m[1]) + '"' : "") + "><code>" + esc(code.join("\n")) + "</code></pre>");
      } else if ((m = /^(#{1,4})\s+(.*)$/.exec(r))) {
        var h = m[1].length + 2; out.push("<h" + h + ">" + inline(m[2]) + "</h" + h + ">"); i++;
      } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(r)) { out.push("<hr>"); i++;
      } else if (/^\s*[-*+]\s+/.test(r)) {
        var li = [];
        while (i < lines.length && (m = /^\s*[-*+]\s+(.*)$/.exec(lines[i]))) { li.push("<li>" + inline(m[1]) + "</li>"); i++; }
        out.push("<ul>" + li.join("") + "</ul>");
      } else if (/^\s*\d+[.)]\s+/.test(r)) {
        var lo = [];
        while (i < lines.length && (m = /^\s*\d+[.)]\s+(.*)$/.exec(lines[i]))) { lo.push("<li>" + inline(m[1]) + "</li>"); i++; }
        out.push("<ol>" + lo.join("") + "</ol>");
      } else if (/^>/.test(r)) {
        var q = [];
        while (i < lines.length && /^>/.test(lines[i])) { q.push(inline(lines[i].replace(/^>\s?/, ""))); i++; }
        out.push("<blockquote>" + q.join("<br>") + "</blockquote>");
      } else {
        var p = [];
        while (i < lines.length && !blank(lines[i]) && (p.length === 0 || !blockStart(lines[i]))) p.push(inline(lines[i++]));
        out.push("<p>" + p.join("<br>") + "</p>");
      }
    }
    return out.join("");
  }

  // ---- Room destinations (ROOM_E2E_V1 only)
  // Each conversation is bound to one node identity, room, model, quantization and exact weights digest.
  var ROOM_MODE = "ROOM_E2E_V1";
  var ROOM_STATES = ["PRIVACY_UNAVAILABLE", "PREPARING", "READY", "ACTIVE", "DEGRADED"];
  var DEST_FIELDS = ["account", "mode", "room_id", "model_id", "quantization", "weights_sha256"];

  function filled(v) { return typeof v === "string" && v.length > 0; }
  function usable(state) { return state === "READY" || state === "ACTIVE"; }

  // Interprets GET /v1/custom. 404 or room:null explicitly means this node is not in any room.
  function roomMembership(status, body) {
    var code = body && body.error && body.error.code;
    if (status === 200 && body && Object.prototype.hasOwnProperty.call(body, "room")) {
      var room = body.room, model = room && room.model;
      if (room === null) return { state: "none" };
      if (room && filled(room.id) && model && filled(model.id) && filled(model.quantization)) {
        return { state: "member", room: room };
      }
    }
    if (status === 404) return { state: "none" };
    if (status === 403 && code === "model_blocked") return { state: "blocked" };
    return { state: "error" };
  }

  function destination(account, roomId, modelId, quantization, weights) {
    return {
      account: account, mode: ROOM_MODE, room_id: roomId,
      model_id: modelId, quantization: quantization, weights_sha256: weights
    };
  }

  function validDest(d) {
    if (!d || !DEST_FIELDS.every(function (f) { return typeof d[f] === "string"; })) return false;
    return filled(d.account) && d.mode === ROOM_MODE && filled(d.room_id) &&
      filled(d.model_id) && filled(d.quantization) && filled(d.weights_sha256);
  }

  function sameDest(a, b) {
    return validDest(a) && validDest(b) && DEST_FIELDS.every(function (f) { return a[f] === b[f]; });
  }

  function destKey(d) {
    return validDest(d) ? "room:" + d.room_id + ":" + d.model_id : "";
  }

  // Cross-checks GET /v1/models against GET /v1/custom for the given local node_id (account).
  // Returns { account, room: { dest, name, ready } | null, problem: null | "blocked" | "catalog" }.
  function readCatalog(account, list, membership) {
    var out = { account: account, room: null, problem: null };
    function broken() { out.problem = "catalog"; out.room = null; return out; }
    if (!filled(account) || !Array.isArray(list) || !list.every(function (m) { return m && filled(m.id); })) {
      return broken();
    }

    var rooms = list.filter(function (m) {
      return (m.room_id !== undefined && m.room_id !== null) || m.mode === ROOM_MODE;
    });
    if (rooms.length > 1 || !membership || membership.state === "error") return broken();
    if (membership.state === "none") return rooms.length ? broken() : out;
    if (membership.state === "blocked" || !rooms.length) { out.problem = "blocked"; return out; }

    var entry = rooms[0], room = membership.room, availability = entry.availability || {};
    if (entry.room_id !== room.id || entry.id !== room.model.id || entry.mode !== ROOM_MODE ||
      entry.quantization !== room.model.quantization || ROOM_STATES.indexOf(availability[ROOM_MODE]) < 0 ||
      usable(availability.OPEN) || availability.OPEN === "DEGRADED" ||
      !/^[A-Za-z0-9_-]{43}$/.test(entry.weights_sha256 || "")) return broken();

    out.room = {
      dest: destination(account, room.id, entry.id, entry.quantization, entry.weights_sha256),
      name: entry.name || room.model.display_name || entry.id,
      ready: usable(availability[ROOM_MODE])
    };
    return out;
  }

  // Returns the catalog room entry matching dest exactly, or null.
  function findDestination(catalog, dest) {
    if (!catalog || catalog.problem === "catalog" || !catalog.room || !dest) return null;
    return sameDest(catalog.room.dest, dest) ? catalog.room : null;
  }

  // ---- Conversations
  // Only the node identity that created a conversation may list or continue it.
  function belongsTo(conv, account) {
    return !!conv && validDest(conv.dest) && conv.dest.account === account;
  }

  // Turns sent with the next encrypted request. Only answers that ended with an authentic
  // final record (ok === true) are repeated in context.
  function historyFor(msgs, answerOf) {
    return msgs.filter(function (m) {
      return !m.err && (m.role === "user" || m.ok === true);
    }).map(function (m) {
      return { role: m.role, content: m.role === "assistant" ? answerOf(m) : m.content };
    });
  }

  // Multi-tab merge: only messages changed by this tab are applied by id; the stored destination wins.
  function mergeConversation(stored, mine, changed, removed) {
    var msgs = (stored.msgs || []).filter(function (m) { return !removed || removed.indexOf(m.mid) < 0; });
    changed.forEach(function (m) {
      for (var i = 0; i < msgs.length; i++) if (msgs[i].mid === m.mid) { msgs[i] = m; return; }
      msgs.push(m);
    });
    return {
      id: stored.id, title: stored.title || mine.title, dest: stored.dest,
      msgs: msgs, ts: Math.max(stored.ts || 0, mine.ts || 0), saved: true
    };
  }

  var api = {
    renderMarkdown: renderMarkdown, escapeHtml: esc,
    ROOM_MODE: ROOM_MODE, roomMembership: roomMembership, readCatalog: readCatalog,
    findDestination: findDestination, validDest: validDest, sameDest: sameDest, destKey: destKey,
    belongsTo: belongsTo, historyFor: historyFor, mergeConversation: mergeConversation
  };
  root.PCLib = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
