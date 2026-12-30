// PubliCompute local chat UI — zero-account ROOM_E2E_V1 client served on loopback.
// Conversations stay strictly in browser localStorage, bound to the local node_id from /ui/config.json.
(function () {
  "use strict";
  var L = window.PCLib, R = window.PCRoom;

  // ---------------------------------------------------------------- UI strings
  var EN = {
    "p.none": "Private room: the route of an answer is not shown. After a reply you will see its speed here.",
    "p.private": "Private room answer, encrypted end to end. The route is not shown; speed is measured in your browser.",
    "p.ttft": "to first word", "p.tps": "tokens/s",
    "empty.sub": "Private room: messages are end-to-end encrypted and the route of an answer is not shown.",
    "who.user": "You", "who.assistant": "PubliCompute",
    "again": "Regenerate", "copy": "Copy", "copied": "Copied", "del": "Delete",
    "stopped": "(stopped)", "think.live": "Thinking…", "think.done": "Reasoning",
    "trunc": "(answer cut: token limit reached)",
    "title.new": "New chat", "model.waiting": "waiting for cards",
    "menu.room": "Private room (end-to-end encrypted)",
    "menu.private": "private", "menu.unavailable": "unavailable", "menu.none": "No active room",
    "dest.room": "Private room (E2E encrypted): our server cannot read messages; the GPUs at both ends of the Chain can.",
    "dest.noroom": "Join or create a chain with publicompute to start chatting here.",
    "dest.gone": "The destination of this chat changed or is unavailable. Start a new chat.",
    "dest.blocked": "Your private room is unavailable: its model cannot be used.",
    "dest.connecting": "Connecting to local node…",
    "dest.catalog": "Could not check your private room. Nothing is sent until the check succeeds.",
    "dest.nocrypto": "Private room: sending is off, this browser lacks the required encryption.",
    "dest.nopin": "Private room: sending is off, this site has no trusted coordinator key.",
    "err.check": "Could not verify the destination of this chat. Nothing was sent.",
    "err.room.reserve": "Could not reserve a private turn. No message text was sent.",
    "err.room.offer": "Could not authenticate the private turn. No message text was sent.",
    "err.room.access": "Access to this room changed.",
    "err.room.model": "The room model is unavailable.",
    "err.room.notready": "The room Chain is not ready yet. Try again in a moment.",
    "err.room.full": "No room seat is available. Try again in a moment.",
    "err.room.busy": "Wait for an active answer to finish.",
    "err.room.failed": "The private turn was rejected.",
    "err.room.cut": "The private answer was interrupted.",
    "err.room.expired": "The private turn expired.",
    "err.room.large": "This conversation is too large. Start a new chat.",
    "err.room.context": "The conversation is too long for the room model.",
    "err.room.invalid": "The Chain rejected the request.",
    "err.room.engine": "The room model could not finish the answer.",
    "err.room.memory": "The room Chain ran out of memory.",
    "tag.private": "E2E", "chip.private": "E2E encrypted"
  };
  function t(k) { return EN[k] || k; }

  // ---------------------------------------------------------------- utilities
  var $ = function (id) { return document.getElementById(id); };
  function saveItem(k, v) { try { localStorage.setItem(k, v); return true; } catch (e) { return false; } }
  function readItem(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function apiFetch(path, opts) {
    opts = opts || {};
    opts.credentials = "same-origin";
    return fetch(path, opts);
  }
  function newId() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }
  function fmtSeconds(ms) { return (ms / 1000).toLocaleString("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " s"; }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function noop() {}

  // ---------------------------------------------------------------- state and localStorage
  var emptyNode = $("empty"), convs = [], cur = null, activeJob = null, selectedMsg = null;
  var catalog = null, nodeId = null, localPin = null, cryptoOk = false, loading = true;
  var STORAGE_KEY = "pc-chat-v1", PIN_KEY = "pc-room-dev-pin";

  // Writes that failed (e.g. quota full) are layered over localStorage so turns are not lost in memory.
  var pendingWrites = new Map();
  function readSaved() {
    try {
      var list = JSON.parse(readItem(STORAGE_KEY) || "[]");
      if (!Array.isArray(list)) return [];
      list = list.filter(function (c) { return c && typeof c.id === "string" && Array.isArray(c.msgs) && L.validDest(c.dest); });
      list.forEach(function (c) { c.saved = true; });
      return list;
    } catch (e) { return []; }
  }
  function readConvs() {
    var list = readSaved();
    pendingWrites.forEach(function (p, id) {
      var old = findById(list, id);
      if (old) list[list.indexOf(old)] = L.mergeConversation(old, p.conv, p.changed, p.removed);
      else if (!p.conv.saved) list.push(p.conv);
      else pendingWrites.delete(id); // deleted in another tab
    });
    return list.sort(function (a, b) { return b.ts - a.ts; });
  }
  function writeConvs(list) {
    list.sort(function (a, b) { return b.ts - a.ts; });
    if (!saveItem(STORAGE_KEY, JSON.stringify(list.slice(0, 50)))) return false;
    pendingWrites.clear();
    list.forEach(function (c) { c.saved = true; });
    return true;
  }
  function findById(list, id) { return list.filter(function (c) { return c.id === id; })[0] || null; }
  function rememberPending(conv, changed, removed) {
    var p = pendingWrites.get(conv.id) || { changed: [], removed: [] };
    var touched = changed.map(function (m) { return m.mid; }).concat(removed);
    pendingWrites.set(conv.id, {
      conv: conv, removed: p.removed.concat(removed),
      changed: p.changed.filter(function (m) { return touched.indexOf(m.mid) < 0; }).concat(changed)
    });
  }
  function persist(conv, changed, removed) {
    var list = readConvs(), old = findById(list, conv.id);
    if (!old && conv.saved) return; // stays deleted if another tab removed it
    if (old) {
      var merged = L.mergeConversation(old, conv, changed, removed);
      conv.msgs = merged.msgs; conv.title = merged.title; conv.dest = merged.dest;
      list[list.indexOf(old)] = conv;
    } else list.push(conv);
    if (!writeConvs(list)) rememberPending(conv, changed, removed || []);
    convs = list.slice(0, 50);
    if (cur && cur.id === conv.id) cur = conv;
  }

  // ---------------------------------------------------------------- room discovery and pinning
  function roomOption() { return catalog && catalog.room ? catalog.room : null; }
  function selectedOption() {
    var v = $("model").value, r = roomOption();
    return r && L.destKey(r.dest) === v ? r : null;
  }
  // Reads the coordinator Ed25519 key from the loopback /ui/config.json response, with an optional
  // localStorage fallback for local development harnesses when coordinator_pubkey is null.
  function roomPin() {
    if (!R) return null;
    try {
      var origin = location.origin;
      var prod = R.productionPin(origin);
      if (prod) return prod;
      var key = localPin || readItem(PIN_KEY);
      if (!key) return null;
      return R.devPin({ apiOrigin: origin, publicKey: key.trim() });
    } catch (e) { return null; }
  }
  // Returns the i18n key describing why sending is disabled, or null when ready to send.
  function blockReason(conv) {
    if (loading) return "dest.connecting";
    if (!catalog) return "dest.catalog";
    var opt = selectedOption(), dest = conv ? conv.dest : opt && opt.dest;
    if (!dest) {
      if (catalog.problem === "catalog") return "dest.catalog";
      if (catalog.problem === "blocked") return "dest.blocked";
      if (!catalog.room) return "dest.noroom";
      return "dest.gone";
    }
    if (!L.findDestination(catalog, dest)) {
      if (catalog.problem === "catalog") return "dest.catalog";
      if (catalog.problem === "blocked") return "dest.blocked";
      return conv ? "dest.gone" : "dest.noroom";
    }
    if (!cryptoOk) return "dest.nocrypto";
    if (!roomPin()) return "dest.nopin";
    return null;
  }

  // Loads local node identity, coordinator pubkey, model catalog and current room membership.
  async function discover(signal) {
    function get(path) { return apiFetch(path, { cache: "no-store", redirect: "error", signal: signal }); }
    var cfgRes = await get("/ui/config.json");
    if (!cfgRes.ok) throw new Error("config");
    var cfg = await cfgRes.json();
    var id = cfg && cfg.node_id;
    if (typeof id !== "string" || !id) throw new Error("config");
    var pin = typeof cfg.coordinator_pubkey === "string" && cfg.coordinator_pubkey.trim()
      ? cfg.coordinator_pubkey.trim() : null;

    var replies = await Promise.all([
      get("/ui/models"),
      get("/v1/custom").catch(function () { return null; })
    ]);
    var modelsRes = replies[0], customRes = replies[1];
    if (!modelsRes.ok) throw new Error("models");
    var membership = { state: "error" };
    if (customRes) {
      var customBody = await customRes.json().catch(function () { return null; });
      membership = L.roomMembership(customRes.status, customBody);
    }
    var modelList = (await modelsRes.json()).data;
    return { catalog: L.readCatalog(id, modelList, membership), pin: pin };
  }

  function resetContext() {
    if (activeJob) activeJob.abort();
    cur = null; selectedMsg = null; catalog = null; nodeId = null; localPin = null;
    setBanner(""); $("input").value = ""; $("model").textContent = "";
    renderAll(); closeDrawers();
  }
  function applyDiscovery(info) {
    if (nodeId && nodeId !== info.catalog.account) resetContext();
    catalog = info.catalog;
    nodeId = info.catalog.account;
    localPin = info.pin;
  }

  // ---------------------------------------------------------------- menus and sidebar
  function renderMenu() {
    var sel = $("model"); sel.textContent = "";
    var r = roomOption();
    if (r) {
      var grp = el("optgroup"); grp.label = t("menu.room");
      var unavailable = !cryptoOk || !roomPin();
      var state = unavailable ? t("menu.private") + ", " + t("menu.unavailable")
        : r.ready ? t("menu.private") : t("menu.private") + ", " + t("model.waiting");
      var opt = el("option", "", r.name + "  ·  " + state);
      opt.value = L.destKey(r.dest);
      grp.appendChild(opt);
      sel.appendChild(grp);
      sel.value = cur && !L.findDestination(catalog, cur.dest) ? "" : opt.value;
      if (!sel.value) {
        var placeholder = el("option", "", t("menu.none")); placeholder.value = "";
        sel.insertBefore(placeholder, sel.firstChild);
        sel.value = "";
      }
    } else {
      var empty = el("option", "", t("menu.none")); empty.value = "";
      sel.appendChild(empty);
      sel.value = "";
    }
  }
  function renderConvList() {
    var ul = $("conv-list"); ul.textContent = "";
    var mine = nodeId ? convs.filter(function (c) { return L.belongsTo(c, nodeId); }) : [];
    $("conv-empty").hidden = mine.length > 0;
    mine.forEach(function (c) {
      var li = el("li", cur && c.id === cur.id ? "on" : "");
      var b = el("button", "t", c.title || t("title.new")); b.type = "button";
      b.addEventListener("click", function () { openConv(c); closeDrawers(); });
      b.insertBefore(el("span", "tag", t("tag.private")), b.firstChild);
      var x = el("button", "x", "×"); x.type = "button"; x.setAttribute("aria-label", t("del"));
      x.addEventListener("click", function () {
        if (activeJob && activeJob.conv && activeJob.conv.id === c.id) activeJob.abort();
        pendingWrites.delete(c.id);
        writeConvs(readConvs().filter(function (k) { return k.id !== c.id; }));
        convs = readConvs();
        if (cur && cur.id === c.id) { cur = null; selectedMsg = null; }
        renderAll();
      });
      li.appendChild(b); li.appendChild(x); ul.appendChild(li);
    });
  }
  function openConv(c) {
    if (activeJob) activeJob.abort();
    var prev = cur ? L.destKey(cur.dest) : "";
    cur = c; selectedMsg = c ? lastVerifiedMsg() : null;
    if (c && L.destKey(c.dest) !== prev) { $("input").value = ""; autoResize(); }
    setBanner("");
    renderAll();
  }

  // ---------------------------------------------------------------- messages
  var REASONING_MODEL = /^qwen3/;
  function splitReasoning(m) {
    var c = m.content || "";
    var openBracket = /^\s*\[THINK\]/.test(c);
    var openThink = /^\s*<think>/.test(c);
    if (openBracket) {
      var j = c.indexOf("[/THINK]");
      if (j >= 0) return { think: c.slice(0, j).replace(/^\s*\[THINK\]/, "").trim(), answer: c.slice(j + 8).replace(/^\s+/, ""), live: false };
      return { think: c.replace(/^\s*\[THINK\]/, "").trim(), answer: "", live: !m.done };
    }
    var i = c.indexOf("</think>");
    if (i >= 0) return { think: c.slice(0, i).replace(/^\s*<think>/, "").trim(), answer: c.slice(i + 8).replace(/^\s+/, ""), live: false };
    if (openThink || (m.model && REASONING_MODEL.test(m.model))) {
      return { think: c.replace(/^\s*<think>/, "").trim(), answer: "", live: !m.done };
    }
    var k = c.indexOf("[/THINK]");
    if (k >= 0) return { think: c.slice(0, k).trim(), answer: c.slice(k + 8).replace(/^\s+/, ""), live: false };
    return { think: "", answer: c, live: false };
  }
  function renderBody(m, body) {
    var p = splitReasoning(m);
    var tail = (m.trunc ? "\n\n*" + t("trunc") + "*" : "") +
      (m.stopped ? "\n\n*" + t("stopped") + "*" : "") +
      (m.note ? "\n\n*" + m.note + "*" : "");
    // Reuse DOM nodes while streaming so open/closed reasoning state is preserved.
    if (!body._ans) { body.textContent = ""; body._ans = el("div", "answer"); body.appendChild(body._ans); }
    if ((p.think || p.live) && !body._det) {
      var det = el("details", "think"); det.open = !!m.thinkOpen;
      det.addEventListener("toggle", function () { m.thinkOpen = det.open; });
      body._sum = el("summary", ""); det.appendChild(body._sum);
      body._dt = el("div", "think-body"); det.appendChild(body._dt);
      body._det = det; body.insertBefore(det, body._ans);
    }
    if (body._det) {
      body._sum.textContent = p.live ? t("think.live") : t("think.done");
      body._dt.innerHTML = L.renderMarkdown(p.think);
    }
    body._ans.innerHTML = L.renderMarkdown(p.answer + tail);
  }

  var COPY_ICON = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  var DONE_ICON = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>';
  function modelName(id) {
    var r = roomOption();
    return r && r.dest.model_id === id ? r.name : id;
  }
  function panelChip(m, cls, text) {
    var b = el("button", cls, text); b.type = "button";
    b.addEventListener("click", function () { selectedMsg = m; renderPanel(); setPanelOpen(true); });
    return b;
  }
  function messageNode(m, isLastAssistant) {
    var d = el("div", "msg " + m.role + (m.err ? " error" : ""));
    d.appendChild(el("div", "who", m.role === "user" ? t("who.user") : (m.model ? modelName(m.model) : t("who.assistant"))));
    var body = el("div", "body");
    if (m.role === "user") body.textContent = m.content;
    else renderBody(m, body);
    d.appendChild(body);
    if (m.role === "assistant") {
      d._body = body;
      if (activeJob && activeJob.msg === m) activeJob.node = body;
      if (m.ok) {
        var meta = el("div", "meta");
        meta.appendChild(panelChip(m, "chip chain", t("chip.private")));
        if (m.m && m.m.ttft != null) meta.appendChild(el("span", "chip", fmtSeconds(m.m.ttft)));
        if (m.m && m.m.tps != null) meta.appendChild(el("span", "chip", m.m.tps.toLocaleString("en", { maximumFractionDigits: 1 }) + " " + t("p.tps")));
        d.appendChild(meta);
      }
      var done = !(activeJob && activeJob.msg === m) && !m.err;
      if (done && splitReasoning(m).answer) {
        var actions = el("div", "meta");
        var cp = el("button", "chip icon"); cp.type = "button";
        cp.title = t("copy"); cp.setAttribute("aria-label", t("copy")); cp.innerHTML = COPY_ICON;
        cp.addEventListener("click", function () {
          var text = splitReasoning(m).answer;
          var ok = function () { cp.innerHTML = DONE_ICON; cp.title = t("copied"); setTimeout(function () { cp.innerHTML = COPY_ICON; cp.title = t("copy"); }, 1500); };
          if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(ok, noop);
        });
        actions.appendChild(cp);
        if (isLastAssistant && !activeJob && !blockReason(cur)) {
          var rg = el("button", "chip", t("again")); rg.type = "button";
          rg.addEventListener("click", regenerate); actions.appendChild(rg);
        }
        d.appendChild(actions);
      } else if (isLastAssistant && !activeJob && !m.err && !blockReason(cur)) {
        var rg2 = el("button", "chip", t("again")); rg2.type = "button";
        rg2.addEventListener("click", regenerate); d.appendChild(el("div", "meta")).appendChild(rg2);
      }
    }
    return d;
  }
  function renderMessages() {
    var box = $("msgs"), msgs = (cur && cur.msgs) || [];
    box.textContent = "";
    emptyNode.hidden = msgs.length > 0;
    box.appendChild(emptyNode);
    var lastAssistantIdx = -1;
    msgs.forEach(function (m, i) { if (m.role === "assistant") lastAssistantIdx = i; });
    msgs.forEach(function (m, i) { box.appendChild(messageNode(m, i === lastAssistantIdx)); });
    var cursorBody = box.querySelector(".msg:last-child .body");
    if (activeJob && cursorBody) cursorBody.classList.add("cursor");
    box.scrollTop = box.scrollHeight;
  }
  function renderAll() { renderMenu(); renderConvList(); renderMessages(); renderPanel(); updateButtons(); }
  function updateButtons() {
    $("send").hidden = !!activeJob; $("stop").hidden = !activeJob;
    var why = blockReason(cur);
    // When catalog check failed, keep Send enabled so the user can retry cleanly.
    $("send").disabled = !!why && why !== "dest.catalog";
    var box = $("dest");
    box.hidden = false;
    box.className = "dest" + (why === "dest.connecting" ? "" : why ? " off" : " private");
    box.textContent = t(why || "dest.room");
    $("empty-sub").textContent = t(why === "dest.noroom" ? "dest.noroom" : "empty.sub");
  }

  // ---------------------------------------------------------------- details panel
  function renderPanel() {
    var b = $("panel-body"); b.textContent = "";
    var m = selectedMsg;
    if (!m || !m.ok) { b.appendChild(el("p", "dim", t("p.none"))); return; }
    var metrics = el("div", "metrics");
    function addMetric(val, label) {
      var d = el("div", "metric"); d.appendChild(el("b", "", val)); d.appendChild(el("span", "", label));
      metrics.appendChild(d);
    }
    var live = activeJob && m === activeJob.msg;
    addMetric(m.m && m.m.ttft != null ? fmtSeconds(m.m.ttft) : (live ? "…" : "–"), t("p.ttft"));
    addMetric(m.m && m.m.tps != null ? m.m.tps.toLocaleString("en", { maximumFractionDigits: 1 }) : (live ? "…" : "–"), t("p.tps"));
    b.appendChild(el("h3", "", t("chip.private")));
    b.appendChild(el("p", "mono", modelName(m.model)));
    b.appendChild(metrics);
    b.appendChild(el("p", "dim small", t("p.private")));
  }
  var isWide = window.matchMedia ? window.matchMedia("(min-width: 900px)") : { matches: false };
  function setPanelOpen(open) {
    var app = $("app");
    app.classList.toggle("show-panel", open);
    if (!isWide.matches) { app.classList.remove("show-side"); updateScrim(); }
  }
  function closeDrawers() {
    $("app").classList.remove("show-side");
    if (!isWide.matches) $("app").classList.remove("show-panel");
    updateScrim();
  }
  function updateScrim() {
    var cls = $("app").classList;
    $("scrim").hidden = !(cls.contains("show-side") || (cls.contains("show-panel") && !isWide.matches));
  }

  // ---------------------------------------------------------------- banner
  function setBanner(text) { $("banner-text").textContent = text; $("banner").hidden = !text; }

  // ---------------------------------------------------------------- turn execution
  var rafPending = false;
  function scheduleBodyRender(job) {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(function () {
      rafPending = false;
      if (cur !== job.conv || !job.node) return;
      var box = $("msgs"), nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
      renderBody(job.msg, job.node);
      if (activeJob === job) job.node.classList.add("cursor");
      if (nearBottom) box.scrollTop = box.scrollHeight;
    });
  }

  function newJob() {
    var ctrl = new AbortController(), job = {
      signal: ctrl.signal, stopped: false, conv: null, msg: null, node: null, cancelTurn: null, timer: null, done: null,
      expire: function () { ctrl.abort(); },
      abort: function () {
        if (!job.stopped) {
          job.stopped = true;
          if (job.cancelTurn) job.done = job.cancelTurn();
          ctrl.abort();
        }
        return job.done;
      }
    };
    return job;
  }
  function setDeadline(job, ms) { clearTimeout(job.timer); job.timer = setTimeout(job.expire, Math.max(0, ms)); }

  function createMeter(job) {
    var msg = job.msg, t0 = performance.now(), first = null, last = null, count = 0;
    return {
      delta: function (chunk) {
        if (!chunk) return;
        var now = performance.now();
        if (first === null) { first = now; msg.m = { ttft: now - t0, tps: null }; }
        last = now; count++; msg.content += chunk;
        if (last > first && count > 1) msg.m.tps = (count - 1) / ((last - first) / 1000);
        scheduleBodyRender(job);
      },
      total: function (tokens) {
        if (msg.m && tokens > 1 && last > first) msg.m.tps = (tokens - 1) / ((last - first) / 1000);
      }
    };
  }

  function markFailed(msg, text) {
    if (msg.content) msg.note = text;
    else { msg.content = text; msg.err = true; }
  }
  function discardMsg(msg, text) { msg.drop = true; setBanner(text); }

  var STREAM_ERRORS = {
    invalid_request: "err.room.invalid", context_too_long: "err.room.context", engine_error: "err.room.engine",
    out_of_memory: "err.room.memory", capacity_unavailable: "err.room.full"
  };
  async function handleRefusal(response, msg) {
    var body = await response.json().catch(function () { return null; });
    var code = body && body.error && body.error.code, st = response.status;
    discardMsg(msg, t(st === 403 && code === "room_access_revoked" ? "err.room.access" :
      st === 403 && code === "model_blocked" ? "err.room.model" :
      st === 503 && code === "room_chain_not_ready" ? "err.room.notready" :
      st === 503 && (code === "no_capacity" || code === "network_full") ? "err.room.full" :
      st === 429 ? "err.room.busy" : "err.room.failed"));
  }
  function contentType(response) { return (response.headers.get("Content-Type") || "").split(";")[0].trim(); }

  async function runEncryptedTurn(job) {
    var conv = job.conv, msg = job.msg, dest = conv.dest, meter = createMeter(job), uploaded = false;
    try {
      var turn = await R.prepareTurn(roomPin(), {
        roomId: dest.room_id, modelId: dest.model_id, quantization: dest.quantization, weightsSha256: dest.weights_sha256
      });
      if (job.stopped) return;
      job.cancelTurn = function () {
        job.cancelTurn = null;
        var c = turn.cancel();
        return fetch(c.url, c.options).then(noop, noop);
      };
      setDeadline(job, 115000);
      var r = await fetch(turn.init.url, Object.assign({ signal: job.signal }, turn.init.options));
      if (!r.ok) { await handleRefusal(r, msg); return; }
      if (contentType(r) !== "application/json") { discardMsg(msg, t("err.room.offer")); return; }
      var session = await turn.accept(await R.readHandshake(r));
      setDeadline(job, session.grant.endBefore * 1000 - Date.now());
      var up = await session.seal({ messages: L.historyFor(conv.msgs, answerOf) });
      up.options.headers.Accept = "text/event-stream";
      uploaded = true;
      r = await fetch(up.url, Object.assign({ signal: job.signal }, up.options));
      if (!r.ok) { await handleRefusal(r, msg); return; }
      if (contentType(r) !== "text/event-stream") { markFailed(msg, t("err.room.cut")); return; }
      var stream = session.stream(meter.delta), rd = r.body.getReader();
      try {
        for (;;) {
          var step = await rd.read();
          if (step.done) break;
          await stream.push(step.value);
        }
      } finally { rd.cancel().catch(noop); }
      var end = await stream.end();
      job.cancelTurn = null;
      if (end.type === "error") markFailed(msg, t(STREAM_ERRORS[end.code]));
      else {
        msg.ok = true; msg.trunc = end.finishReason === "length";
        meter.total(end.usage.completion_tokens);
      }
    } catch (e) {
      if (job.stopped) { msg.stopped = !!msg.content; return; }
      var key = e && e.code === "request_too_large" ? "err.room.large" :
        job.signal.aborted || (e && e.code === "expired") ? "err.room.expired" :
        uploaded ? "err.room.cut" : e && e.name === "RoomError" ? "err.room.offer" : "err.room.reserve";
      if (uploaded) markFailed(msg, t(key));
      else discardMsg(msg, t(key));
    } finally {
      if (job.cancelTurn) job.done = job.cancelTurn();
    }
  }
  function answerOf(m) { return splitReasoning(m).answer; }
  function regenerate() { sendTurn(null); }

  async function sendTurn(text) {
    if (activeJob || (text !== null && !text.trim())) return;
    var conv = cur, opt = selectedOption(), dest = conv ? conv.dest : opt && opt.dest, why = blockReason(conv);
    if (why && why !== "dest.catalog") { setBanner(t(why)); return; }
    if (!dest) {
      if (why === "dest.catalog") return start();
      setBanner(t("dest.noroom"));
      return;
    }

    var job = newJob(); activeJob = job; job.conv = conv;
    setBanner(""); updateButtons();
    var fresh, failed = false;
    setDeadline(job, 20000);
    try { fresh = await discover(job.signal); } catch (e) { failed = true; }
    clearTimeout(job.timer);
    function abortWith(notice) { activeJob = null; renderAll(); setBanner(notice); }
    if (job.stopped) return abortWith("");
    if (failed) return abortWith(t("err.check"));
    if (fresh.catalog.account !== nodeId) {
      activeJob = null; applyDiscovery(fresh); renderAll(); setBanner(t("err.check")); return;
    }
    catalog = fresh.catalog;
    localPin = fresh.pin;
    if (!conv && L.destKey(dest) !== $("model").value) return abortWith("");

    if (conv) {
      var saved = findById(readConvs(), conv.id);
      if (!saved && conv.saved) { cur = null; return abortWith(t("err.check")); }
      if (saved) conv = saved;
      cur = conv;
    }
    if (!L.findDestination(catalog, dest) || (conv && !L.sameDest(conv.dest, dest)) || !cryptoOk || !roomPin()) {
      return abortWith(t(blockReason(conv) || "err.check"));
    }

    var removed = [], written = [];
    if (text === null) {
      while (conv && conv.msgs.length && conv.msgs[conv.msgs.length - 1].role === "assistant") {
        removed.push(conv.msgs.pop().mid);
      }
      if (!conv || !conv.msgs.length) return abortWith("");
    } else {
      if (!conv) {
        conv = { id: newId(), title: text.trim().slice(0, 48), dest: Object.assign({}, dest), msgs: [], ts: Date.now() };
      }
      written.push({ mid: newId(), role: "user", content: text.trim() });
      conv.msgs.push(written[0]);
      if ($("input").value === text) { $("input").value = ""; autoResize(); }
    }
    var msg = { mid: newId(), role: "assistant", content: "", model: dest.model_id, private: true, done: false };
    conv.msgs.push(msg); written.push(msg); conv.ts = Date.now();
    cur = conv; job.conv = conv; job.msg = msg; selectedMsg = msg;
    persist(conv, written, removed);
    renderAll();

    try { await runEncryptedTurn(job); }
    finally {
      clearTimeout(job.timer);
      activeJob = null; msg.done = true; conv.ts = Date.now();
      if (msg.drop || (!msg.content && !msg.err)) {
        conv.msgs = conv.msgs.filter(function (m) { return m !== msg; });
        persist(conv, [], [msg.mid]);
        if (selectedMsg === msg) selectedMsg = null;
      } else persist(conv, [msg]);
      renderAll();
    }
  }

  // ---------------------------------------------------------------- events and boot
  function autoResize() {
    var inp = $("input");
    inp.style.height = "auto";
    inp.style.height = Math.min(inp.scrollHeight, window.innerHeight * 0.4) + "px";
  }
  function syncFromStorage() {
    convs = readConvs();
    var job = activeJob;
    if (job && job.msg) {
      if (!findById(convs, job.conv.id)) { job.abort(); if (cur === job.conv) cur = null; renderAll(); return; }
      convs = convs.map(function (c) { return c.id === job.conv.id ? job.conv : c; });
      if (cur === job.conv) { renderConvList(); return; }
    }
    if (cur) { cur = findById(convs, cur.id); selectedMsg = cur ? lastVerifiedMsg() : null; }
    renderAll();
  }
  function lastVerifiedMsg() {
    var ms = (cur && cur.msgs) || [];
    for (var i = ms.length - 1; i >= 0; i--) if (ms[i].ok) return ms[i];
    return null;
  }

  function init() {
    convs = readConvs();
    if (isWide.matches) $("app").classList.add("show-panel");

    document.addEventListener("click", function (e) {
      var b = e.target.closest && e.target.closest("[data-act]"); if (!b) return;
      var a = b.dataset.act, app = $("app");
      if (a === "side") { app.classList.toggle("show-side"); if (!isWide.matches) app.classList.remove("show-panel"); updateScrim(); }
      else if (a === "panel") {
        setPanelOpen(!app.classList.contains("show-panel"));
        if (!selectedMsg && cur) { selectedMsg = lastVerifiedMsg(); renderPanel(); }
      } else if (a === "banner") setBanner("");
    });
    $("new-chat").addEventListener("click", function () { openConv(null); closeDrawers(); $("input").focus(); });
    $("model").addEventListener("change", function () {
      var opt = selectedOption();
      if (activeJob) activeJob.abort();
      if (opt && cur && !L.sameDest(cur.dest, opt.dest)) openConv(null);
      else { setBanner(""); renderPanel(); updateButtons(); }
    });
    $("stop").addEventListener("click", function () { if (activeJob) activeJob.abort(); });
    window.addEventListener("pagehide", function () { if (activeJob) activeJob.abort(); });
    window.addEventListener("storage", function (e) {
      if (e.key === STORAGE_KEY || e.key === null) syncFromStorage();
    });

    var inp = $("input");
    inp.addEventListener("input", autoResize);
    inp.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
    });
    $("composer").addEventListener("submit", function (e) { e.preventDefault(); sendTurn(inp.value); });

    renderAll();
    start();
  }

  async function start() {
    loading = true;
    try {
      cryptoOk = !!R && await R.supported();
      applyDiscovery(await discover());
      setBanner("");
    } catch (e) {
      catalog = null;
      setBanner(t("dest.catalog"));
    } finally {
      loading = false;
    }
    convs = readConvs();
    renderAll();
  }

  init();
})();
