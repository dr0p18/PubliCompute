use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::net::UnixListener,
    process::{Command, Output, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde_json::{json, Value};

const TOKEN: &str = "pcn1.nodefixture.9999999999.sigfixture";
const NODE_ID: &str = "nodefixture123456";
const CODE: &str = "PC-ABCD-EFGH";
const NEXT_CODE: &str = "PC-1234-5678";
const ROOM: &str = "cr_fixture";
const MODEL: &str = "custom-12";
const MODEL_URL: &str = "https://huggingface.co/org/repo/resolve/main/model.gguf";
const SHARD_URL: &str = "https://huggingface.co/org/repo/resolve/main/head.gguf";
const MTP_URL: &str = "https://huggingface.co/org/repo/resolve/main/mtp.gguf";
const FP: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const KEPT_FP: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const ACTIVE_FP: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const ROOM_PATH: &str = "/v1/custom";

enum Reply {
    Json(u16, Value),
    Disconnect,
}

struct Http {
    path: &'static str,
    body: Value,
    reply: Reply,
}

fn get(path: &'static str, value: Value) -> Http {
    Http {
        path,
        body: Value::Null,
        reply: Reply::Json(200, value),
    }
}

fn post(path: &'static str, body: Value, status: u16, value: Value) -> Http {
    Http {
        path,
        body,
        reply: Reply::Json(status, value),
    }
}

fn error(code: &str, message: &str) -> Value {
    json!({"error": {"code": code, "message": message}})
}

fn status(value: Value) -> Value {
    json!({"ok": true, "status": {"connected": true, "paused": false, "contribution": value}})
}

fn status_request() -> Value {
    json!({"op":"status"})
}

fn sign_token_request() -> Value {
    json!({"op":"sign_api_token"})
}

fn sign_token_reply() -> Value {
    let expires_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 600;
    json!({"ok": true, "token": TOKEN, "node_id": NODE_ID, "expires_at": expires_at})
}

fn model(id: &str) -> Value {
    json!({
        "id": id, "kind": "custom", "display_name": id, "repo": "org/repo",
        "license": "Apache 2.0", "architecture": "qwen4exp",
        "quantization": "Q4_K", "total_bytes": 17_179_869_184_u64,
    })
}

fn room(id: &str, role: &str) -> Value {
    json!({
        "id": ROOM, "role": role, "model": model(id), "ctx_per_slot": 65536,
        "locality": "IT", "max_rtt_ms": 60, "min_vram_gib": 0, "recommended_min_vram_gib": 9,
        "estimate": {"tok_s_one_user": 12.3, "tok_s_full": 7.5},
        "members": [
            {"owner_id":"alice-001", "role":"creator", "you":role == "creator"},
            {"owner_id":"bob-002", "role":"member", "you":role == "member"},
            {"owner_id":"bob-003", "role":"member"},
        ],
    })
}

fn member(role: &str) -> Http {
    get(ROOM_PATH, json!({"room": room(MODEL, role)}))
}

fn outside() -> Http {
    get(ROOM_PATH, json!({"room": null}))
}

fn wait_for<T>(mut accept: impl FnMut() -> std::io::Result<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match accept() {
            Ok(connection) => return connection,
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("mock expected a request: {error}"),
        }
    }
}

fn cli(
    args: &[&str],
    input: &str,
    node_auth: bool,
    http: Vec<Http>,
    socket: Vec<(Value, Value)>,
) -> (Output, Vec<String>) {
    let temp = tempfile::tempdir().unwrap();
    let socket_path = temp.path().join("agent.sock");
    let agent = UnixListener::bind(&socket_path).unwrap();
    agent.set_nonblocking(true).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());

    let mut agent_steps = socket;
    if node_auth {
        // Prepend sign_api_token when node authentication is expected.
        if let Some(pos) = agent_steps.iter().position(|(req, _)| req["op"] == "status") {
            if args.first().copied() == Some("lucky") {
                agent_steps.insert(pos + 1, (sign_token_request(), sign_token_reply()));
            } else {
                agent_steps.insert(0, (sign_token_request(), sign_token_reply()));
            }
        } else {
            agent_steps.insert(0, (sign_token_request(), sign_token_reply()));
        }
    }

    let events = Mutex::new(Vec::new());
    let output = thread::scope(|scope| {
        let events = &events;
        let server = scope.spawn(move || {
            for step in http {
                let (mut stream, _) = wait_for(|| listener.accept());
                stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let method = if step.body.is_null() { "GET" } else { "POST" };
                assert_eq!(line.trim_end(), format!("{method} {} HTTP/1.1", step.path));
                let mut length = 0;
                let mut auth = None;
                let mut cookie = None;
                loop {
                    line.clear();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    let (key, value) = line.split_once(':').unwrap();
                    if key.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap();
                    } else if key.eq_ignore_ascii_case("authorization") {
                        auth = Some(value.trim().to_owned());
                    } else if key.eq_ignore_ascii_case("cookie") {
                        cookie = Some(value.trim().to_owned());
                    }
                }
                assert!(cookie.is_none(), "unexpected Cookie header");
                assert_eq!(auth.as_deref(), Some(format!("Bearer {TOKEN}").as_str()));
                let mut sent = vec![0; length];
                reader.read_exact(&mut sent).unwrap();
                if step.body.is_null() {
                    assert!(sent.is_empty());
                } else {
                    assert_eq!(serde_json::from_slice::<Value>(&sent).unwrap(), step.body);
                }
                events.lock().unwrap().push(format!("{method} {}", step.path));
                let (code, content_type, response) = match step.reply {
                    Reply::Json(code, value) => (code, "application/json", value.to_string()),
                    Reply::Disconnect => continue,
                };
                write!(stream, "HTTP/1.1 {code} Fixture\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
            }
        });
        let agent_server = scope.spawn(move || {
            for (request, reply) in agent_steps {
                let (mut stream, _) = wait_for(|| agent.accept());
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut line = String::new();
                BufReader::new(&mut stream).read_line(&mut line).unwrap();
                let actual: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(actual, request);
                let op = actual["op"].as_str().unwrap();
                if op != "sign_api_token" {
                    events.lock().unwrap().push(format!("agent {op}"));
                }
                if !reply.is_null() {
                    writeln!(stream, "{reply}").unwrap();
                }
            }
        });
        let args = args
            .iter()
            .map(|arg| if *arg == "API_URL" { url.as_str() } else { arg });
        let mut child = Command::new(env!("CARGO_BIN_EXE_publicompute"))
            .arg("--socket")
            .arg(socket_path)
            .args(args)
            .env("PUBLICOMPUTE_API", &url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        server.join().unwrap();
        agent_server.join().unwrap();
        output
    });
    (output, events.into_inner().unwrap())
}

fn output(result: Output, success: bool) -> (String, String) {
    let stdout = String::from_utf8(result.stdout).unwrap();
    let stderr = String::from_utf8(result.stderr).unwrap();
    assert_eq!(result.status.success(), success, "{stdout}\n{stderr}");
    assert!(!stdout.contains(TOKEN) && !stderr.contains(TOKEN));
    (stdout, stderr)
}

#[test]
fn room_status_uses_membership_and_displays_only_the_matching_chain() {
    let (result, _) = cli(
        &["custom", "--api", "API_URL"],
        "",
        true,
        vec![outside()],
        vec![],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("not in a custom room") && stdout.contains("custom join"));

    let mut current = room(MODEL, "creator");
    current["code"] = json!(CODE);
    current["model"]["display_name"] = json!(format!("model\x1b\n{TOKEN}"));
    let (result, _) = cli(
        &["custom"],
        "",
        true,
        vec![get(ROOM_PATH, json!({"room":current}))],
        vec![(
            status_request(),
            status(json!({"room_id":ROOM, "detail":"waiting\tfor peers"})),
        )],
    );
    let (stdout, _) = output(result, true);
    for text in [
        "model\\u{1b}\\n[redacted]",
        "org/repo",
        "Apache 2.0",
        "65536",
        "alice-001 (creator) (you)",
        "bob-002 (member)",
        "waiting\\tfor peers",
        "custom rotate-code",
    ] {
        assert!(stdout.contains(text), "{text}: {stdout}");
    }
    assert!(!stdout.contains(CODE));

    let (result, _) = cli(
        &["custom"],
        "",
        true,
        vec![
            member("member"),
            get(
                "/v1/models",
                json!({"data":[
                    {"id":MODEL, "room_id":ROOM, "availability":{"ROOM_E2E_V1":"READY"}},
                ]}),
            ),
        ],
        vec![(
            status_request(),
            status(json!({"room_id":"other", "detail":"the wrong chain"})),
        )],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("Chain: READY") && stdout.contains("bob-002 (member) (you)"));
    assert!(!stdout.contains("the wrong chain") && !stdout.contains("rotate-code"));
}

#[test]
fn room_status_uses_a_dash_for_an_empty_repository() {
    let mut current = room(MODEL, "creator");
    current["model"]["repo"] = json!("");
    let (result, _) = cli(
        &["custom"],
        "",
        true,
        vec![get(ROOM_PATH, json!({"room":current}))],
        vec![(status_request(), status(json!({"room_id":ROOM,"detail":"waiting for peers"})))],
    );
    assert!(output(result, true).0.lines().any(|line| line == "Repository: -"));
}

#[test]
fn create_sends_only_supported_hf_url_fields() {
    let mut created = room(MODEL, "creator");
    created["code"] = json!(CODE);
    let (result, _) = cli(
        &[
            "custom",
            "create",
            MODEL_URL,
            "--api",
            "API_URL",
            "--ctx",
            "64k",
            "--head-shard",
            SHARD_URL,
        ],
        "",
        true,
        vec![
            outside(),
            post(
                "/v1/custom/rooms",
                json!({"url":MODEL_URL, "ctx_per_slot":65536, "head_shard_url":SHARD_URL}),
                201,
                created.clone(),
            ),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    for text in [CODE, "shown only once", "qwen4exp", "Apache 2.0", "16.0 GiB"] {
        assert!(stdout.contains(text));
    }

    let (result, _) = cli(
        &["custom", "create", MODEL_URL, "--no-ram-offload", "--yes"],
        "",
        true,
        vec![
            outside(),
            post(
                "/v1/custom/rooms",
                json!({"url":MODEL_URL, "allow_ram_offload":false}),
                201,
                created,
            ),
        ],
        vec![],
    );
    assert!(output(result, true).0.contains(CODE));
}

#[test]
fn create_registers_an_optional_mtp_sidecar() {
    let mut created = room(MODEL, "creator");
    created["code"] = json!(CODE);
    let note = "MTP sidecar: source registered. Custom rooms do not currently activate it.";

    for (flags, body) in [
        (vec![], json!({"url":MODEL_URL})),
        (
            vec!["--mtp-url", MTP_URL],
            json!({"url":MODEL_URL, "mtp_shard_url":MTP_URL}),
        ),
        (
            vec!["--mtp-url", MTP_URL, "--head-shard", SHARD_URL],
            json!({"url":MODEL_URL, "head_shard_url":SHARD_URL, "mtp_shard_url":MTP_URL}),
        ),
    ] {
        let registered = flags.contains(&"--mtp-url");
        let mut args = vec!["custom", "create", MODEL_URL];
        args.extend(flags);
        let (result, _) = cli(
            &args,
            "",
            true,
            vec![outside(), post("/v1/custom/rooms", body, 201, created.clone())],
            vec![],
        );
        let (stdout, _) = output(result, true);
        assert!(stdout.contains(CODE));
        assert_eq!(stdout.lines().any(|line| line == note), registered, "{stdout}");
    }

    let (result, _) = cli(&["custom", "--help"], "", false, vec![], vec![]);
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("create <URL>"));
    assert!(!stdout.contains("qwen4|URL"));
    assert!(stdout.contains("[--mtp-url URL]"));
}

#[test]
fn create_refuses_url_flags_without_an_unambiguous_value() {
    let refused = |flag: &str, rest: &[&str], problem: &str| {
        let mut args = vec!["custom", "create", MODEL_URL, flag];
        args.extend(rest);
        let (result, order) = cli(&args, "", true, vec![], vec![]);
        let (_, stderr) = output(result, false);
        assert!(stderr.contains(&format!("{flag} {problem}")), "{args:?}: {stderr}");
        assert!(order.is_empty());
    };

    for flag in ["--head-shard", "--mtp-url"] {
        for rest in [
            &[][..],
            &[""],
            &["  "],
            &["--yes"],
            &["--api", "API_URL"],
            &["--head-shard", SHARD_URL],
        ] {
            refused(flag, rest, "needs a URL");
        }
        refused(flag, &[SHARD_URL, flag, SHARD_URL], "must appear once");
    }
}

fn preview(id: &str) -> Http {
    post(
        "/v1/custom/join/preview",
        json!({"code":CODE}),
        200,
        json!({
            "room_id": ROOM, "model": model(id), "estimated_stage_bytes":[1024, 2048],
            "ctx_per_slot":32768, "member_count":3, "responsibility":"Members are responsible for the license.",
            "locality": "IT", "max_rtt_ms": 60, "min_vram_gib": 8, "recommended_min_vram_gib": 9,
            "estimate": {"tok_s_one_user": 12.3, "tok_s_full": 7.5}, "rtt_ms": 42.4, "rtt_ok": true,
        }),
    )
}

#[test]
fn join_previews_before_confirming_and_never_automatically_leaves() {
    let (result, _) = cli(
        &["custom", "join", "--code-stdin"],
        &format!("{CODE}\ny\n"),
        true,
        vec![outside(), preview(MODEL)],
        vec![],
    );
    let (stdout, stderr) = output(result, false);
    assert!(
        stdout.contains("Estimated stage sizes for one possible split")
            && stdout.contains("2048 bytes")
    );
    assert!(stderr.contains("confirmation requires a terminal, pass --yes"));
    assert!(!stdout.contains(CODE) && !stderr.contains(CODE));

    let (result, order) = cli(
        &["custom", "join", "--api", "API_URL", "--code-stdin", "--yes"],
        &format!("{CODE}\n"),
        true,
        vec![
            outside(),
            preview(MODEL),
            post("/v1/custom/join", json!({"code":CODE}), 200, room(MODEL, "member")),
        ],
        vec![],
    );
    let (stdout, stderr) = output(result, true);
    assert!(stdout.contains("Joined room"));
    assert!(!stdout.contains(CODE) && !stderr.contains(CODE));
    assert_eq!(order, ["GET /v1/custom", "POST /v1/custom/join/preview", "POST /v1/custom/join"]);

    let (result, _) = cli(
        &["custom", "join", CODE, "--yes"],
        "",
        true,
        vec![member("member")],
        vec![],
    );
    assert!(output(result, false)
        .1
        .contains("already in a custom room; run publicompute custom leave first"));
}

#[test]
fn leave_kick_rotate_and_delete_use_the_confirmed_room() {
    let expected = json!({"expected_room_id":ROOM});
    for (action, path, role) in [
        ("leave", "/v1/custom/leave", "member"),
        ("leave", "/v1/custom/leave", "creator"),
        ("delete", "/v1/custom/delete", "creator"),
    ] {
        let (result, _) = cli(&["custom", action], "y\n", true, vec![member(role)], vec![]);
        assert!(output(result, false)
            .1
            .contains("confirmation requires a terminal"));

        let (result, _) = cli(
            &["custom", action, "--yes"],
            "",
            true,
            vec![
                member(role),
                post(path, expected.clone(), 200, json!({"ok":true})),
            ],
            vec![],
        );
        let (stdout, stderr) = output(result, true);
        assert!(stdout.contains("publicompute custom clean"));
        if role == "creator" {
            assert!(
                stderr.contains("Permanently delete room") && stderr.contains("for all members")
            );
        }
    }

    let (result, _) = cli(
        &["custom", "kick", "bob-", "--yes"],
        "",
        true,
        vec![member("creator")],
        vec![],
    );
    assert!(output(result, false)
        .1
        .contains("member prefix is ambiguous"));

    let (result, _) = cli(
        &["custom", "kick", "bob-002", "--yes"],
        "",
        true,
        vec![
            member("creator"),
            post(
                "/v1/custom/kick",
                json!({"owner_id":"bob-002"}),
                200,
                json!({"ok":true,"code":NEXT_CODE}),
            ),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("Removed bob-002") && stdout.contains(NEXT_CODE));

    let (result, _) = cli(
        &["custom", "rotate-code"],
        "",
        true,
        vec![post(
            "/v1/custom/rotate-code",
            json!({}),
            200,
            json!({"code":NEXT_CODE}),
        )],
        vec![],
    );
    assert!(output(result, true).0.contains(NEXT_CODE));
}

#[test]
fn maps_api_errors_and_refreshes_state_after_a_lost_mutation() {
    let (result, _) = cli(
        &["custom"],
        "",
        false,
        vec![],
        vec![(sign_token_request(), json!({"ok": false, "error": "not_enrolled"}))],
    );
    assert!(output(result, false)
        .1
        .contains("agent is not running or not enrolled yet"));

    for (status, code, message, want) in [
        (401, "unauthorized", "Bad token", "node authentication failed"),
        (404, "unknown_url", "Unknown server route", "does not support custom rooms"),
        (422, "missing_ple_shard", "Requires PLE", "--head-shard <url>"),
        (422, "unsupported_architecture", "Supported: qwen4exp, llama", "qwen4exp, llama"),
        (502, "upstream_error", "Offline", "HTTP 502"),
    ] {
        let (result, _) = cli(
            &["custom", "create", MODEL_URL],
            "",
            true,
            vec![
                outside(),
                post(
                    "/v1/custom/rooms",
                    json!({"url":MODEL_URL}),
                    status,
                    error(code, &format!("{message}\x1b\r\t\n{TOKEN}")),
                ),
            ],
            vec![],
        );
        let (_, stderr) = output(result, false);
        assert!(stderr.contains(want), "{stderr}");
        assert!(!stderr.contains('\x1b') && !stderr.contains("Bad token"));
    }

    let (result, order) = cli(
        &["custom", "rotate-code"],
        "",
        true,
        vec![
            Http {
                path: "/v1/custom/rotate-code",
                body: json!({}),
                reply: Reply::Disconnect,
            },
            member("creator"),
        ],
        vec![],
    );
    let (_, stderr) = output(result, false);
    assert!(stderr.contains("response was lost") && stderr.contains("publicompute custom rotate-code"));
    assert_eq!(order, ["POST /v1/custom/rotate-code", "GET /v1/custom"]);
}

fn cache_entry(fp: &str, state: &str, active: bool, recorded: bool) -> Value {
    json!({"model_fp":fp, "model_id":MODEL, "repo":"org/repo", "room_id":ROOM, "layer_start":2, "layer_end":8,
        "bytes":1_u64 << 30, "status":state, "active":active, "recorded":recorded})
}

fn clean_request(action: &str, fp: Option<&str>) -> Value {
    match fp {
        Some(fp) => json!({"op":"custom_clean", "action":action, "model_fp":fp}),
        None if action == "list" => json!({"op":"custom_clean", "action":action}),
        None => json!({"op":"custom_clean", "action":action, "model_fp":null}),
    }
}

fn inventory() -> (Value, Value) {
    (
        clean_request("list", None),
        json!({"ok":true, "entries":[
            cache_entry(FP, "pending", false, true),
            cache_entry(KEPT_FP, "kept", false, true),
            cache_entry(ACTIVE_FP, "pending", true, false),
        ]}),
    )
}

#[test]
fn clean_is_local_and_bulk_delete_sends_full_confirmed_fingerprints() {
    for args in [&["custom", "clean", "list"][..], &["custom", "clean"][..]] {
        let (result, _) = cli(args, "", false, vec![], vec![inventory()]);
        let (stdout, _) = output(result, true);
        for text in [
            &FP[..16],
            "pending",
            "kept",
            "in use",
            "layers 2–8",
            "1.0 GiB",
            "org/repo",
        ] {
            assert!(stdout.contains(text), "{stdout}");
        }
        assert!(!stdout.contains(FP));
    }

    let (result, _) = cli(
        &["custom", "clean", "keep", &FP[..16]],
        "",
        false,
        vec![],
        vec![(
            clean_request("keep", Some(&FP[..16])),
            json!({"ok":true,"kept":[cache_entry(FP, "kept", false, true)]}),
        )],
    );
    assert!(output(result, true).0.contains("Kept 1 cache entries"));

    let (result, _) = cli(
        &["custom", "clean", "delete", "--yes"],
        "",
        false,
        vec![],
        vec![
            inventory(),
            (status_request(), status(json!({"room_id":ROOM}))),
            (
                clean_request("delete", Some(FP)),
                json!({"ok":true,"freed_bytes":1024,"skipped_active":[ACTIVE_FP]}),
            ),
            (
                clean_request("delete", Some(KEPT_FP)),
                json!({"ok":true,"freed_bytes":2048,"skipped_active":[]}),
            ),
        ],
    );
    let (stdout, stderr) = output(result, true);
    assert!(stderr.contains("will be downloaded again"));
    assert!(stderr.contains("2.0 GiB total"));
    assert!(
        stdout.contains(FP)
            && stdout.contains(KEPT_FP)
            && stdout.contains(&format!("Skipped active: {ACTIVE_FP}"))
    );
}

#[test]
fn private_chat_is_disabled_without_a_trusted_key() {
    let private_catalog = get(
        "/v1/models",
        json!({"data":[{"id":MODEL,"room_id":ROOM,"mode":"ROOM_E2E_V1","quantization":"Q4_K",
            "weights_sha256":"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8",
            "availability":{"ROOM_E2E_V1":"READY"},"architecture":"qwen4exp"}]}),
    );
    let (result, order) = cli(
        &["chat", "private question"],
        "",
        true,
        vec![private_catalog, member("member")],
        vec![],
    );
    assert!(output(result, false).1.contains("room_disabled"));
    assert_eq!(order, ["GET /v1/models", "GET /v1/custom"]);
}

#[test]
fn lobby_shows_official_badge_and_lucky_leaves_room_first() {
    let (result, order) = cli(
        &["custom", "lobby", "--region", "EU"],
        "",
        true,
        vec![get(
            "/v1/custom/lobby?region=EU",
            json!({"rooms": [{
                "id": "cr_official1",
                "model": {
                    "id": "qwen4-35b-a3b",
                    "kind": "custom",
                    "display_name": "Qwen4-35B-A3B",
                    "quantization": "Q4_K",
                    "license": "apache-2.0"
                },
                "ctx_per_slot": 65536,
                "locality": "EU-IT",
                "max_rtt_ms": 60,
                "min_vram_gib": 12,
                "allow_ram_offload": true,
                "listed": true,
                "official": true,
                "pin_order": 1,
                "lobby_note": "Official launch room",
                "estimate": {"tok_s_one_user": 24.5, "tok_s_full": 18.2},
                "active_chains": 0,
                "regions": ["EU"],
                "queue_len": 1,
                "missing_gpus": 1,
                "forms_chain_now": true
            }]}),
        )],
        vec![],
    );
    let (stdout, _) = output(result, true);
    for text in [
        "[OFFICIAL] cr_official1",
        "Qwen4-35B-A3B Q4_K",
        "EU-IT",
        "chain -1 (ready!)",
        "1 GPU",
        "12 GiB + RAM",
        "~24.5 tok/s",
        "Official launch room",
    ] {
        assert!(stdout.contains(text), "{text}: {stdout}");
    }
    assert_eq!(order, ["GET /v1/custom/lobby?region=EU"]);

    // Outside a room: lucky goes straight to the agent socket.
    let (result, _) = cli(
        &["lucky", "--full"],
        "",
        false,
        vec![],
        vec![
            (status_request(), status(Value::Null)),
            (json!({"op": "preference", "mode": "lucky", "download_policy": "full"}), json!({"ok": true, "revision": 5})),
        ],
    );
    assert_eq!(output(result, true).0.trim(), "I feel lucky: set");

    // Inside a room: lucky leaves the room first, then sets the agent preference.
    let (result, order) = cli(
        &["lucky", "--slice", "--yes"],
        "",
        true,
        vec![
            member("member"),
            post("/v1/custom/leave", json!({"expected_room_id": ROOM}), 200, json!({"ok": true})),
        ],
        vec![
            (status_request(), status(json!({"room_id": ROOM}))),
            (json!({"op": "preference", "mode": "lucky", "download_policy": "slice"}), json!({"ok": true, "revision": 8})),
        ],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("preference revision 8") && stdout.contains("Left room"), "{stdout}");
    assert_eq!(order, ["agent status", "GET /v1/custom", "POST /v1/custom/leave", "agent preference"]);
}
