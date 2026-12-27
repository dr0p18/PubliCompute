use std::{
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::{
        fs::{OpenOptionsExt, PermissionsExt},
        net::UnixListener,
    },
    process::{Command, Output, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde_json::{json, Value};

const TOKEN: &str = "fixture_session_token";
const CODE: &str = "PC-ABCD-EFGH";
const NEXT_CODE: &str = "PC-1234-5678";
const ROOM: &str = "cr_fixture";
const MODEL: &str = "custom-12";
const QWEN: &str = "qwen4-35b-a3b";
const MODEL_URL: &str = "https://huggingface.co/org/repo/resolve/main/model.gguf";
const SHARD_URL: &str = "https://huggingface.co/org/repo/resolve/main/head.gguf";
const MTP_URL: &str = "https://huggingface.co/org/repo/resolve/main/mtp.gguf";
const FP: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const KEPT_FP: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const ACTIVE_FP: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const ROOM_PATH: &str = "/v1/custom";
const CHAT_PATH: &str = "/v1/chat/completions";

enum Reply {
    Json(u16, Value),
    Sse(String),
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

fn pref(model: Option<&str>, quant: Option<&str>) -> Value {
    match model {
        Some(id) => json!({"op":"preference", "mode":"use", "model":id, "quant":quant}),
        None => json!({"op":"preference", "mode":"free"}),
    }
}

fn model(id: &str) -> Value {
    let mut model = json!({
        "id": id, "kind": "standard", "display_name": id, "license": "Apache 2.0",
        "architecture": "qwen4exp", "quantization": "Q4_K", "total_bytes": 17_179_869_184_u64,
    });
    if id != QWEN {
        model["kind"] = json!("custom");
        model["repo"] = json!("org/repo");
    }
    model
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
    logged_in: bool,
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
    if logged_in {
        let config = temp.path().join("publicompute");
        fs::create_dir(&config).unwrap();
        fs::set_permissions(&config, fs::Permissions::from_mode(0o700)).unwrap();
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(config.join("session"))
            .unwrap();
        let expires_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        serde_json::to_writer(
            file,
            &json!({"api":url, "token":TOKEN, "expires_at":expires_at}),
        )
        .unwrap();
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
                let mut cookie = None;
                let mut mode = None;
                loop {
                    line.clear();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    let (key, value) = line.split_once(':').unwrap();
                    if key.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap();
                    } else if key.eq_ignore_ascii_case("cookie") {
                        cookie = Some(value.trim().to_owned());
                    } else if key.eq_ignore_ascii_case("x-chat-mode") {
                        mode = Some(value.trim().to_owned());
                    }
                }
                assert_eq!(cookie.as_deref(), Some(format!("pc_session={TOKEN}").as_str()));
                assert_eq!(mode.as_deref(), (step.path == CHAT_PATH).then_some("OPEN"));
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
                    Reply::Sse(sse) => (200, "text/event-stream", sse),
                    Reply::Disconnect => continue,
                };
                write!(stream, "HTTP/1.1 {code} Fixture\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
            }
        });
        let agent_server = scope.spawn(move || {
            for (request, reply) in socket {
                let (mut stream, _) = wait_for(|| agent.accept());
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut line = String::new();
                BufReader::new(&mut stream).read_line(&mut line).unwrap();
                assert_eq!(serde_json::from_str::<Value>(&line).unwrap(), request);
                events
                    .lock()
                    .unwrap()
                    .push(format!("agent {}", request["op"].as_str().unwrap()));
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
            .env("XDG_CONFIG_HOME", temp.path())
            .env(
                "PUBLICOMPUTE_API",
                if logged_in {
                    &url
                } else {
                    "https://api.example.test"
                },
            )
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
fn create_sends_only_supported_fields_and_checks_qwen_weights() {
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
                created,
            ),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    for text in [
        CODE,
        "shown only once",
        "qwen4exp",
        "Apache 2.0",
        "16.0 GiB",
    ] {
        assert!(stdout.contains(text));
    }

    let mut created = room(QWEN, "creator");
    created["code"] = json!(CODE);
    for installed in [false, true] {
        let mut local = status(Value::Null);
        local["status"]["weights_model"] = json!(QWEN);
        local["status"]["weights_quant"] = json!(if installed { "Q4_K" } else { "other" });
        let mut agent = vec![(status_request(), local)];
        if !installed {
            agent.push((
                pref(Some(QWEN), Some("Q4_K")),
                json!({"ok":true, "state":"downloading"}),
            ));
        }
        let (result, order) = cli(
            &["custom", "create", "qwen4"],
            "",
            true,
            vec![
                outside(),
                post(
                    "/v1/custom/rooms",
                    json!({"standard_model_id":QWEN}),
                    201,
                    created.clone(),
                ),
            ],
            agent,
        );
        let (stdout, stderr) = output(result, true);
        assert!(stdout.contains(CODE));
        assert_eq!(
            stderr.contains("will wait for the local Qwen4 weights"),
            !installed
        );
        assert_eq!(
            order,
            if installed {
                vec!["GET /v1/custom", "agent status", "POST /v1/custom/rooms"]
            } else {
                vec![
                    "GET /v1/custom",
                    "agent status",
                    "agent preference",
                    "POST /v1/custom/rooms",
                ]
            }
        );
    }

    let (result, _) = cli(
        &["custom", "create", "qwen4", "--ctx", "32k"],
        "",
        true,
        vec![],
        vec![],
    );
    assert!(output(result, false)
        .1
        .contains("Omit --ctx, --head-shard and --mtp-url"));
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
        (
            vec!["--head-shard", SHARD_URL, "--yes", "--mtp-url", MTP_URL],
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

    // Every refusal happens before any request to the API or the agent.
    for (args, message) in [
        (vec!["--mtp-url"], "put qwen4 or the model URL right after create"),
        (vec!["qwen4", "--mtp-url", MTP_URL], "Omit --ctx, --head-shard and --mtp-url"),
        (vec![QWEN, "--mtp-url", MTP_URL], "Omit --ctx, --head-shard and --mtp-url"),
    ] {
        let mut full = vec!["custom", "create"];
        full.extend(args);
        let (result, order) = cli(&full, "", true, vec![], vec![]);
        let (_, stderr) = output(result, false);
        assert!(stderr.contains(message), "{full:?}: {stderr}");
        assert!(order.is_empty());
    }

    for (remote, want) in [
        ("", "! The server rejected the MTP sidecar. Check --mtp-url.\n"),
        (
            "The MTP sidecar does not match this model. It must be a single Qwen4 MTP GGUF file, and the model must not already include MTP.",
            "! The MTP sidecar does not match this model. It must be a single Qwen4 MTP GGUF file, and the model must not already include MTP. Check --mtp-url.\n",
        ),
    ] {
        let (result, _) = cli(
            &["custom", "create", MODEL_URL, "--mtp-url", MTP_URL],
            "",
            true,
            vec![
                outside(),
                post(
                    "/v1/custom/rooms",
                    json!({"url":MODEL_URL, "mtp_shard_url":MTP_URL}),
                    422,
                    error("invalid_mtp_sidecar", remote),
                ),
            ],
            vec![],
        );
        assert_eq!(output(result, false).1, want);
    }

    let (result, _) = cli(&["custom", "--help"], "", false, vec![], vec![]);
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("[--mtp-url URL]"));
    assert!(stdout.contains("Custom rooms do not currently activate it."));
}

#[test]
fn create_refuses_url_flags_without_an_unambiguous_value() {
    // Every refusal happens before any request to the API or the agent.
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
            &["--yes", SHARD_URL],
            &[" --yes"],
            &[" --yes", SHARD_URL],
            &["  -h"],
            &["--api", "API_URL"],
            &["\t--api", "API_URL"],
            &["--head-shard", SHARD_URL],
            &[" --mtp-url", MTP_URL],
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
    assert!(
        stdout.contains("Members: 3")
            && stdout.contains("org/repo")
            && stdout.contains("32768 tokens")
    );
    assert!(stderr.contains("confirmation requires a terminal, pass --yes"));
    assert!(!stdout.contains(CODE) && !stderr.contains(CODE));

    let (result, order) = cli(
        &[
            "custom",
            "join",
            "--api",
            "API_URL",
            "--code-stdin",
            "--yes",
        ],
        &format!("{CODE}\n"),
        true,
        vec![
            outside(),
            preview(QWEN),
            post(
                "/v1/custom/join",
                json!({"code":CODE}),
                200,
                room(QWEN, "member"),
            ),
        ],
        vec![
            (status_request(), status(Value::Null)),
            (
                pref(Some(QWEN), Some("Q4_K")),
                json!({"ok":true,"state":"switching"}),
            ),
        ],
    );
    let (stdout, stderr) = output(result, true);
    assert!(stdout.contains("Full local download: 16.0 GiB") && stdout.contains("Joined room"));
    assert!(!stdout.contains(CODE) && !stderr.contains(CODE));
    assert_eq!(
        order,
        [
            "GET /v1/custom",
            "POST /v1/custom/join/preview",
            "agent status",
            "agent preference",
            "POST /v1/custom/join"
        ]
    );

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
    let (result, _) = cli(&["custom"], "", false, vec![], vec![]);
    assert!(output(result, false)
        .1
        .contains("not logged in, run publicompute login"));

    for (status, code, message, want) in [
        (
            401,
            "invalid_session",
            "Server session expired",
            "not logged in, run publicompute login",
        ),
        (409, "owner_required", "Card unlinked", "link your card"),
        (
            404,
            "unknown_url",
            "Unknown server route",
            "does not support custom rooms",
        ),
        (404, "", "", "does not support custom rooms"),
        (
            422,
            "missing_ple_shard",
            "Requires PLE",
            "--head-shard <url>",
        ),
        (
            422,
            "unsupported_architecture",
            "Supported: qwen4exp, llama",
            "qwen4exp, llama",
        ),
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
        assert!(!stderr.contains('\x1b') && !stderr.contains("Server session expired"));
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
    assert!(
        stderr.contains("response was lost") && stderr.contains("publicompute custom rotate-code")
    );
    assert_eq!(order, ["POST /v1/custom/rotate-code", "GET /v1/custom"]);
}

#[test]
fn missing_shard_error_without_remote_text_starts_with_the_option() {
    let (result, _) = cli(
        &["custom", "create", MODEL_URL],
        "",
        true,
        vec![
            outside(),
            post("/v1/custom/rooms", json!({"url":MODEL_URL}), 422, error("missing_ple_shard", "")),
        ],
        vec![],
    );
    assert_eq!(output(result, false).1, "! Add --head-shard <url>.\n");
}

#[test]
fn checks_whether_a_member_was_removed_after_a_lost_kick_response() {
    for (removed, message, command) in [
        (false, "Member bob-002 is still in the room.", "publicompute custom kick"),
        (true, "Member bob-002 was removed from the room.", "publicompute custom rotate-code"),
    ] {
        let mut current = room(MODEL, "creator");
        if removed {
            current["members"].as_array_mut().unwrap().retain(|member| member["owner_id"] != "bob-002");
        }
        let (result, order) = cli(
            &["custom", "kick", "bob-002", "--yes"],
            "",
            true,
            vec![
                member("creator"),
                Http {
                    path: "/v1/custom/kick",
                    body: json!({"owner_id":"bob-002"}),
                    reply: Reply::Disconnect,
                },
                get(ROOM_PATH, json!({"room":current})),
            ],
            vec![],
        );
        let (stdout, stderr) = output(result, false);
        assert!(stdout.is_empty());
        assert!(stderr.contains("response was lost") && stderr.contains(message), "{stderr}");
        assert!(stderr.contains(command), "{stderr}");
        assert_eq!(stderr.contains("publicompute custom rotate-code"), removed, "{stderr}");
        assert_eq!(order, ["GET /v1/custom", "POST /v1/custom/kick", "GET /v1/custom"]);
    }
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
        &["custom", "clean", "delete"],
        "",
        false,
        vec![],
        vec![inventory(), (status_request(), status(Value::Null))],
    );
    assert!(output(result, false)
        .1
        .contains("confirmation requires a terminal"));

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

    for code in ["stage_active", "not_found", "bad_request", "internal"] {
        let (result, _) = cli(
            &["custom", "clean", "delete", &FP[..16], "--yes"],
            "",
            false,
            vec![],
            vec![
                inventory(),
                (status_request(), status(Value::Null)),
                (
                    clean_request("delete", Some(FP)),
                    json!({"ok":false,"error":code,"text":"agent refused"}),
                ),
            ],
        );
        assert!(output(result, false)
            .1
            .contains(&format!("{code}: agent refused")));
    }
}

#[test]
fn bulk_delete_reports_refusals_before_a_lost_reply() {
    let (result, order) = cli(
        &["custom", "clean", "delete", "--yes"],
        "",
        false,
        vec![],
        vec![
            inventory(),
            (status_request(), status(Value::Null)),
            (
                clean_request("delete", Some(FP)),
                json!({"ok":false,"error":"stage_active","text":"stage is active"}),
            ),
            (clean_request("delete", Some(KEPT_FP)), Value::Null),
        ],
    );
    let (_, stderr) = output(result, false);
    let refused = format!("{FP}: stage_active: stage is active");
    let uncertain = format!("deletion outcome for {KEPT_FP} is uncertain (the agent closed the connection)");
    assert!(stderr.contains(&format!("{refused}\n{uncertain}")), "{stderr}");
    assert_eq!(order, ["agent custom_clean", "agent status", "agent custom_clean", "agent custom_clean"]);
}

fn models_request() -> Value {
    json!({"op": "models"})
}

fn local_models() -> Value {
    json!({"ok": true, "models": [
        {"id": QWEN, "quant": "Q4_K", "weights_sha256": FP, "loaded": false}
    ]})
}

#[test]
fn preferences_preflight_and_leave_room_before_agent_preference() {
    let empty = (status_request(), status(Value::Null));
    let local = (status_request(), status(json!({"room_id":ROOM})));
    let models = (models_request(), local_models());
    for (args, model) in [(&["use", "qwen4"][..], Some(QWEN)), (&["free"][..], None)] {
        let (result, _) = cli(
            args,
            "",
            false,
            vec![],
            vec![
                empty.clone(),
                (pref(model, None), json!({"ok":true,"revision":3})),
            ],
        );
        assert!(output(result, true).0.contains(if model.is_some() {
            QWEN
        } else {
            "Free card: set"
        }));

        let (result, _) = cli(args, "", false, vec![], vec![local.clone()]);
        assert!(output(result, false)
            .1
            .contains("not logged in, run publicompute login"));

        let (result, _) = cli(args, "", true, vec![outside()], vec![local.clone()]);
        assert!(output(result, false).1.contains("different custom room"));

        let (result, _) = cli(args, "", true, vec![member("member")], vec![empty.clone()]);
        assert!(output(result, false)
            .1
            .contains("different custom room membership"));

        let mut confirm_socket = vec![local.clone()];
        if model.is_some() {
            confirm_socket.push(models.clone());
        }
        let (result, _) = cli(
            args,
            "y\n",
            true,
            vec![member("creator")],
            confirm_socket,
        );
        assert!(output(result, false)
            .1
            .contains("confirmation requires a terminal"));

        let mut args = args.to_vec();
        args.extend(["--api", "API_URL", "--yes"]);
        let reply = if model.is_some() {
            json!({"ok":true,"state":"downloading"})
        } else {
            json!({"ok":true,"revision":12})
        };
        let mut ok_socket = vec![local.clone()];
        if model.is_some() {
            ok_socket.push(models.clone());
            ok_socket.push(empty.clone());
        }
        ok_socket.push((pref(model, None), reply));
        let (result, order) = cli(
            &args,
            "",
            true,
            vec![
                member("creator"),
                post(
                    "/v1/custom/leave",
                    json!({"expected_room_id":ROOM}),
                    200,
                    json!({"ok":true}),
                ),
            ],
            ok_socket,
        );
        let (stdout, stderr) = output(result, true);
        assert!(stdout.contains(if model.is_some() {
            "Model change started"
        } else {
            "preference revision 12"
        }));
        assert!(stderr.contains("permanently delete room") && stderr.contains("for all members"));
        let expected_order = if model.is_some() {
            vec![
                "agent status",
                "GET /v1/custom",
                "agent models",
                "POST /v1/custom/leave",
                "agent status",
                "agent preference",
            ]
        } else {
            vec![
                "agent status",
                "GET /v1/custom",
                "POST /v1/custom/leave",
                "agent preference",
            ]
        };
        assert_eq!(order, expected_order);

        // Failed agent preference after successful room leave reports both and gives a retry command.
        let mut fail_pref_socket = vec![local.clone()];
        if model.is_some() {
            fail_pref_socket.push(models.clone());
            fail_pref_socket.push(empty.clone());
        }
        fail_pref_socket.push((
            pref(model, None),
            json!({"ok":false,"error":"too_soon","text":"wait"}),
        ));
        let (result, order) = cli(
            &args,
            "",
            true,
            vec![
                member("creator"),
                post(
                    "/v1/custom/leave",
                    json!({"expected_room_id":ROOM}),
                    200,
                    json!({"ok":true}),
                ),
            ],
            fail_pref_socket,
        );
        let (_, stderr) = output(result, false);
        assert!(
            stderr.contains("Deleted room") && stderr.contains("wait"),
            "{stderr}"
        );
        assert!(
            stderr.contains(if model.is_some() {
                "publicompute use qwen4-35b-a3b"
            } else {
                "publicompute free"
            }),
            "{stderr}"
        );
        assert_eq!(order, expected_order);
    }

    // Failed POST /v1/custom/leave must NOT call agent preference.
    let (result, order) = cli(
        &["free", "--yes"],
        "",
        true,
        vec![
            member("member"),
            post(
                "/v1/custom/leave",
                json!({"expected_room_id":ROOM}),
                409,
                error("room_changed", "old room"),
            ),
        ],
        vec![local.clone()],
    );
    assert!(output(result, false)
        .1
        .contains("custom room changed; run publicompute custom"));
    assert_eq!(order, ["agent status", "GET /v1/custom", "POST /v1/custom/leave"]);

    let (result, order) = cli(
        &["use", "qwen4", "--yes"],
        "",
        true,
        vec![
            member("member"),
            Http {
                path: "/v1/custom/leave",
                body: json!({"expected_room_id":ROOM}),
                reply: Reply::Disconnect,
            },
            outside(),
        ],
        vec![local.clone(), models.clone()],
    );
    assert!(output(result, false)
        .1
        .contains("currently outside a custom room"));
    assert_eq!(
        order,
        [
            "agent status",
            "GET /v1/custom",
            "agent models",
            "POST /v1/custom/leave",
            "GET /v1/custom"
        ]
    );
}

#[test]
fn preference_preflight_blocks_unknown_model_and_paused_switch_before_leaving() {
    let local = (status_request(), status(json!({"room_id":ROOM})));
    let models = (models_request(), local_models());

    // Unknown model is rejected before confirmation or leaving.
    let (result, order) = cli(
        &["use", "missing-model", "--yes"],
        "",
        true,
        vec![member("member")],
        vec![local.clone(), models.clone()],
    );
    assert!(output(result, false)
        .1
        .contains("model missing-model is not available on this agent"));
    assert_eq!(order, ["agent status", "GET /v1/custom", "agent models"]);

    // Paused agent switching away from active model is rejected before leaving.
    let mut paused = status(json!({"room_id":ROOM}));
    paused["status"]["paused"] = json!(true);
    paused["status"]["weights_model"] = json!("other-model");
    paused["status"]["weights_quant"] = json!("Q4_K");
    let (result, order) = cli(
        &["use", "qwen4", "--yes"],
        "",
        true,
        vec![member("member")],
        vec![(status_request(), paused.clone()), models.clone()],
    );
    assert!(output(result, false)
        .1
        .contains("resume the agent before changing models"));
    assert_eq!(order, ["agent status", "GET /v1/custom", "agent models"]);

    // Paused agent switching to a different sha variant is also rejected before leaving.
    let mut paused_sha = status(json!({"room_id":ROOM}));
    paused_sha["status"]["paused"] = json!(true);
    paused_sha["status"]["weights_model"] = json!(QWEN);
    paused_sha["status"]["weights_quant"] = json!("Q4_K");
    let two_variants = (
        models_request(),
        json!({"ok": true, "models": [
            {"id": QWEN, "quant": "Q4_K", "weights_sha256": FP, "loaded": true},
            {"id": QWEN, "quant": "Q4_K", "weights_sha256": KEPT_FP, "loaded": false},
        ]}),
    );
    let (result, order) = cli(
        &["use", "qwen4", "--weights-sha256", &KEPT_FP.to_ascii_uppercase(), "--yes"],
        "",
        true,
        vec![member("member")],
        vec![(status_request(), paused_sha.clone()), two_variants],
    );
    assert!(output(result, false)
        .1
        .contains("resume the agent before changing models"));
    assert_eq!(order, ["agent status", "GET /v1/custom", "agent models"]);

    // Without --weights-sha256, a manifest variant ("available") with a different sha still counts as switching.
    let manifest_upgrade = (
        models_request(),
        json!({"ok": true, "models": [
            {"id": QWEN, "quant": "Q4_K", "weights_sha256": FP, "state": "ready", "loaded": true},
            {"id": QWEN, "quant": "Q4_K", "weights_sha256": KEPT_FP, "state": "available", "loaded": false},
        ]}),
    );
    let (result, order) = cli(
        &["use", "qwen4", "--yes"],
        "",
        true,
        vec![member("member")],
        vec![(status_request(), paused_sha), manifest_upgrade],
    );
    assert!(output(result, false)
        .1
        .contains("resume the agent before changing models"));
    assert_eq!(order, ["agent status", "GET /v1/custom", "agent models"]);

    // update_required blocks both use and free before confirming or leaving.
    let mut blocked = status(json!({"room_id":ROOM}));
    blocked["status"]["update_required"] = json!("agent 0.5.0 required");
    for args in [&["use", "qwen4", "--yes"][..], &["free", "--yes"][..]] {
        let (result, order) = cli(
            args,
            "",
            true,
            vec![member("member")],
            vec![(status_request(), blocked.clone())],
        );
        assert!(output(result, false)
            .1
            .contains("Update required: agent 0.5.0 required"));
        assert_eq!(order, ["agent status", "GET /v1/custom"]);
    }
}

#[test]
fn preference_waits_for_active_custom_download_to_clear_before_setting_preference() {
    let mut downloading = status(json!({"room_id":ROOM}));
    downloading["status"]["custom_download"] = json!({
        "model_id": MODEL,
        "repo": "org/repo",
        "room_id": ROOM,
        "bytes": 1024,
        "total_bytes": 4096,
    });
    let cleared = status(Value::Null);
    // Cover both a download already running at initial status and one that begins during confirmation.
    for initial in [downloading.clone(), status(json!({"room_id":ROOM}))] {
        let (result, order) = cli(
            &["use", "qwen4", "--yes"],
            "",
            true,
            vec![
                member("member"),
                post(
                    "/v1/custom/leave",
                    json!({"expected_room_id":ROOM}),
                    200,
                    json!({"ok":true}),
                ),
            ],
            vec![
                (status_request(), initial),
                (models_request(), local_models()),
                (status_request(), downloading.clone()),
                (status_request(), cleared.clone()),
                (
                    pref(Some(QWEN), None),
                    json!({"ok":true,"state":"downloading","text":"downloading qwen4-35b-a3b"}),
                ),
            ],
        );
        let (stdout, _) = output(result, true);
        assert!(stdout.contains("Model change started") && stdout.contains("Left room"));
        assert_eq!(
            order,
            [
                "agent status",
                "GET /v1/custom",
                "agent models",
                "POST /v1/custom/leave",
                "agent status",
                "agent status",
                "agent preference",
            ]
        );
    }
}

fn catalog(id: &str) -> Http {
    get("/v1/models", json!({"data":[{"id":id,"mode":"OPEN"}]}))
}

fn private_catalog(id: &str) -> Http {
    get(
        "/v1/models",
        json!({"data":[{"id":id,"room_id":ROOM,"mode":"ROOM_E2E_V1","quantization":"Q4_K",
            "weights_sha256":"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8",
            "availability":{"ROOM_E2E_V1":"READY"},"architecture":"qwen4exp"}]}),
    )
}

/// Catalog and membership are read at startup and again before every turn.
fn public_discovery() -> [Http; 2] {
    [catalog(QWEN), outside()]
}

fn chat_body(content: &str) -> Value {
    json!({"model":QWEN, "stream":true, "messages":[{"role":"user","content":content}]})
}

fn public_turn(content: &str, reply: Reply) -> Vec<Http> {
    let mut steps: Vec<Http> = public_discovery().into_iter().chain(public_discovery()).collect();
    steps.push(Http { path: CHAT_PATH, body: chat_body(content), reply });
    steps
}

#[test]
fn chat_explains_known_http_errors_in_english_and_keeps_other_messages() {
    let remote = "message from the server";
    for (status, code, message) in [
        (400, "model_not_chat", "this model does not support chat"),
        (503, "chain_memory_pending", "this model is waiting for memory measurements"),
        (500, "internal_error", "the server could not complete the chat"),
        (503, "network_busy", remote),
    ] {
        let (result, _) = cli(
            &["chat", "--model", QWEN, "question"],
            "",
            true,
            public_turn("question", Reply::Json(status, error(code, remote))),
            vec![],
        );
        let (stdout, stderr) = output(result, false);
        assert!(stdout.is_empty());
        assert!(stderr.contains(code) && stderr.contains(message), "{stderr}");
        assert_eq!(stderr.contains(remote), code == "network_busy", "{stderr}");
    }
}

#[test]
fn chat_stops_on_http_or_sse_refusals_without_retrying() {
    for (status, code, message) in [
        (503, "room_chain_not_ready", "chain is not ready"),
        (403, "model_blocked", "blocked by policy"),
        (403, "room_access_revoked", "access to this custom room was revoked"),
        (401, "unauthorized", "not logged in"),
    ] {
        for sse in [true, false] {
            let error = error(code, TOKEN);
            let reply = if sse {
                Reply::Sse(format!("event: error\ndata: {error}\n\n"))
            } else {
                Reply::Json(status, error)
            };
            let (result, order) = cli(
                &["chat", "--model", QWEN, "question"],
                "",
                true,
                public_turn("question", reply),
                vec![],
            );
            let (stdout, stderr) = output(result, false);
            assert!(stdout.is_empty(), "{stdout}");
            // An error inside a stream is reported as sent, without the friendlier text.
            if code != "unauthorized" {
                assert!(stderr.contains(code) && stderr.contains(message), "{stderr}");
            }
            assert_eq!(order.iter().filter(|step| step.starts_with("POST")).count(), 1);
        }
    }
}

#[test]
fn private_chat_is_disabled_without_a_trusted_key() {
    let (result, order) = cli(
        &["chat", "private question"],
        "",
        true,
        vec![private_catalog(MODEL), member("member")],
        vec![],
    );
    assert!(output(result, false).1.contains("room_disabled"));
    assert_eq!(order, ["GET /v1/models", "GET /v1/custom"]);
}

#[test]
fn chat_distinguishes_catalog_failure_blocked_room_and_public_fallback() {
    let failed = |path| Http {
        path,
        body: Value::Null,
        reply: Reply::Json(503, error("offline", "network unavailable")),
    };
    let missing = Http {
        path: ROOM_PATH,
        body: Value::Null,
        reply: Reply::Json(404, error("unknown_url", "Unknown path.")),
    };
    for steps in [
        vec![failed("/v1/models")],
        vec![catalog(QWEN), failed(ROOM_PATH)],
        vec![catalog(QWEN), missing],
    ] {
        let (result, _) = cli(&["chat", "question"], "", true, steps, vec![]);
        assert!(output(result, false).1.contains("catalog_unavailable"));
    }

    let (result, _) = cli(
        &["chat", "question"],
        "",
        true,
        vec![catalog(QWEN), member("member")],
        vec![],
    );
    assert!(output(result, false).1.contains("model_blocked"));

    let response = "data: {\"choices\":[{\"delta\":{\"content\":\"</think>public\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let not_owner = Http {
        path: ROOM_PATH,
        body: Value::Null,
        reply: Reply::Json(409, error("owner_required", "Link a card first.")),
    };
    let mut steps = vec![catalog(QWEN), not_owner];
    steps.extend(public_discovery());
    steps.push(Http {
        path: CHAT_PATH,
        body: chat_body("question"),
        reply: Reply::Sse(response.into()),
    });
    let (result, _) = cli(
        &["chat", "question"],
        "",
        true,
        steps,
        vec![(status_request(), status(json!({"serving":QWEN})))],
    );
    assert_eq!(output(result, true).0, "public");
}

#[test]
fn standard_use_preserves_variant_flags_and_agent_messages() {
    let sha = "cc".repeat(32);
    let status = (status_request(), status(Value::Null));
    let mut request = pref(Some(QWEN), Some("Q4_K"));
    request["weights_sha256"] = json!(sha);
    for (reply, want, success) in [
        (
            json!({"ok":true,"revision":7}),
            format!("using {QWEN}"),
            true,
        ),
        (
            json!({"ok":true,"state":"switching","text":"switching models"}),
            "switching models".into(),
            true,
        ),
        (
            json!({"ok":true,"state":"downloading","text":"downloading weights"}),
            "downloading weights".into(),
            true,
        ),
        (
            json!({"ok":false,"error":"not_installed","text":"model unavailable"}),
            "model unavailable".into(),
            false,
        ),
    ] {
        let (result, _) = cli(
            &["use", "qwen4", "--weights-sha256", &sha, "--quant", "Q4_K"],
            "",
            false,
            vec![],
            vec![status.clone(), (request.clone(), reply)],
        );
        let (stdout, stderr) = output(result, success);
        if success {
            assert_eq!(stdout.trim(), want);
        } else {
            assert_eq!(stderr.trim(), format!("! {want}"));
        }
    }
}

#[test]
fn a_public_conversation_stops_when_the_account_joins_a_room_with_its_model() {
    let response = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"</think>first answer\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let mut steps = public_turn("first question", Reply::Sse(response.into()));
    steps.extend([private_catalog(QWEN), get(ROOM_PATH, json!({"room": room(QWEN, "member")}))]);
    let (result, order) = cli(
        &["chat", "--model", QWEN],
        "first question\nsecond question\n",
        true,
        steps,
        vec![],
    );
    let (stdout, stderr) = output(result, false);
    assert_eq!(stdout, "first answer");
    assert!(stderr.contains("room_access_revoked"), "{stderr}");
    assert_eq!(order.iter().filter(|step| step.starts_with("POST")).count(), 1);
}

#[test]
fn status_and_join_show_the_limits_and_the_measured_rtt() {
    let (result, _) = cli(
        &["custom"],
        "",
        true,
        vec![member("creator")],
        vec![(status_request(), status(json!({"room_id":ROOM,"detail":"waiting for peers"})))],
    );
    let (stdout, _) = output(result, true);
    for text in [
        "Locality: IT",
        "RTT limit: 60 ms",
        "Minimum VRAM: 0 GiB (recommended 9 GiB)",
        "Estimate: 12.3 tok/s with one user, 7.5 tok/s each with every seat taken",
    ] {
        assert!(stdout.lines().any(|line| line == text), "{text}: {stdout}");
    }

    let (result, _) = cli(
        &["custom", "join", "--code-stdin"],
        &format!("{CODE}\n"),
        true,
        vec![outside(), preview(MODEL)],
        vec![],
    );
    let (stdout, _) = output(result, false);
    assert!(stdout.contains("RTT to room: 42 ms (limit 60 ms)"), "{stdout}");
    assert!(stdout.contains("Minimum VRAM: 8 GiB (recommended 9 GiB)"), "{stdout}");

    // A card or a member offline: the preview warns and joining stays possible.
    let warned = post(
        "/v1/custom/join/preview",
        json!({"code":CODE}),
        200,
        json!({
            "room_id": ROOM, "model": model(MODEL), "estimated_stage_bytes":[1024],
            "ctx_per_slot":32768, "member_count":1, "responsibility":"r",
            "locality": "", "max_rtt_ms": 60, "min_vram_gib": 0, "recommended_min_vram_gib": null,
            "estimate": null, "rtt_ms": null, "rtt_ok": null, "rtt_warning": "Could not measure it.",
        }),
    );
    let (result, _) = cli(&["custom", "join", "--code-stdin"], &format!("{CODE}\n"), true, vec![outside(), warned], vec![]);
    let (stdout, _) = output(result, false);
    assert!(stdout.contains("RTT to room: not measured. Could not measure it."), "{stdout}");
    assert!(stdout.contains("Estimate: n/a") && stdout.contains("(recommended n/a)"), "{stdout}");

    // The server refuses a connection above the limit: its message reaches the user.
    let (result, _) = cli(
        &["custom", "join", "--code-stdin"],
        &format!("{CODE}\n"),
        true,
        vec![
            outside(),
            post("/v1/custom/join/preview", json!({"code":CODE}), 422,
                error("rtt_too_high", "Your connection to this room measures 80 ms, above its limit of 60 ms.")),
        ],
        vec![],
    );
    assert!(output(result, false).1.contains("measures 80 ms, above its limit of 60 ms"));
}

#[test]
fn create_sends_the_limit_flags_and_rejects_bad_values() {
    let mut created = room(MODEL, "creator");
    created["code"] = json!(CODE);
    let (result, _) = cli(
        &["custom", "create", MODEL_URL, "--locality", "it-nord", "--max-rtt", "90", "--min-vram", "12"],
        "",
        true,
        vec![
            outside(),
            post(
                "/v1/custom/rooms",
                json!({"url":MODEL_URL, "locality":"IT-NORD", "max_rtt_ms":90, "min_vram_gib":12}),
                201,
                created.clone(),
            ),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains(CODE) && stdout.contains("RTT limit: 60 ms"), "{stdout}");

    // With --yes the defaults are used: no limit fields, no questions.
    let (result, _) = cli(
        &["custom", "create", MODEL_URL, "--yes"],
        "",
        true,
        vec![outside(), post("/v1/custom/rooms", json!({"url":MODEL_URL}), 201, created)],
        vec![],
    );
    assert!(output(result, true).0.contains(CODE));

    for (flags, message) in [
        (vec!["--max-rtt", "14"], "--max-rtt must be a number from 15 to 150"),
        (vec!["--max-rtt", "151"], "--max-rtt must be a number from 15 to 150"),
        (vec!["--min-vram", "257"], "--min-vram must be a number from 0 to 256"),
        (vec!["--min-vram", "x"], "--min-vram must be a number from 0 to 256"),
        (vec!["--locality", "a b"], "at most 16 letters, digits or dashes"),
        (vec!["--locality", "ABCDEFGHIJKLMNOPQ"], "at most 16 letters, digits or dashes"),
        (vec!["--max-rtt", "30", "--max-rtt", "40"], "--max-rtt must appear once"),
    ] {
        let mut args = vec!["custom", "create", MODEL_URL];
        args.extend(flags);
        let (result, _) = cli(&args, "", true, vec![], vec![]);
        assert!(output(result, false).1.contains(message), "{message}");
    }
}

#[test]
fn limits_command_updates_the_room_of_the_creator() {
    let mut updated = room(MODEL, "creator");
    updated["max_rtt_ms"] = json!(80);
    let (result, order) = cli(
        &["custom", "limits", "--max-rtt", "80"],
        "",
        true,
        vec![
            member("creator"),
            post("/v1/custom/limits", json!({"expected_room_id":ROOM, "max_rtt_ms":80}), 200, updated),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    assert!(stdout.contains("Updated limits") && stdout.contains("RTT limit: 80 ms"), "{stdout}");
    assert_eq!(order, ["GET /v1/custom", "POST /v1/custom/limits"]);

    let (result, _) = cli(&["custom", "limits", "--max-rtt", "80"], "", true, vec![member("member")], vec![]);
    assert!(output(result, false).1.contains("only the room creator"));

    let (result, _) = cli(&["custom", "limits"], "", true, vec![member("creator")], vec![]);
    assert!(output(result, false).1.contains("pass --locality, --max-rtt or --min-vram"));

    let (result, _) = cli(
        &["custom", "limits", "--min-vram", "300"],
        "",
        true,
        vec![],
        vec![],
    );
    assert!(output(result, false).1.contains("--min-vram must be a number from 0 to 256"));

    let (result, _) = cli(
        &["custom", "limits", "--min-vram", "64"],
        "",
        true,
        vec![
            member("creator"),
            post("/v1/custom/limits", json!({"expected_room_id":ROOM, "min_vram_gib":64}), 422,
                error("min_vram_above_creator", "The minimum VRAM (64 GiB) is above the 24 GiB your own cards provide.")),
        ],
        vec![],
    );
    assert!(output(result, false).1.contains("above the 24 GiB your own cards provide"));
}

#[test]
fn use_force_reaches_the_agent_only_when_asked() {
    let status = (status_request(), status(Value::Null));
    let mut forced = pref(Some(QWEN), Some("Q4_K"));
    forced["force"] = json!(true);
    let (result, _) = cli(
        &["use", "qwen4", "--force", "--quant", "Q4_K"],
        "",
        false,
        vec![],
        vec![status.clone(), (forced, json!({"ok":true,"revision":7}))],
    );
    assert_eq!(output(result, true).0.trim(), format!("using {QWEN}"));

    // Without the flag the request carries no `force` key at all.
    let plain = pref(Some(QWEN), Some("Q4_K"));
    assert!(plain.get("force").is_none());
    let (result, _) = cli(
        &["use", "qwen4", "--quant", "Q4_K"],
        "",
        false,
        vec![],
        vec![status, (plain, json!({"ok":true,"revision":7}))],
    );
    output(result, true);
}

#[test]
fn force_is_refused_twice_and_for_free_before_the_agent_is_asked() {
    for args in [&["use", "qwen4", "--force", "--force"][..], &["free", "--force"][..]] {
        let (result, order) = cli(args, "", false, vec![], vec![]);
        output(result, false);
        assert!(order.is_empty());
    }
}

#[test]
fn use_force_is_kept_when_leaving_a_room_and_in_the_retry_command() {
    let local = (status_request(), status(json!({"room_id":ROOM})));
    let empty = (status_request(), status(Value::Null));
    let mut forced = pref(Some(QWEN), None);
    forced["force"] = json!(true);
    for (reply, success) in [
        (json!({"ok":true,"state":"downloading"}), true),
        (json!({"ok":false,"error":"too_soon","text":"wait"}), false),
    ] {
        let (result, _) = cli(
            &["use", "qwen4", "--force", "--api", "API_URL", "--yes"],
            "",
            true,
            vec![
                member("creator"),
                post(
                    "/v1/custom/leave",
                    json!({"expected_room_id":ROOM}),
                    200,
                    json!({"ok":true}),
                ),
            ],
            vec![
                local.clone(),
                (models_request(), local_models()),
                empty.clone(),
                (forced.clone(), reply),
            ],
        );
        let (_, stderr) = output(result, success);
        if !success {
            assert!(
                stderr.contains(&format!("publicompute use {QWEN} --force")),
                "{stderr}"
            );
        }
    }
}

#[test]
fn status_and_join_show_multi_chain_queue_vram_and_regional_warning() {
    let mut current = room(MODEL, "member");
    current["chains"] = json!([
        {"id":"ch-1", "region":"EU", "state":"ready", "stages":2, "seats":4, "busy_seats":1, "in_chain":true},
        {"id":"ch-2", "region":"US\x1b", "state":"downloading", "stages":2, "seats":4, "busy_seats":0}
    ]);
    current["queue"] = json!({
        "total_members": 3,
        "total_nodes": 4,
        "regions": [
            {"region":"EU", "queued_members":2, "queued_nodes":3},
            {"region":"US", "queued_members":1, "queued_nodes":1}
        ],
        "your_position": 2,
        "your_region": "EU",
        "your_region_size": 2
    });
    let (result, _) = cli(
        &["custom"],
        "",
        true,
        vec![get(ROOM_PATH, json!({"room":current}))],
        vec![(status_request(), status(json!({"room_id":ROOM, "detail":"serving"})))],
    );
    let (stdout, _) = output(result, true);
    for text in [
        "Chains (2):",
        "ch-1 [EU]: ready, 2 stages, 1/4 seats (your stage)",
        "ch-2 [US\\u{1b}]: downloading, 2 stages, 0/4 seats",
        "Queue: 3 members (4 cards) — EU: 2 (3 cards), US: 1 (1 card)",
        "Your queue position: #2 of 2 (EU)",
    ] {
        assert!(stdout.contains(text), "{text}: {stdout}");
    }

    let preview_body = json!({
        "room_id": ROOM,
        "model": model(MODEL),
        "estimated_stage_bytes": [8_589_934_592_u64, 8_589_934_592_u64],
        "ctx_per_slot": 65536,
        "member_count": 4,
        "active_chains": 2,
        "regions": ["EU", "US"],
        "queue_len": 1,
        "min_vram_gib": 16,
        "max_rtt_ms": 60,
        "your_vram_gib": 8.0,
        "vram_ok": false,
        "vram_warning": "Below room minimum of 16 GiB.\nYou can still chat.",
        "rtt_ms": null,
        "rtt_warning": "No room member is currently online in your region (US).",
        "responsibility": "Members download from the source.",
    });
    let (result, _) = cli(
        &["custom", "join", "--code-stdin", "--yes"],
        &format!("{CODE}\n"),
        true,
        vec![
            outside(),
            post("/v1/custom/join/preview", json!({"code":CODE}), 200, preview_body),
            post("/v1/custom/join", json!({"code":CODE}), 200, room(MODEL, "member")),
        ],
        vec![],
    );
    let (stdout, _) = output(result, true);
    for text in [
        "Active chains: 2 (EU, US)",
        "Queued members: 1",
        "Your GPU memory: 8 GiB",
        "VRAM warning: Below room minimum of 16 GiB.\\nYou can still chat.",
        "RTT to room: not measured. No room member is currently online in your region (US).",
        "Joined room",
    ] {
        assert!(stdout.contains(text), "{text}: {stdout}");
    }
}
