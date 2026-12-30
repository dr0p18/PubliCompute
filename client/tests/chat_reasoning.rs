use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::net::UnixListener,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use publicompute_proto::room::{
    self, Assignment, FinishReason, Grant, HeadIdentity, Pin, Usage,
};
use ring::{
    rand::SystemRandom,
    signature::{Ed25519KeyPair, KeyPair},
};
use serde_json::{json, Value};

const ROOM: &str = "cr_reasoning";
const QUANT: &str = "Q4_K";
const WEIGHTS: [u8; 32] = [7; 32];

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn chat_room(
    model_id: &str,
    architecture: Option<&str>,
    question: &[&str],
    input: &[u8],
    replies: &[(&[&str], FinishReason)],
) -> (Output, Vec<Value>) {
    let random = SystemRandom::new();
    let signer = Ed25519KeyPair::from_pkcs8(
        Ed25519KeyPair::generate_pkcs8(&random).unwrap().as_ref(),
    )
    .unwrap();
    let head_pkcs8 =
        ring::signature::EcdsaKeyPair::generate_pkcs8(&ring::signature::ECDSA_P256_SHA256_FIXED_SIGNING, &random)
            .unwrap();
    let head = HeadIdentity::from_pkcs8(head_pkcs8.as_ref()).unwrap();
    let pin_b64 = room::to_base64url(signer.public_key().as_ref());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let api = format!("http://{}", listener.local_addr().unwrap());
    let pin = Pin::for_origin(&api, Some(signer.public_key().as_ref().try_into().unwrap())).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("agent.sock");
    let agent = UnixListener::bind(&sock_path).unwrap();
    agent.set_nonblocking(true).unwrap();

    let token = format!("pcn1.node_reasoning.{}.sig", now() + 600);
    let done = AtomicBool::new(false);

    let mut catalog = json!({
        "id": model_id,
        "room_id": ROOM,
        "mode": room::MODE,
        "quantization": QUANT,
        "weights_sha256": room::to_base64url(&WEIGHTS),
        "availability": {"ROOM_E2E_V1": "READY"},
    });
    if let Some(arch) = architecture {
        catalog["architecture"] = json!(arch);
    }
    let room_view = json!({
        "id": ROOM,
        "role": "member",
        "ctx_per_slot": 8192,
        "members": [],
        "model": {
            "id": model_id,
            "kind": "custom",
            "display_name": model_id,
            "architecture": architecture.unwrap_or("llama"),
            "quantization": QUANT,
            "license": "Apache 2.0",
            "total_bytes": 1024,
        },
    });

    thread::scope(|scope| {
        let done_ref = &done;
        let token_ref = &token;
        let agent_thread = scope.spawn(move || {
            while !done_ref.load(Ordering::Relaxed) {
                let Ok((mut peer, _)) = agent.accept() else {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                };
                peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut line = String::new();
                if BufReader::new(&peer).read_line(&mut line).unwrap_or(0) == 0 {
                    continue;
                }
                let req: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(req["op"], "sign_api_token");
                let reply = json!({
                    "ok": true,
                    "token": token_ref,
                    "node_id": "node_reasoning_01",
                    "expires_at": now() + 600,
                });
                let _ = writeln!(peer, "{reply}");
            }
        });

        let server = scope.spawn(move || {
            let mut requests = Vec::new();
            let mut pending: std::collections::HashMap<String, room::HeadSession> =
                std::collections::HashMap::new();
            let deadline = Instant::now() + Duration::from_secs(8);
            while requests.len() < replies.len() {
                let (mut socket, _) = loop {
                    match listener.accept() {
                        Ok(connection) => break connection,
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("test API did not receive a request: {e}"),
                    }
                };
                socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut reader = BufReader::new(&socket);
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let mut size = 0usize;
                let mut auth = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            size = v.trim().parse().unwrap();
                        } else if k.eq_ignore_ascii_case("authorization") {
                            auth = Some(v.trim().to_owned());
                        }
                    }
                }
                assert_eq!(auth.as_deref(), Some(format!("Bearer {token_ref}").as_str()));
                let mut body = vec![0; size];
                if size > 0 {
                    reader.read_exact(&mut body).unwrap();
                }

                let trimmed = request_line.trim();
                match trimmed {
                    "GET /v1/models HTTP/1.1" => {
                        let resp = json!({"data": [catalog]}).to_string();
                        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
                    }
                    "GET /v1/custom HTTP/1.1" => {
                        let resp = json!({"room": room_view}).to_string();
                        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
                    }
                    "POST /v1/custom/turns HTTP/1.1" => {
                        let meta: Value = serde_json::from_slice(&body).unwrap();
                        let turn_id_b64 = meta["turn_id"].as_str().unwrap().to_owned();
                        let turn_id: [u8; 32] = room::from_base64url(&turn_id_b64).unwrap().try_into().unwrap();
                        let client_key: [u8; 65] = room::from_base64url(meta["client_key"].as_str().unwrap()).unwrap().try_into().unwrap();
                        let issued = now();
                        let grant = Grant {
                            turn_id,
                            nonce: [2; 32],
                            lease_id: "lease-1".into(),
                            room_id: ROOM.into(),
                            chain_id: "chain-1".into(),
                            assign_epoch: 1,
                            node_id: "head".into(),
                            identity_key: head.public_key().try_into().unwrap(),
                            model_id: model_id.into(),
                            quantization: QUANT.into(),
                            weights_sha256: WEIGHTS,
                            client_key,
                            class: room::Class::Seat,
                            ctx_per_slot: 8192,
                            max_output: 128,
                            issued_at: issued,
                            start_before: issued + 30,
                            end_before: issued + 120,
                        };
                        let assignment = Assignment {
                            lease_id: &grant.lease_id,
                            room_id: &grant.room_id,
                            chain_id: &grant.chain_id,
                            assign_epoch: grant.assign_epoch,
                            node_id: &grant.node_id,
                            model_id: &grant.model_id,
                            quantization: &grant.quantization,
                            weights_sha256: grant.weights_sha256,
                            ctx_per_slot: grant.ctx_per_slot,
                            max_output: grant.max_output,
                        };
                        let grant_bytes = grant.encode().unwrap();
                        let sig = signer.sign(&grant_bytes);
                        let (hello, head_session) = head
                            .accept(&pin, &assignment, &grant_bytes, sig.as_ref(), issued)
                            .unwrap();
                        pending.insert(turn_id_b64, head_session);
                        let offer = json!({
                            "grant": room::to_base64url(&grant_bytes),
                            "signature": room::to_base64url(sig.as_ref()),
                            "head_key": room::to_base64url(&hello.head_key),
                            "head_signature": room::to_base64url(&hello.head_signature),
                        })
                        .to_string();
                        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{offer}", offer.len()).unwrap();
                    }
                    line if line.starts_with("POST /v1/custom/turns/") && line.ends_with("/stream HTTP/1.1") => {
                        let path = line.split_whitespace().nth(1).unwrap();
                        let turn_id_b64 = path.split('/').nth(4).unwrap();
                        let head_session = pending.remove(turn_id_b64).unwrap();
                        let (req, mut sealer) = head_session.open_request(&body, now()).unwrap();
                        let chat_req = req.ok().unwrap();
                        requests.push(json!({"messages": chat_req.messages}));
                        let (chunks, reason) = replies[requests.len() - 1];
                        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").unwrap();
                        for text in chunks {
                            for rec in sealer.delta(text).unwrap() {
                                write!(socket, "event: room.record\ndata: {}\n\n", room::to_base64url(&rec)).unwrap();
                            }
                        }
                        let end = sealer
                            .finish(reason, Usage { prompt_tokens: 4, completion_tokens: 2, cached_tokens: 0 })
                            .unwrap();
                        write!(socket, "event: room.record\ndata: {}\n\n", room::to_base64url(&end)).unwrap();
                    }
                    other => panic!("unexpected request: {other}"),
                }
            }
            requests
        });

        let mut child = Command::new(env!("CARGO_BIN_EXE_publicompute"))
            .args(["--socket", sock_path.to_str().unwrap(), "chat", "--api", &api, "--model", model_id])
            .args(question)
            .env("PUBLICOMPUTE_ROOM_DEV_PIN", &pin_b64)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        let output = child.wait_with_output().unwrap();
        let requests = server.join().unwrap();
        done.store(true, Ordering::Relaxed);
        agent_thread.join().unwrap();
        (output, requests)
    })
}

#[test]
fn token_limit_during_reasoning_exits_with_status_one() {
    for question in [&["question"][..], &[]] {
        let (output, _) = chat_room(
            "qwen3.6",
            Some("qwen35moe"),
            question,
            b"question\n/exit\n",
            &[(&["private reasoning"], FinishReason::Length)],
        );
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(output.stdout.is_empty());
        assert!(stderr.contains("the token limit was reached during reasoning"), "{stderr}");
        assert!(!stderr.contains("private reasoning"));
    }
}

#[test]
fn an_empty_answer_leaves_no_turn_in_history() {
    let (output, requests) = chat_room(
        "qwen3.6",
        Some("qwen35moe"),
        &[],
        b"first\nsecond\n/exit\n",
        &[
            (&["private reasoning</think>"], FinishReason::Stop),
            (&["other reasoning</think>answer"], FinishReason::Stop),
        ],
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(output.stdout, b"answer");
    assert_eq!(requests[1]["messages"], json!([{"role": "user", "content": "second"}]));
}

#[test]
fn chat_hides_only_reasoning_opened_in_the_prompt_or_stream() {
    let implicit = ["private reasoning", "</th", "ink> answer"];
    let visible = ["an", "swer"];
    for (model_id, arch, chunks) in [
        ("qwen4-35b-a3b", Some("qwen4exp"), &implicit[..]),
        ("m42", Some("llama"), &visible[..]),
        ("m42", Some("llama"), &["<th", "ink>private</th", "ink> answer"][..]),
    ] {
        let (output, _requests) = chat_room(model_id, arch, &["question"], b"", &[(chunks, FinishReason::Stop)]);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(output.stdout, b"answer", "{model_id}");
    }
}
