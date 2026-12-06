#![cfg(unix)]

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::{fs::PermissionsExt, net::UnixStream},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[test]
fn socket_bound_before_engine() {
    starting_socket(true);
}

#[test]
fn socket_is_0600() {
    starting_socket(false);
}

#[test]
fn locked_data_dir_prevents_startup_with_a_different_socket() {
    use rustix::fs::{flock, FlockOperation};

    let dir =
        std::env::temp_dir().join(format!("publicompute-startup-lock-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let owner = fs::File::open(&dir).unwrap();
    flock(&owner, FlockOperation::NonBlockingLockExclusive).unwrap();
    let socket = dir.join("other.sock");
    let output = Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
        .arg("--data-dir")
        .arg(&dir)
        .arg("--ca")
        .arg(dir.join("ca.pem"))
        .arg("--control-socket")
        .arg(&socket)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stdout.contains("lock data-dir") || stderr.contains("lock data-dir"),
        "{stdout}{stderr}"
    );
    assert!(!socket.exists());
    fs::remove_dir_all(dir).unwrap();
}

fn starting_socket(group_access: bool) {
    let dir = std::env::temp_dir().join(format!(
        "publicompute-startup-{}-{group_access}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.gguf");
    assert!(Command::new("mkfifo")
        .arg(&model)
        .status()
        .unwrap()
        .success());
    let ca = dir.join("ca.pem");
    fs::write(
        &ca,
        rcgen::generate_simple_self_signed(vec!["localhost".into()])
            .unwrap()
            .cert
            .pem(),
    )
    .unwrap();
    let data = dir.join("data");
    let mut command = Command::new(env!("CARGO_BIN_EXE_publicompute-agent"));
    command
        .arg("--ca")
        .arg(ca)
        .arg("--data-dir")
        .arg(&data)
        .arg("--model-path")
        .arg(model)
        .args([
            "--engine",
            "llama",
            "--llama-mode",
            "managed",
            "--llama-bin",
            "/missing-llama-server",
        ]);
    let socket = if group_access {
        let socket = dir.join("custom.sock");
        command.arg("--control-socket").arg(&socket);
        socket
    } else {
        data.join("agent.sock")
    };
    let mut agent = command.stdout(Stdio::null()).spawn().unwrap();

    // A FIFO with no writer stalls hashing, and the configured engine cannot start.
    let check = (|| -> anyhow::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            match UnixStream::connect(&socket) {
                Ok(stream) => break stream,
                Err(e) if agent.try_wait()?.is_some() || Instant::now() >= deadline => {
                    return Err(e.into())
                }
                Err(_) => thread::sleep(Duration::from_millis(20)),
            }
        };
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        writeln!(stream, r#"{{"op":"status"}}"#)?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line)?;
        let reply: serde_json::Value = serde_json::from_str(&line)?;
        anyhow::ensure!(reply["status"]["engine"] == "verifying weights", "{reply}");
        let mode = if group_access { 0o660 } else { 0o600 };
        anyhow::ensure!(fs::metadata(&socket)?.permissions().mode() & 0o777 == mode);
        Ok(())
    })();
    let _ = agent.kill();
    agent.wait().unwrap();
    fs::remove_dir_all(dir).unwrap();
    check.unwrap();
}

#[tokio::test]
async fn pause_survives_service_restart_and_is_advertised_before_work() {
    use prost::Message;
    use publicompute_proto::{
        node::{
            coordinator_message, node_message, Availability, CoordinatorMessage, EnrollResult,
            Lease, LeaseRejectReason, Welcome, WorkOffer,
        },
        wire, PROTOCOL_VERSION,
    };
    use tokio::{io::AsyncWriteExt, time::timeout};

    let dir =
        std::env::temp_dir().join(format!("publicompute-pause-startup-{}", std::process::id()));
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    fs::write(
        data.join("network.json"),
        serde_json::json!({
            "download_bits_per_sec": 120_000_000,
            "upload_bits_per_sec": 40_000_000,
            "bandwidth_measured_at": now,
        })
        .to_string(),
    )
    .unwrap();
    let ca = dir.join("ca.pem");
    let (endpoint, fixture) = startup_coordinator(&ca);
    fs::write(data.join("key.pem"), fixture.signing_key.serialize_pem()).unwrap();
    fs::write(
        data.join("identity.bin"),
        EnrollResult {
            node_id: "test-node".into(),
            certificate_chain_der: vec![fixture.cert.der().to_vec()],
            ..Default::default()
        }
        .encode_to_vec(),
    )
    .unwrap();
    let check = timeout(Duration::from_secs(20), async {
        for (availability, command) in [
            (Availability::Idle, Some(true)),
            (Availability::PausedByHost, Some(false)),
            (Availability::Idle, None),
        ] {
            let mut agent = tokio::process::Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
                .arg("--coordinator")
                .arg(endpoint.local_addr().unwrap().to_string())
                .arg("--ca")
                .arg(&ca)
                .arg("--data-dir")
                .arg(&data)
                .args([
                    "--model-id",
                    "test-model",
                    "--weights-sha256",
                    &"00".repeat(32),
                    "--skip-nat-probe",
                ])
                .stdout(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let connection = endpoint.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = connection.accept_bi().await.unwrap();
            let mut incoming = bytes::BytesMut::new();
            let hello = match read_node_message(&mut recv, &mut incoming).await {
                node_message::Body::Hello(hello) => hello,
                other => panic!("expected Hello, got {other:?}"),
            };
            assert_eq!(hello.availability(), availability);
            assert!(hello.hardware.unwrap().network.is_none());

            let mut outgoing = Vec::new();
            wire::encode_frame(
                &CoordinatorMessage {
                    seq: 1,
                    body: Some(coordinator_message::Body::Welcome(Welcome {
                        protocol_version: Some(PROTOCOL_VERSION),
                        min_agent_version: env!("CARGO_PKG_VERSION").into(),
                        heartbeat_interval: Some(prost_types::Duration {
                            seconds: 0,
                            nanos: 100_000_000,
                        }),
                        ..Default::default()
                    })),
                },
                &mut outgoing,
            )
            .unwrap();
            send.write_all(&outgoing).await.unwrap();
            loop {
                if let node_message::Body::Heartbeat(heartbeat) =
                    read_node_message(&mut recv, &mut incoming).await
                {
                    assert_eq!(heartbeat.network.unwrap().upload_bits_per_sec, 40_000_000);
                    break;
                }
            }
            if availability == Availability::PausedByHost {
                outgoing.clear();
                wire::encode_frame(
                    &CoordinatorMessage {
                        seq: 2,
                        body: Some(coordinator_message::Body::WorkOffer(WorkOffer {
                            lease: Some(Lease {
                                lease_id: "in-flight".into(),
                                ..Default::default()
                            }),
                            ..Default::default()
                        })),
                    },
                    &mut outgoing,
                )
                .unwrap();
                send.write_all(&outgoing).await.unwrap();
                loop {
                    match read_node_message(&mut recv, &mut incoming).await {
                        node_message::Body::LeaseReject(reply) => {
                            assert_eq!(reply.lease_id, "in-flight");
                            assert_eq!(reply.reason(), LeaseRejectReason::HostBusy);
                            assert_eq!(reply.detail, "host unavailable");
                            break;
                        }
                        node_message::Body::Heartbeat(_) => {}
                        other => panic!("expected a rejected offer, got {other:?}"),
                    }
                }
            }

            let mut socket = tokio::net::UnixStream::connect(data.join("agent.sock"))
                .await
                .unwrap();
            assert_eq!(
                control_request(&mut socket, serde_json::json!({"op": "status"})).await["status"]
                    ["paused"],
                availability == Availability::PausedByHost
            );
            if let Some(active) = command {
                assert_eq!(
                    control_request(
                        &mut socket,
                        serde_json::json!({"op": "pause", "active": active})
                    )
                    .await["ok"],
                    true
                );
            }
            agent.kill().await.unwrap();
        }
    })
    .await;
    fs::remove_dir_all(dir).unwrap();
    check.expect("timed out waiting for the agent and coordinator");

    async fn read_node_message(
        recv: &mut quinn::RecvStream,
        buf: &mut bytes::BytesMut,
    ) -> node_message::Body {
        use publicompute_proto::node::NodeMessage;
        use tokio::io::AsyncReadExt;

        loop {
            if let Some(msg) = wire::try_decode_frame::<NodeMessage>(buf).unwrap() {
                return msg.body.unwrap();
            }
            assert_ne!(
                recv.read_buf(buf).await.unwrap(),
                0,
                "coordinator stream closed"
            );
        }
    }

    async fn control_request(
        socket: &mut tokio::net::UnixStream,
        request: serde_json::Value,
    ) -> serde_json::Value {
        use tokio::io::{AsyncBufReadExt, BufReader};

        socket
            .write_all(format!("{request}\n").as_bytes())
            .await
            .unwrap();
        let mut line = String::new();
        BufReader::new(socket).read_line(&mut line).await.unwrap();
        serde_json::from_str(&line).unwrap()
    }
}

fn manifest_fingerprint(chosen: &serde_json::Value) -> String {
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    for file in chosen["files"].as_array().unwrap() {
        sha.update(format!("{} {}\n", file["role"].as_str().unwrap(), file["sha256"].as_str().unwrap().to_ascii_lowercase()));
    }
    hex::encode(sha.finalize())
}

fn cache_sparse_weights(models: &std::path::Path, chosen: &serde_json::Value) {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let mut entries = Vec::new();
    for file in chosen["files"].as_array().unwrap() {
        // Sparse files with matching stamps exercise selection without real weights.
        let weights = fs::File::create(models.join(file["file"].as_str().unwrap())).unwrap();
        weights.set_len(file["bytes"].as_u64().unwrap()).unwrap();
        let meta = weights.metadata().unwrap();
        entries.push(serde_json::json!({
            "file": file["file"], "sha256": file["sha256"],
            "stamp": {
                "bytes": meta.len(), "inode": meta.ino(), "device": meta.dev(),
                "mtime_ns": meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
                "ctime_ns": meta.ctime() * 1_000_000_000 + meta.ctime_nsec()
            }
        }));
    }
    let cache = fs::OpenOptions::new().create_new(true).write(true).mode(0o600)
        .open(models.join("verified.json")).unwrap();
    serde_json::to_writer(cache, &entries).unwrap();
}

#[tokio::test]
async fn a_model_switch_exits_75_and_startup_restores_or_falls_back() {
    use serde_json::{json, Value};
    use tokio::{process::Command, time::timeout};

    let dir = std::env::temp_dir().join(format!("publicompute-switch-startup-{}-{:x}", std::process::id(), rand::random::<u64>()));
    let data = dir.join("data");
    let models = data.join("models");
    fs::create_dir_all(&models).unwrap();
    let ca = dir.join("ca.pem");
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    fs::write(&ca, cert.cert.pem()).unwrap();

    let manifest: Vec<Value> = serde_json::from_str(include_str!("../models.json")).unwrap();
    let chosen = &manifest[0];
    let id = chosen["id"].as_str().unwrap();
    let sha = json!(manifest_fingerprint(chosen));
    cache_sparse_weights(&models, chosen);

    let offline = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let spawn = || Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
        .args(["--coordinator", &offline.local_addr().unwrap().to_string(), "--mode", "free"])
        .arg("--data-dir").arg(&data)
        .arg("--ca").arg(&ca)
        .args(["--model-id", "configured", "--weights-sha256", &"11".repeat(32), "--skip-nat-probe"])
        .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();

    let socket = data.join("agent.sock");
    let active = data.join("active-model.json");
    let mut agent = spawn();
    let status = startup_status(&socket, |s| s["engine"] != "verifying weights").await;
    assert!(status["model_error"].is_null());
    assert!(!active.exists());
    let reply = startup_request(&socket, json!({"op":"preference", "mode":"use", "model":id, "weights_sha256":sha})).await;
    assert_eq!(reply["state"], "switching", "{reply}");
    assert_eq!(timeout(Duration::from_secs(5), agent.wait()).await.unwrap().unwrap().code(), Some(75));
    let recorded: Value = serde_json::from_slice(&fs::read(&active).unwrap()).unwrap();
    assert_eq!(recorded["id"], id);
    assert_eq!(recorded["weights_sha256"], sha);
    // Every file of the set is installed at the commit, none is left as a partial.
    assert_eq!(chosen["files"].as_array().unwrap().iter().filter(|f| models.join(f["file"].as_str().unwrap()).is_file()).count(), chosen["files"].as_array().unwrap().len());
    assert!(fs::read_dir(&models).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".agent.part")));

    let mut agent = spawn();
    let status = startup_status(&socket, |s| s["engine"] != "verifying weights").await;
    assert_eq!(status["preference"]["model"], id);
    assert_eq!(status["preference"]["weights_sha256"], sha);
    assert_eq!(status["weights_sha256"], sha);
    assert!(status["model_error"].is_null());
    assert_eq!(startup_request(&socket, json!({"op":"preference","mode":"free"})).await["ok"], true);
    agent.kill().await.unwrap();

    let mut agent = spawn();
    let status = startup_status(&socket, |s| s["engine"] != "verifying weights").await;
    assert_eq!(status["preference"]["mode"], "free");
    agent.kill().await.unwrap();

    fs::remove_file(models.join(chosen["files"][1]["file"].as_str().unwrap())).unwrap();
    for corrupt in [false, true] {
        if corrupt {
            fs::write(&active, b"{").unwrap();
        }
        let mut agent = spawn();
        let status = startup_status(&socket, |s| s["engine"] != "verifying weights").await;
        assert!(status["model_error"].as_str().unwrap().contains("cannot restore the active model"));
        let models = startup_request(&socket, json!({"op":"models"})).await;
        assert_eq!(models["models"][0]["id"], "configured");
        agent.kill().await.unwrap();
    }
    fs::remove_dir_all(dir).unwrap();
}

async fn startup_request(socket: &std::path::Path, value: serde_json::Value) -> serde_json::Value {
    use tokio::{
        io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
        net::UnixStream,
        time::{sleep, timeout},
    };

    let connect = async {
        loop {
            if let Ok(stream) = UnixStream::connect(socket).await {
                return stream;
            }
            sleep(Duration::from_millis(20)).await;
        }
    };
    let mut peer = timeout(Duration::from_secs(5), connect).await.unwrap();
    peer.write_all(format!("{value}\n").as_bytes()).await.unwrap();
    let mut line = String::new();
    timeout(Duration::from_secs(3), BufReader::new(peer).read_line(&mut line)).await.unwrap().unwrap();
    serde_json::from_str(&line).unwrap()
}

async fn startup_status(
    socket: &std::path::Path,
    ready: impl Fn(&serde_json::Value) -> bool,
) -> serde_json::Value {
    use tokio::time::{sleep, timeout};
    timeout(Duration::from_secs(5), async {
        loop {
            let mut reply = startup_request(socket, serde_json::json!({"op":"status"})).await;
            let status = reply["status"].take();
            if ready(&status) {
                return status;
            }
            sleep(Duration::from_millis(20)).await;
        }
    }).await.expect("expected startup status")
}

#[tokio::test]
async fn rejects_canonical_symlink_and_accepts_use_of_the_same_model_for_repair() {
    use serde_json::{json, Value};
    use std::os::unix::fs::symlink;

    let dir = std::env::temp_dir().join(format!("publicompute-canonical-repair-{}-{:x}", std::process::id(), rand::random::<u64>()));
    let models = dir.join("models");
    fs::create_dir_all(&models).unwrap();
    let manifest: Vec<Value> = serde_json::from_str(include_str!("../models.json")).unwrap();
    let chosen = &manifest[0];
    let file = chosen["files"][0]["file"].as_str().unwrap();
    let path = models.join(file);
    let target = dir.join("never-read.gguf");
    assert!(Command::new("mkfifo").arg(&target).status().unwrap().success());
    symlink(&target, &path).unwrap();
    for file in chosen["files"].as_array().unwrap() {
        let name = file["file"].as_str().unwrap();
        fs::File::create(models.join(format!("{name}.agent.part"))).unwrap()
            .set_len(file["bytes"].as_u64().unwrap()).unwrap();
    }

    let mut agent = tokio::process::Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
        .arg("--data-dir").arg(&dir)
        .arg("--ca").arg(dir.join("unused-ca.pem"))
        .arg("--model-path").arg(&path)
        .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();

    let socket = dir.join("agent.sock");
    let status = startup_status(&socket, |s| s["engine"] == "weights error").await;
    assert!(status["model_error"].as_str().unwrap().contains("cannot verify configured model weights"));
    assert!(status["loaded_model"].is_null());
    assert_eq!(status["preference"]["model"], chosen["id"]);
    let reply = startup_request(&socket, json!({"op":"preference", "mode":"use", "model":chosen["id"]})).await;
    assert_eq!(reply["state"], "downloading");
    assert_eq!(reply["missing_bytes"], 0);
    assert_eq!(fs::read_link(&path).unwrap(), target);

    agent.kill().await.unwrap();
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn socket_serves_status_while_active_model_is_hashed_without_cache() {
    use serde_json::{json, Value};

    let dir = std::env::temp_dir().join(format!("publicompute-active-hash-{}-{:x}", std::process::id(), rand::random::<u64>()));
    let models = dir.join("models");
    fs::create_dir_all(&models).unwrap();
    let manifest: Vec<Value> = serde_json::from_str(include_str!("../models.json")).unwrap();
    let chosen = &manifest[0];
    let files = chosen["files"].as_array().unwrap();
    for file in files {
        fs::File::create(models.join(file["file"].as_str().unwrap())).unwrap()
            .set_len(file["bytes"].as_u64().unwrap()).unwrap();
    }
    // Files are hashed in manifest order. Small files ahead of the largest one are marked as already
    // verified, so the agent spends the check hashing the largest file.
    let largest = (0..files.len()).max_by_key(|&i| files[i]["bytes"].as_u64().unwrap()).unwrap();
    let largest_name = files[largest]["file"].as_str().unwrap();
    if largest > 0 {
        use std::os::unix::fs::MetadataExt;
        let ns = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
        let cached: Vec<Value> = files[..largest].iter().map(|f| {
            let meta = fs::metadata(models.join(f["file"].as_str().unwrap())).unwrap();
            json!({"file": f["file"], "sha256": f["sha256"], "stamp": {
                "bytes": meta.len(), "mtime_ns": ns(meta.mtime(), meta.mtime_nsec()), "inode": meta.ino(),
                "device": meta.dev(), "ctime_ns": ns(meta.ctime(), meta.ctime_nsec())}})
        }).collect();
        fs::write(models.join("verified.json"), serde_json::to_string(&cached).unwrap()).unwrap();
        // The agent trusts the cache only when it is private to its user.
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(models.join("verified.json"), fs::Permissions::from_mode(0o600)).unwrap();
    }
    fs::write(dir.join("active-model.json"), json!({
        "id": chosen["id"], "quant": chosen["quant"], "weights_sha256": manifest_fingerprint(chosen)
    }).to_string()).unwrap();
    let mut agent = tokio::process::Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
        .arg("--data-dir").arg(&dir)
        .arg("--ca").arg(dir.join("unused-ca.pem"))
        .args(["--model-id", "configured", "--weights-sha256", &"11".repeat(32)])
        .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();

    let socket = dir.join("agent.sock");
    let check = async {
        for _ in 0..2 {
            let status = startup_request(&socket, json!({"op":"status"})).await;
            assert_eq!(status["status"]["engine"], "verifying weights");
            assert!(status["status"]["loaded_model"].is_null());
        }
    };
    tokio::time::timeout(Duration::from_secs(3), check).await.unwrap();
    let cache = fs::read_to_string(models.join("verified.json")).unwrap_or_default();
    assert!(!cache.contains(largest_name));

    agent.kill().await.unwrap();
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn incompatible_stage_leaves_the_control_socket_open() {
    let dir = std::env::temp_dir().join(format!("publicompute-stage-version-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let stage = dir.join("publicompute-stage");
    fs::write(&stage, "#!/bin/sh\nprintf 'publicompute-stage 0.1.6\\n'\n").unwrap();
    fs::set_permissions(&stage, fs::Permissions::from_mode(0o700)).unwrap();
    let mut agent = tokio::process::Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
        .arg("--data-dir").arg(&dir)
        .arg("--stage-bin").arg(&stage)
        .arg("--ca").arg(dir.join("unused-ca.pem"))
        .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    let reason = format!("{} must be publicompute-stage {}", stage.display(), env!("CARGO_PKG_VERSION"));
    assert_blocked(&dir.join("agent.sock"), &reason).await;
    stop_blocked_agent(&mut agent).await;
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn coordinator_release_rejections_leave_the_control_socket_open() {
    use prost::Message;
    use publicompute_proto::{
        common::{Error, ErrorCode},
        node::{coordinator_message, enroll_server_message, CoordinatorMessage, EnrollResult, EnrollServerMessage},
        wire,
    };
    use tokio::time::timeout;

    for enrolled in [false, true] {
        let dir = std::env::temp_dir().join(format!("publicompute-release-rejection-{}-{enrolled}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let ca = dir.join("ca.pem");
        let (endpoint, fixture) = startup_coordinator(&ca);
        if enrolled {
            fs::write(dir.join("key.pem"), fixture.signing_key.serialize_pem()).unwrap();
            fs::write(dir.join("identity.bin"), EnrollResult {
                node_id: "test-node".into(),
                certificate_chain_der: vec![fixture.cert.der().to_vec()],
                ..Default::default()
            }.encode_to_vec()).unwrap();
        }
        let mut agent = tokio::process::Command::new(env!("CARGO_BIN_EXE_publicompute-agent"))
            .arg("--coordinator").arg(endpoint.local_addr().unwrap().to_string())
            .arg("--data-dir").arg(&dir).arg("--ca").arg(&ca)
            .arg("--skip-nat-probe")
            .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();
        let (code, reason) = if enrolled {
            (ErrorCode::UnsupportedProtocol, "the coordinator does not support this agent protocol")
        } else {
            (ErrorCode::AgentTooOld, "the coordinator requires agent version 99.0.0")
        };
        timeout(Duration::from_secs(5), async {
            let connection = endpoint.accept().await.unwrap().await.unwrap();
            let (mut send, _recv) = connection.accept_bi().await.unwrap();
            let error = Error { code: code as i32, message: reason.into(), ..Default::default() };
            let mut reply = Vec::new();
            if enrolled {
                wire::encode_frame(&CoordinatorMessage {
                    seq: 1, body: Some(coordinator_message::Body::Error(error)),
                }, &mut reply).unwrap();
            } else {
                wire::encode_frame(&EnrollServerMessage {
                    body: Some(enroll_server_message::Body::Error(error)),
                }, &mut reply).unwrap();
            }
            send.write_all(&reply).await.unwrap();
            send.finish().unwrap();
            assert_blocked(&dir.join("agent.sock"), reason).await;
        }).await.expect("expected the rejection on the local control socket");
        assert!(timeout(Duration::from_millis(1200), endpoint.accept()).await.is_err(), "the blocked agent reconnected");
        stop_blocked_agent(&mut agent).await;
        fs::remove_dir_all(dir).unwrap();
    }
}

fn startup_coordinator(ca: &std::path::Path) -> (quinn::Endpoint, rcgen::CertifiedKey<rcgen::KeyPair>) {
    use std::sync::Arc;

    let fixture = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    fs::write(ca, fixture.cert.pem()).unwrap();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(fixture.signing_key.serialize_der());
    let mut tls = rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions().unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![fixture.cert.der().clone()], key.into()).unwrap();
    tls.alpn_protocols = vec![b"publicompute-node/0".to_vec()];
    let server = quinn::ServerConfig::with_crypto(Arc::new(
        quinn::crypto::rustls::QuicServerConfig::try_from(tls).unwrap(),
    ));
    let endpoint = quinn::Endpoint::server(server, "127.0.0.1:0".parse().unwrap()).unwrap();
    (endpoint, fixture)
}

async fn assert_blocked(socket: &std::path::Path, reason: &str) {
    use serde_json::json;

    let status = startup_status(socket, |s| s["update_required"].is_string()).await;
    assert_eq!(status["update_required"], reason);
    assert_eq!(status["engine"], "blocked");
    assert_eq!(status["connected"], false);
    assert_eq!(startup_request(socket, json!({"op":"status"})).await["status"]["update_required"], reason);
    assert_eq!(startup_request(socket, json!({"op":"pause","active":false})).await["error"], "update_required");
}

async fn stop_blocked_agent(agent: &mut tokio::process::Child) {
    use rustix::process::{kill_process, Pid, Signal};
    let pid = Pid::from_raw(agent.id().unwrap() as i32).unwrap();
    kill_process(pid, Signal::TERM).unwrap();
    let status = tokio::time::timeout(Duration::from_secs(5), agent.wait()).await.unwrap().unwrap();
    assert!(status.success(), "{status}");
}

#[tokio::test]
async fn stage_service_starts_free_then_prepares_the_installer_choice() {
    let dir = std::env::temp_dir().join(format!("publicompute-stage-startup-{}", std::process::id()));
    let models = dir.join("models");
    fs::create_dir_all(&models).unwrap();
    let ca = dir.join("ca.pem");
    fs::write(&ca, rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap().cert.pem()).unwrap();
    let offline = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let bin = env!("CARGO_BIN_EXE_publicompute-agent");
    let spawn = || tokio::process::Command::new(bin)
        .arg("--data-dir").arg(&dir)
        .arg("--ca").arg(&ca)
        .args(["--coordinator", &offline.local_addr().unwrap().to_string(), "--skip-nat-probe"])
        .args(["--engine", "stages", "--stage-bin", env!("CARGO_BIN_EXE_fake-stage")])
        .stdout(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    let socket = dir.join("agent.sock");
    let mut agent = spawn();
    let status = startup_status(&socket, |s| s["engine"] == "parked").await;
    assert_eq!(status["preference"]["mode"], "free");
    assert!(status["loaded_model"].is_null());
    assert!(status["download"].is_null());
    agent.kill().await.unwrap();

    let manifest: Vec<serde_json::Value> = serde_json::from_str(include_str!("../models.json")).unwrap();
    let chosen = &manifest[0];
    cache_sparse_weights(&models, chosen);
    assert!(Command::new(bin).arg("--data-dir").arg(&dir)
        .args(["install-preference", "qwen4"]).status().unwrap().success());
    let saved: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("contributo.json")).unwrap()).unwrap();
    let revision = saved["revisione"].as_u64().unwrap();

    let mut agent = spawn();
    let exit = tokio::time::timeout(Duration::from_secs(5), agent.wait()).await.unwrap().unwrap();
    assert_eq!(exit.code(), Some(75));
    let mut agent = spawn();
    let status = startup_status(&socket, |s| s["engine"] == "ready").await;
    assert_eq!(status["preference"]["model"], chosen["id"]);
    assert!(status["preference"]["revision"].as_u64().unwrap() > revision);
    assert!(status["download"].is_null());
    assert_eq!(status["weights_model"], chosen["id"]);
    assert_eq!(status["weights_quant"], chosen["quant"]);
    assert!(status["loaded_model"].is_null());
    assert!(status["loaded_quant"].is_null());
    let catalog = startup_request(&socket, serde_json::json!({"op":"models"})).await;
    assert_eq!(catalog["models"][0]["state"], "weights ready");
    assert_eq!(catalog["models"][0]["loaded"], false);
    let bytes: u64 = chosen["files"].as_array().unwrap().iter().map(|f| f["bytes"].as_u64().unwrap()).sum();
    assert_eq!(catalog["models"][0]["bytes"], bytes);
    agent.kill().await.unwrap();
    fs::remove_dir_all(dir).unwrap();
}
