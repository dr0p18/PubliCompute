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
        .arg("--skip-nat-probe");
    let socket = if group_access {
        let socket = dir.join("custom.sock");
        command.arg("--control-socket").arg(&socket);
        socket
    } else {
        data.join("agent.sock")
    };
    let mut agent = command.stdout(Stdio::null()).spawn().unwrap();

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
        anyhow::ensure!(reply["ok"] == true, "{reply}");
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
                .arg("--skip-nat-probe")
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
