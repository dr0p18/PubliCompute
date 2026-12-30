use super::*;
use crate::stages::{
    room_test_support::RoomWorld,
    tests::{assignment, cfg_test, tempdir},
};
use publicompute_proto::{
    node::{
        stage_status::State,
        work_stream_coordinator_message as wc,
        work_stream_node_message as wn,
        CancelRequest, LeaseReleaseReason, LeaseRevokeReason, MeasurementPing,
        RoomInput, RoomTurn, StageAssign, StageRelease, WorkStreamCoordinatorMessage as WcMsg,
        WorkStreamNodeMessage as WnMsg,
    },
    room::{
        self, ChatRequest, ClientSession, ClientTurn, FinishReason, Grant, Message, Reply,
        ResponseOpener, Role, Selection,
    },
};
use tokio::io::AsyncReadExt;

fn room_node_config(dir: &std::path::Path, world: &RoomWorld, env: Vec<(&str, &str)>) -> (NodeConfig, crate::identity::Identity) {
    let identity = world.node_identity("head-node");
    let mut cfg = cfg_test(dir);
    cfg.ca_path = Some(world.ca_pem.clone());
    cfg.env = env.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
    let stages = Stages::new(cfg);
    world.configure(&stages, &identity);

    let node_cfg = NodeConfig {
        hardware: Default::default(),
        stats: Arc::new(Stats::new(None)),
        disk_dir: dir.to_owned(),
        stages: Some(stages),
        region: String::new(),
        nat_class: String::new(),
        iroh_node_id: String::new(),
        contribution: contributo_prova("room"),
        gpu: Default::default(),
        output: watch::channel(false).1,
        live: crate::control::Live::new(),
    };
    (node_cfg, identity)
}

fn room_assign(world: &RoomWorld, chain: &str, room: &str, epoch: u64) -> StageAssign {
    let mut assign = assignment(chain, epoch, 1, 2, 0);
    assign.room_id = room.into();
    let expires = network::unix_seconds() as i64 + 3600;
    assign.capability = world.sign_capability(
        chain,
        room,
        epoch,
        expires,
        &[("head-node", 0, 10), ("tail-node", 10, -1)],
        &assign.model.as_ref().unwrap().weights_sha256,
    );
    assign
}

struct PreparedTurn {
    turn: ClientTurn,
    grant: Grant,
    offer: WorkOffer,
    grant_bytes: Vec<u8>,
    grant_sig: Vec<u8>,
}

async fn room_node_config_hf(
    dir: &std::path::Path,
    world: &RoomWorld,
    env: Vec<(&str, &str)>,
) -> (NodeConfig, crate::identity::Identity, StageAssign, crate::gguf_partial::tests::HfMock) {
    let hf = crate::gguf_partial::tests::HfMock::layers(Duration::ZERO, crate::gguf_partial::tests::HfReply::Normal).await;
    let cache = crate::custom_cache::CustomCache::open(dir, &dir.join("models"), Duration::from_millis(50), || {})
        .await
        .unwrap();
    let identity = world.node_identity("head-node");
    let mut cfg = cfg_test(dir);
    cfg.ca_path = Some(world.ca_pem.clone());
    cfg.custom_cache = Some(cache);
    cfg.http_client = Some(hf.client());
    cfg.models_dir = dir.join("models");
    cfg.env = env.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
    let stages = Stages::new(cfg);
    world.configure(&stages, &identity);

    let mut assign = assignment("room-chain", 1, 1, 2, 0);
    assign.room_id = "room-1".into();
    assign.model = Some(hf.model.clone());
    assign.custom_source = Some(hf.source.clone());
    let expires = network::unix_seconds() as i64 + 3600;
    assign.capability = world.sign_capability(
        "room-chain",
        "room-1",
        1,
        expires,
        &[("head-node", 0, 10), ("tail-node", 10, -1)],
        &hf.model.weights_sha256,
    );

    let node_cfg = NodeConfig {
        hardware: Default::default(),
        stats: Arc::new(Stats::new(None)),
        disk_dir: dir.to_owned(),
        stages: Some(stages),
        region: String::new(),
        nat_class: String::new(),
        iroh_node_id: String::new(),
        contribution: contributo_prova("room"),
        gpu: Default::default(),
        output: watch::channel(false).1,
        live: crate::control::Live::new(),
    };
    (node_cfg, identity, assign, hf)
}

fn make_room_offer_for(
    world: &RoomWorld,
    identity: &crate::identity::Identity,
    model: &ModelRef,
    lease_id: &str,
    nonce: [u8; 32],
    now: u64,
    owner: Vec<u8>,
    member_key: Vec<u8>,
) -> PreparedTurn {
    let sha: [u8; 32] = model.weights_sha256.as_slice().try_into().unwrap();
    let selection = Selection {
        room_id: "room-1".into(),
        model_id: model.model_id.clone(),
        quantization: model.quantization.clone(),
        weights_sha256: sha,
    };
    let turn = ClientTurn::new(world.pin(), selection).unwrap();
    let res: serde_json::Value = serde_json::from_str(&turn.reservation().unwrap()).unwrap();
    let client_key: room::PublicKey = room::from_base64url(res["client_key"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let grant = Grant {
        turn_id: *turn.turn_id(),
        nonce,
        lease_id: lease_id.into(),
        room_id: "room-1".into(),
        chain_id: "room-chain".into(),
        assign_epoch: 1,
        node_id: identity.node_id.clone(),
        identity_key: identity.room_signer().unwrap().public_key().try_into().unwrap(),
        model_id: model.model_id.clone(),
        quantization: model.quantization.clone(),
        weights_sha256: sha,
        client_key,
        class: room::Class::Seat,
        ctx_per_slot: 512,
        max_output: 256,
        issued_at: now,
        start_before: now + 30,
        end_before: now + 300,
    };
    let (grant_bytes, grant_sig) = world.sign_grant(&grant);
    let offer = WorkOffer {
        lease: Some(Lease {
            lease_id: lease_id.into(),
            expires_at: Some(Timestamp::from(std::time::SystemTime::now() + Duration::from_secs(60))),
            renew_interval: None,
        }),
        model: Some(model.clone()),
        task: Some(work_offer::Task::RoomTurn(RoomTurn {
            grant: grant_bytes.clone(),
            signature: grant_sig.clone(),
            affinity_owner: owner,
            member_key,
        })),
    };
    PreparedTurn {
        turn,
        grant,
        offer,
        grant_bytes,
        grant_sig,
    }
}

fn make_room_offer(
    world: &RoomWorld,
    identity: &crate::identity::Identity,
    lease_id: &str,
    nonce: [u8; 32],
    now: u64,
    owner: Vec<u8>,
    member_key: Vec<u8>,
) -> PreparedTurn {
    let model = ModelRef { model_id: "m".into(), quantization: "q".into(), weights_sha256: vec![7; 32] };
    make_room_offer_for(world, identity, &model, lease_id, nonce, now, owner, member_key)
}

struct RoomPeer {
    peer: Finta,
    seen: Vec<node_message::Body>,
}

impl RoomPeer {
    fn new(peer: Finta) -> Self {
        Self { peer, seen: Vec::new() }
    }

    async fn manda(&mut self, b: coordinator_message::Body) {
        self.peer.manda(b).await;
    }

    async fn attendi<T>(&mut self, ms: u64, mut f: impl FnMut(&node_message::Body) -> Option<T>) -> Option<T> {
        if let Some(idx) = self.seen.iter().position(|b| f(b).is_some()) {
            let msg = self.seen.remove(idx);
            return f(&msg);
        }
        let done = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < done {
            let resto = done.saturating_duration_since(Instant::now()).as_millis() as u64;
            let b = self.peer.read(resto.max(1)).await?;
            if let Some(t) = f(&b) {
                return Some(t);
            }
            self.seen.push(b);
        }
        None
    }

    async fn stage(&mut self, want: State) -> StageStatus {
        self.attendi(7000, |msg| match msg {
            node_message::Body::StageStatus(status) if status.state() == want => Some(status.clone()),
            _ => None,
        })
        .await
        .unwrap_or_else(|| panic!("missing stage status {want:?}"))
    }

    async fn accept_chat(&mut self, offer: WorkOffer) {
        let lease_id = offer.lease.as_ref().unwrap().lease_id.clone();
        self.manda(coordinator_message::Body::WorkOffer(offer)).await;
        self.attendi(3000, |msg| match msg {
            node_message::Body::LeaseAccept(accept) if accept.lease_id == lease_id => Some(()),
            node_message::Body::LeaseReject(reject) => panic!("chat rejected: {reject:?}"),
            _ => None,
        })
        .await
        .expect("chat offer accepted");
    }

    async fn open_room(
        &mut self,
        prepared: PreparedTurn,
        now: u64,
    ) -> (quinn::SendStream, FrameReader, ClientSession, Vec<u8>) {
        let lease_id = prepared.grant.lease_id.clone();
        self.accept_chat(prepared.offer).await;
        self.manda(coordinator_message::Body::LeaseUpdate(
            publicompute_proto::node::LeaseUpdate {
                lease_id: lease_id.clone(),
                status: Some(lease_update::Status::RenewedUntil(Timestamp::from(
                    std::time::SystemTime::now() + Duration::from_secs(60),
                ))),
            },
        ))
        .await;
        let (send, recv) = tokio::time::timeout(Duration::from_secs(5), self.peer._server.accept_bi())
            .await
            .unwrap()
            .unwrap();
        let mut reader = FrameReader::new(recv);
        let open: WnMsg = reader.read().await.unwrap().unwrap();
        assert!(matches!(open.body, Some(wn::Body::Open(o)) if o.lease_id == lease_id));
        let ready: WnMsg = reader.read().await.unwrap().unwrap();
        let Some(wn::Body::RoomReady(ready)) = ready.body else {
            panic!("expected RoomReady, got {ready:?}");
        };
        let verify_json = serde_json::to_vec(&serde_json::json!({
            "grant": room::to_base64url(&prepared.grant_bytes),
            "signature": room::to_base64url(&prepared.grant_sig),
            "head_key": room::to_base64url(&ready.head_key),
            "head_signature": room::to_base64url(&ready.head_signature),
        }))
        .unwrap();
        let session = prepared.turn.verify(&verify_json, now).unwrap();
        (send, reader, session, ready.head_key)
    }

    async fn shutdown(self) -> SessionEnd {
        self.peer.stop_tx.send(true).unwrap();
        self.peer.done().await
    }
}

async fn accept_and_open_room(
    peer: &mut Finta,
    prepared: PreparedTurn,
    now: u64,
) -> (quinn::SendStream, FrameReader, ClientSession, Vec<u8>) {
    let lease_id = prepared.grant.lease_id.clone();
    peer.accept_chat(prepared.offer).await;
    peer.manda(coordinator_message::Body::LeaseUpdate(
        publicompute_proto::node::LeaseUpdate {
            lease_id: lease_id.clone(),
            status: Some(lease_update::Status::RenewedUntil(Timestamp::from(
                std::time::SystemTime::now() + Duration::from_secs(60),
            ))),
        },
    ))
    .await;
    let (send, recv) = tokio::time::timeout(Duration::from_secs(5), peer._server.accept_bi())
        .await
        .unwrap()
        .unwrap();
    let mut reader = FrameReader::new(recv);
    let open: WnMsg = reader.read().await.unwrap().unwrap();
    assert!(matches!(open.body, Some(wn::Body::Open(o)) if o.lease_id == lease_id));
    let ready: WnMsg = reader.read().await.unwrap().unwrap();
    let Some(wn::Body::RoomReady(ready)) = ready.body else {
        panic!("expected RoomReady, got {ready:?}");
    };
    let verify_json = serde_json::to_vec(&serde_json::json!({
        "grant": room::to_base64url(&prepared.grant_bytes),
        "signature": room::to_base64url(&prepared.grant_sig),
        "head_key": room::to_base64url(&ready.head_key),
        "head_signature": room::to_base64url(&ready.head_signature),
    }))
    .unwrap();
    let session = prepared.turn.verify(&verify_json, now).unwrap();
    (send, reader, session, ready.head_key)
}

async fn send_room_input_chunks(send: &mut quinn::SendStream, record: &[u8], chunk_size: usize) {
    let total = record.len() as u32;
    let mut offset = 0usize;
    for chunk in record.chunks(chunk_size) {
        framed::write(
            send,
            &WcMsg {
                body: Some(wc::Body::RoomInput(RoomInput {
                    offset: offset as u32,
                    total,
                    data: chunk.to_vec(),
                })),
            },
        )
        .await
        .unwrap();
        offset += chunk.len();
    }
}

async fn read_room_response(
    _send: &mut quinn::SendStream,
    reader: &mut FrameReader,
    opener: &mut ResponseOpener,
) -> (Vec<publicompute_proto::common::SlotTaken>, String, Reply, publicompute_proto::node::RoomEnd) {
    let mut slots = Vec::new();
    let mut text = String::new();
    let (terminal, end) = loop {
        let msg: WnMsg = reader.read().await.unwrap().expect("expected room message");
        match msg.body {
            Some(wn::Body::SlotTaken(taken)) => slots.push(taken),
            Some(wn::Body::RoomRecord(rec)) => {
                let Reply::Delta(delta) = opener.open(&rec.record).unwrap() else {
                    panic!("expected encrypted delta record");
                };
                text.push_str(&delta);
            }
            Some(wn::Body::RoomEnd(end)) => {
                let reply = opener.open(&end.record).unwrap();
                break (reply, end);
            }
            other => panic!("unexpected room work stream message: {other:?}"),
        }
    };
    let complete: WnMsg = reader.read().await.unwrap().expect("expected LeaseComplete");
    assert!(matches!(complete.body, Some(wn::Body::LeaseComplete(_))));
    (slots, text, terminal, end)
}

#[tokio::test]
async fn room_round_trip_with_fake_stage_recovers_text_usage_and_slot_report() {
    let dir = tempdir("room-round-trip");
    let world = RoomWorld::new(&dir);
    let (cfg, identity, assign, hf) = room_node_config_hf(
        &dir,
        &world,
        vec![("FAKE_STAGE_ROOM_ADMISSION", "1"), ("FAKE_STAGE_TOKEN_DELAY_MS", "10")],
    )
    .await;
    let plain_offer = WorkOffer {
        lease: Some(Lease { lease_id: "L-plain".into(), ..Default::default() }),
        model: assign.model.clone(),
        task: None,
    };
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
    assert!(peer.hello.features.contains(&(AgentFeature::RoomE2eV1 as i32)));

    peer.manda(coordinator_message::Body::StageAssign(assign.clone())).await;
    peer.stage(State::Ready).await;

    // Plaintext ChatTask must be rejected with empty detail on a room stage.
    peer.manda(coordinator_message::Body::WorkOffer(plain_offer)).await;
    let reject = peer
        .attendi(3000, |body| match body {
            node_message::Body::LeaseReject(r) => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!((reject.reason(), reject.detail.as_str()), (LeaseRejectReason::HostBusy, ""));

    // Full ROOM_E2E_V1 turn with chunked RoomInput and encrypted deltas + RoomEnd.
    let now = network::unix_seconds();
    let prepared = make_room_offer_for(&world, &identity, &hf.model, "L1", [10; 32], now, vec![1; 16], vec![2; 16]);
    let replay_offer = prepared.offer.clone();
    let (mut send, mut reader, session, _) = accept_and_open_room(&mut peer, prepared, now).await;
    let req = ChatRequest {
        messages: vec![
            Message { role: Role::Developer, content: "be concise".into() },
            Message { role: Role::User, content: "ciao".into() },
        ],
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: Some(0),
        max_tokens: Some(16),
        stop: None,
    };
    let (record, mut opener) = session.seal_request(&req, now).unwrap();
    send_room_input_chunks(&mut send, &record, 32).await;

    let (slots, text, terminal, end) = read_room_response(&mut send, &mut reader, &mut opener).await;
    opener.complete().unwrap();
    assert_eq!(text, "Ciao \u{e8} un test");
    assert!(end.success);
    assert_eq!(slots.len(), 1);
    let report = end.slot_report.unwrap();
    assert_eq!((report.slot, report.generation, report.parked), (slots[0].slot, slots[0].generation, true));
    let end_usage = end.usage.unwrap();
    assert_eq!(end_usage.completion_tokens, 5);
    assert_eq!(end_usage.prompt_tokens, "be concise".len() as u32 + "ciao".len() as u32);
    match terminal {
        Reply::Final { finish_reason, usage } => {
            assert_eq!(finish_reason, FinishReason::Stop);
            assert_eq!(usage.prompt_tokens, end_usage.prompt_tokens);
            assert_eq!(usage.completion_tokens, end_usage.completion_tokens);
            assert_eq!(usage.cached_tokens, end_usage.cached_prompt_tokens);
        }
        _ => panic!("expected Final reply"),
    }

    // Replaying the same grant nonce after completion is refused with empty detail.
    let mut replay = replay_offer;
    replay.lease.as_mut().unwrap().lease_id = "L1-replay".into();
    peer.manda(coordinator_message::Body::WorkOffer(replay)).await;
    let reject = peer
        .attendi(3000, |body| match body {
            node_message::Body::LeaseReject(r) if r.lease_id == "L1-replay" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!((reject.reason(), reject.detail.as_str()), (LeaseRejectReason::HostBusy, ""));

    peer.manda(coordinator_message::Body::StageRelease(StageRelease {
        chain_id: "room-chain".into(),
        assign_epoch: 1,
        reason: "done".into(),
    }))
    .await;
    peer.stage(State::Stopped).await;
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}

/// Derive the room request/response keys from the client's ephemeral key
/// so tests can seal non-canonical JSON payloads.
struct TestRoomCrypto {
    transcript: [u8; 32],
    req_key: [u8; 32],
    resp_key: [u8; 32],
}

impl TestRoomCrypto {
    fn derive(
        client_private: ring::agreement::EphemeralPrivateKey,
        grant_bytes: &[u8],
        grant_sig: &[u8],
        head_key: &[u8],
    ) -> Self {
        use ring::{agreement, digest, hkdf};
        let mut ctx = digest::Context::new(&digest::SHA256);
        for part in [b"publicompute/room/handshake/1".as_slice(), grant_bytes, grant_sig, head_key] {
            ctx.update(part);
        }
        let mut transcript = [0u8; 32];
        transcript.copy_from_slice(ctx.finish().as_ref());
        let peer = agreement::UnparsedPublicKey::new(&agreement::ECDH_P256, head_key);
        let (req_key, resp_key) = agreement::agree_ephemeral(client_private, &peer, |shared| {
            let secret = hkdf::Salt::new(hkdf::HKDF_SHA256, &transcript).extract(shared);
            let expand = |label: &[u8]| {
                let mut key = [0u8; 32];
                secret.expand(&[label], hkdf::HKDF_SHA256).unwrap().fill(&mut key).unwrap();
                key
            };
            (expand(b"publicompute/room/request/1"), expand(b"publicompute/room/response/1"))
        })
        .unwrap();
        Self { transcript, req_key, resp_key }
    }

    fn seal_raw(&self, plaintext: &[u8]) -> Vec<u8> {
        use ring::aead;
        let cipher = aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, &self.req_key).unwrap());
        let mut record = vec![1u8];
        record.extend_from_slice(&0u64.to_be_bytes());
        record.extend_from_slice(&(plaintext.len() as u32).to_be_bytes());
        let aad = [self.transcript.as_slice(), &record].concat();
        let mut body = plaintext.to_vec();
        cipher
            .seal_in_place_append_tag(aead::Nonce::assume_unique_for_key([0u8; 12]), aead::Aad::from(aad), &mut body)
            .unwrap();
        record.extend_from_slice(&body);
        record
    }

    fn open_response(&self, seq: u64, record: &[u8]) -> Vec<u8> {
        use ring::aead;
        let cipher = aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, &self.resp_key).unwrap());
        let (header, body) = record.split_at(room::HEADER_LEN);
        let aad = [self.transcript.as_slice(), header].concat();
        let mut nonce = [0u8; 12];
        nonce[4..].copy_from_slice(&seq.to_be_bytes());
        let mut buf = body.to_vec();
        let plain = cipher
            .open_in_place(aead::Nonce::assume_unique_for_key(nonce), aead::Aad::from(aad), &mut buf)
            .unwrap();
        plain.to_vec()
    }
}

#[tokio::test]
async fn room_duplicate_json_keys_return_encrypted_invalid_request() {
    let dir = tempdir("room-dup-json");
    let world = RoomWorld::new(&dir);
    let (cfg, identity) = room_node_config(&dir, &world, vec![]);
    let assign = room_assign(&world, "room-chain", "room-1", 1);
    let mut head_side = world.install_duplex_head(cfg.stages.as_ref().unwrap(), &assign);

    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;

    let now = network::unix_seconds();
    let client_priv = ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::ECDH_P256, &ring::rand::SystemRandom::new()).unwrap();
    let client_pub: room::PublicKey = client_priv.compute_public_key().unwrap().as_ref().try_into().unwrap();
    let mut prepared = make_room_offer(&world, &identity, "L-dup", [21; 32], now, vec![], vec![]);
    prepared.grant.client_key = client_pub;
    let (grant_bytes, grant_sig) = world.sign_grant(&prepared.grant);
    let Some(work_offer::Task::RoomTurn(ref mut rt)) = prepared.offer.task else { unreachable!() };
    rt.grant = grant_bytes.clone();
    rt.signature = grant_sig.clone();

    peer.accept_chat(prepared.offer).await;
    peer.manda(coordinator_message::Body::LeaseUpdate(
        publicompute_proto::node::LeaseUpdate {
            lease_id: "L-dup".into(),
            status: Some(lease_update::Status::RenewedUntil(Timestamp::from(
                std::time::SystemTime::now() + Duration::from_secs(60),
            ))),
        },
    ))
    .await;
    let (mut send, recv) = tokio::time::timeout(Duration::from_secs(5), peer._server.accept_bi())
        .await
        .unwrap()
        .unwrap();
    let mut reader = FrameReader::new(recv);
    let _: WnMsg = reader.read().await.unwrap().unwrap();
    let Some(wn::Body::RoomReady(ready)) = reader.read::<WnMsg>().await.unwrap().unwrap().body else {
        panic!("expected RoomReady");
    };

    let crypto = TestRoomCrypto::derive(client_priv, &grant_bytes, &grant_sig, &ready.head_key);
    let dup_json = br#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.5,"temperature":0.6}"#;
    let record = crypto.seal_raw(dup_json);
    send_room_input_chunks(&mut send, &record, 64).await;

    let Some(wn::Body::RoomEnd(end)) = reader.read::<WnMsg>().await.unwrap().unwrap().body else {
        panic!("expected RoomEnd");
    };
    assert!(!end.success && end.usage.is_none());
    assert_eq!(end.record[0], 4);
    let plain: serde_json::Value = serde_json::from_slice(&crypto.open_response(0, &end.record)).unwrap();
    assert_eq!(plain, serde_json::json!({"code": "invalid_request"}));

    // Confirm the head stage never received a request.
    let mut buf = [0u8; 64];
    assert!(tokio::time::timeout(Duration::from_millis(80), head_side.read(&mut buf)).await.is_err());

    let complete: WnMsg = reader.read().await.unwrap().unwrap();
    assert!(matches!(complete.body, Some(wn::Body::LeaseComplete(_))));
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}

#[tokio::test]
async fn room_corrupt_gcm_tag_and_bad_fragments_reject_without_engine() {
    let dir = tempdir("room-bad-input");
    let world = RoomWorld::new(&dir);
    let (cfg, identity) = room_node_config(&dir, &world, vec![]);
    let assign = room_assign(&world, "room-chain", "room-1", 1);
    let mut head_side = world.install_duplex_head(cfg.stages.as_ref().unwrap(), &assign);

    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
    let now = network::unix_seconds();

    // 1. Corrupted GCM tag.
    let prepared = make_room_offer(&world, &identity, "L-gcm", [31; 32], now, vec![], vec![]);
    let mut replay_gcm = prepared.offer.clone();
    let (mut send, mut reader, session, _) = accept_and_open_room(&mut peer, prepared, now).await;
    let (mut record, _) = session
        .seal_request(
            &ChatRequest {
                messages: vec![Message { role: Role::User, content: "secret".into() }],
                temperature: None,
                top_p: None,
                top_k: None,
                max_tokens: None,
                stop: None,
            },
            now,
        )
        .unwrap();
    *record.last_mut().unwrap() ^= 0xff;
    send_room_input_chunks(&mut send, &record, 1024).await;
    assert!(reader.read::<WnMsg>().await.is_err() || reader.read::<WnMsg>().await.ok().flatten().is_none());
    let release = peer
        .attendi(3000, |body| match body {
            node_message::Body::LeaseRelease(r) if r.lease_id == "L-gcm" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(release.reason(), LeaseReleaseReason::Cancelled);

    // Replaying the nonce after GCM failure must still be rejected.
    replay_gcm.lease.as_mut().unwrap().lease_id = "L-gcm-replay".into();
    peer.manda(coordinator_message::Body::WorkOffer(replay_gcm)).await;
    let reject = peer
        .attendi(3000, |body| match body {
            node_message::Body::LeaseReject(r) if r.lease_id == "L-gcm-replay" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(reject.reason(), LeaseRejectReason::HostBusy);

    // 2. Out-of-order and oversize RoomInput fragments.
    for (idx, bad_msg) in [
        WcMsg {
            body: Some(wc::Body::RoomInput(RoomInput {
                offset: 1,
                total: 64,
                data: vec![1; 16],
            })),
        },
        WcMsg {
            body: Some(wc::Body::RoomInput(RoomInput {
                offset: 0,
                total: (33 << 10),
                data: vec![1; (32 << 10) + 128],
            })),
        },
    ]
    .into_iter()
    .enumerate()
    {
        let lease_id = format!("L-frag-{idx}");
        let prepared = make_room_offer(&world, &identity, &lease_id, [32 + idx as u8; 32], now, vec![], vec![]);
        let (mut send, mut reader, _session, _) = accept_and_open_room(&mut peer, prepared, now).await;
        let _ = framed::write(&mut send, &bad_msg).await;
        let _ = reader.read::<WnMsg>().await;
        let release = peer
            .attendi(3000, |body| match body {
                node_message::Body::LeaseRelease(r) if r.lease_id == lease_id => Some(r.clone()),
                _ => None,
            })
            .await
            .unwrap();
        assert_eq!(release.reason(), LeaseReleaseReason::Cancelled);
    }

    let mut buf = [0u8; 64];
    assert!(tokio::time::timeout(Duration::from_millis(80), head_side.read(&mut buf)).await.is_err());
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}

#[tokio::test]
async fn room_cancel_during_upload_and_decode_releases_slot_and_blocks_replay() {
    let dir = tempdir("room-cancel");
    let world = RoomWorld::new(&dir);
    let (cfg, identity, assign, hf) = room_node_config_hf(
        &dir,
        &world,
        vec![("FAKE_STAGE_ROOM_ADMISSION", "1"), ("FAKE_STAGE_TOKEN_DELAY_MS", "25")],
    )
    .await;
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 200);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;

    peer.manda(coordinator_message::Body::StageAssign(assign)).await;
    peer.stage(State::Ready).await;
    let now = network::unix_seconds();

    // 1. CancelRequest during upload before RoomInput completes.
    let prep_up = make_room_offer_for(&world, &identity, &hf.model, "L-up-cancel", [41; 32], now, vec![], vec![]);
    let mut replay_up = prep_up.offer.clone();
    let (mut send_up, _reader_up, _sess_up, _) = accept_and_open_room(&mut peer, prep_up, now).await;
    framed::write(
        &mut send_up,
        &WcMsg { body: Some(wc::Body::CancelRequest(CancelRequest { request_id: String::new() })) },
    )
    .await
    .unwrap();
    let rel = peer
        .attendi(3000, |b| match b {
            node_message::Body::LeaseRelease(r) if r.lease_id == "L-up-cancel" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rel.reason(), LeaseReleaseReason::Cancelled);
    assert!(rel.slot_report.is_none());

    replay_up.lease.as_mut().unwrap().lease_id = "L-up-replay".into();
    peer.manda(coordinator_message::Body::WorkOffer(replay_up)).await;
    let rej = peer
        .attendi(3000, |b| match b {
            node_message::Body::LeaseReject(r) if r.lease_id == "L-up-replay" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rej.reason(), LeaseRejectReason::HostBusy);

    // 2. CancelRequest during decode stops the head and releases its slot.
    let prep_dec = make_room_offer_for(&world, &identity, &hf.model, "L-dec-cancel", [42; 32], now, vec![1; 16], vec![]);
    let (mut send_dec, mut reader_dec, sess_dec, _) = accept_and_open_room(&mut peer, prep_dec, now).await;
    let (record, _) = sess_dec
        .seal_request(
            &ChatRequest {
                messages: vec![Message { role: Role::User, content: "blocca".into() }],
                temperature: None,
                top_p: None,
                top_k: None,
                max_tokens: None,
                stop: None,
            },
            now,
        )
        .unwrap();
    send_room_input_chunks(&mut send_dec, &record, 1024).await;
    let Some(wn::Body::SlotTaken(taken)) = reader_dec.read::<WnMsg>().await.unwrap().unwrap().body else {
        panic!("expected SlotTaken");
    };
    framed::write(
        &mut send_dec,
        &WcMsg { body: Some(wc::Body::CancelRequest(CancelRequest { request_id: String::new() })) },
    )
    .await
    .unwrap();
    let rel = peer
        .attendi(3000, |b| match b {
            node_message::Body::LeaseRelease(r) if r.lease_id == "L-dec-cancel" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rel.reason(), LeaseReleaseReason::Cancelled);
    let report = rel.slot_report.unwrap();
    assert_eq!((report.slot, report.generation), (taken.slot, taken.generation));

    // 3. LeaseUpdate::Revoked on control stream during decode stops the head, omits from heartbeats, and blocks replay.
    let prep_rev = make_room_offer_for(&world, &identity, &hf.model, "L-rev-cancel", [43; 32], now, vec![1; 16], vec![]);
    let mut replay_rev = prep_rev.offer.clone();
    let (mut send_rev, mut reader_rev, sess_rev, _) = accept_and_open_room(&mut peer, prep_rev, now).await;
    let (record, _) = sess_rev
        .seal_request(
            &ChatRequest {
                messages: vec![Message { role: Role::User, content: "blocca".into() }],
                temperature: None,
                top_p: None,
                top_k: None,
                max_tokens: None,
                stop: None,
            },
            now,
        )
        .unwrap();
    send_room_input_chunks(&mut send_rev, &record, 1024).await;
    let Some(wn::Body::SlotTaken(taken2)) = reader_rev.read::<WnMsg>().await.unwrap().unwrap().body else {
        panic!("expected SlotTaken");
    };
    peer.manda(coordinator_message::Body::LeaseUpdate(
        publicompute_proto::node::LeaseUpdate {
            lease_id: "L-rev-cancel".into(),
            status: Some(lease_update::Status::Revoked(LeaseRevokeReason::Cancelled as i32)),
        },
    ))
    .await;
    let rel2 = peer
        .attendi(3000, |b| match b {
            node_message::Body::LeaseRelease(r) if r.lease_id == "L-rev-cancel" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rel2.reason(), LeaseReleaseReason::Cancelled);
    assert_eq!(rel2.slot_report.unwrap().generation, taken2.generation);

    replay_rev.lease.as_mut().unwrap().lease_id = "L-rev-replay".into();
    peer.manda(coordinator_message::Body::WorkOffer(replay_rev)).await;
    let rej2 = peer
        .attendi(3000, |b| match b {
            node_message::Body::LeaseReject(r) if r.lease_id == "L-rev-replay" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rej2.reason(), LeaseRejectReason::HostBusy);

    peer.manda(coordinator_message::Body::StageRelease(StageRelease {
        chain_id: "room-chain".into(),
        assign_epoch: 1,
        reason: "done".into(),
    }))
    .await;
    peer.stage(State::Stopped).await;
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}

#[tokio::test]
async fn room_saturation_cancels_only_stalled_lease_while_concurrent_lease_and_control_proceed() {
    let dir = tempdir("room-backpressure");
    let world = RoomWorld::new(&dir);
    let (cfg, identity, assign, hf) = room_node_config_hf(
        &dir,
        &world,
        vec![("FAKE_STAGE_ROOM_ADMISSION", "1"), ("FAKE_STAGE_TOKEN_DELAY_MS", "20")],
    )
    .await;
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (finta, _) = Finta::start_with_window(cfg, welcome_msg, Some(1024)).await;
    let mut peer = RoomPeer::new(finta);

    peer.manda(coordinator_message::Body::StageAssign(assign)).await;
    peer.stage(State::Ready).await;
    let now = network::unix_seconds();

    // Start stalled/flooding lease L-flood and stop reading its stream after RoomReady.
    let prep_flood = make_room_offer_for(&world, &identity, &hf.model, "L-flood", [51; 32], now, vec![1; 16], vec![]);
    let (mut send_flood, _reader_flood, sess_flood, _) = peer.open_room(prep_flood, now).await;
    let (flood_rec, _) = sess_flood
        .seal_request(
            &ChatRequest {
                messages: vec![Message { role: Role::User, content: "flood-chat-output".into() }],
                temperature: None,
                top_p: None,
                top_k: None,
                max_tokens: None,
                stop: None,
            },
            now,
        )
        .unwrap();
    send_room_input_chunks(&mut send_flood, &flood_rec, 1024).await;

    // While L-flood saturates/stalls, start healthy concurrent lease L-ok and send control ping.
    let prep_ok = make_room_offer_for(&world, &identity, &hf.model, "L-ok", [52; 32], now, vec![], vec![]);
    let (mut send_ok, mut reader_ok, sess_ok, _) = peer.open_room(prep_ok, now).await;
    let (ok_rec, mut opener_ok) = sess_ok
        .seal_request(
            &ChatRequest {
                messages: vec![Message { role: Role::User, content: "ciao".into() }],
                temperature: None,
                top_p: None,
                top_k: None,
                max_tokens: None,
                stop: None,
            },
            now,
        )
        .unwrap();
    send_room_input_chunks(&mut send_ok, &ok_rec, 1024).await;
    let (_slots, text, _terminal, end) = read_room_response(&mut send_ok, &mut reader_ok, &mut opener_ok).await;
    opener_ok.complete().unwrap();
    assert!(end.success && text == "Ciao \u{e8} un test");

    peer.manda(coordinator_message::Body::MeasurementPing(MeasurementPing {
        probe_id: "p1".into(),
        nonce: vec![9, 9],
    }))
    .await;
    let pong = peer
        .attendi(2000, |b| match b {
            node_message::Body::MeasurementPong(p) if p.probe_id == "p1" => Some(p.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(pong.nonce, vec![9, 9]);

    let rel = peer
        .attendi(5000, |b| match b {
            node_message::Body::LeaseRelease(r) if r.lease_id == "L-flood" => Some(r.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rel.reason(), LeaseReleaseReason::Cancelled);
    assert!(rel.slot_report.is_some());

    peer.manda(coordinator_message::Body::StageRelease(StageRelease {
        chain_id: "room-chain".into(),
        assign_epoch: 1,
        reason: "done".into(),
    }))
    .await;
    peer.stage(State::Stopped).await;
    assert!(matches!(peer.shutdown().await, SessionEnd::Shutdown));
}

#[tokio::test]
async fn room_control_loss_cancels_two_concurrent_leases_and_releases_slots() {
    let dir = tempdir("room-ctrl-loss");
    let world = RoomWorld::new(&dir);
    let (cfg, identity, assign, hf) = room_node_config_hf(
        &dir,
        &world,
        vec![("FAKE_STAGE_ROOM_ADMISSION", "1")],
    )
    .await;
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;

    peer.manda(coordinator_message::Body::StageAssign(assign)).await;
    peer.stage(State::Ready).await;
    let now = network::unix_seconds();

    let mut active_streams = Vec::new();
    for (idx, lease_id) in ["L-c1", "L-c2"].into_iter().enumerate() {
        let prep = make_room_offer_for(&world, &identity, &hf.model, lease_id, [60 + idx as u8; 32], now, vec![1; 16], vec![]);
        let (mut send, mut reader, sess, _) = accept_and_open_room(&mut peer, prep, now).await;
        let (rec, _) = sess
            .seal_request(
                &ChatRequest {
                    messages: vec![Message { role: Role::User, content: "blocca".into() }],
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    max_tokens: None,
                    stop: None,
                },
                now,
            )
            .unwrap();
        send_room_input_chunks(&mut send, &rec, 1024).await;
        let Some(wn::Body::SlotTaken(_)) = reader.read::<WnMsg>().await.unwrap().unwrap().body else {
            panic!("expected SlotTaken for {lease_id}");
        };
        active_streams.push((send, reader));
    }

    // Drop the coordinator control stream and connection; both leases must cancel and exit cleanly.
    let Finta { send: ctrl_send, r: ctrl_recv, task, _server, .. } = peer;
    drop(ctrl_send);
    drop(ctrl_recv);
    _server.close(0u32.into(), b"lost");
    let end = tokio::time::timeout(Duration::from_secs(6), task).await.unwrap().unwrap();
    assert!(matches!(end, SessionEnd::Lost(_)), "{end:?}");
    drop(active_streams);
}

#[tokio::test]
async fn room_stage_release_vs_unconfirmed_stop_and_wrong_welcome_key() {
    // 1. Wrong Welcome.capability_pub disables rooms on that session.
    {
        let dir = tempdir("room-wrong-welcome");
        let world = RoomWorld::new(&dir);
        let other = RoomWorld::new(&dir.join("other"));
        let (cfg, identity) = room_node_config(&dir, &world, vec![]);
        let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
        welcome_msg.capability_pub = other.cap_pub.to_vec();
        let (mut peer, _) = Finta::start(cfg, welcome_msg).await;

        let assign = room_assign(&world, "room-chain", "room-1", 1);
        peer.manda(coordinator_message::Body::StageAssign(assign)).await;
        let failed = peer.stage(State::Failed).await;
        assert_eq!(failed.error, "room stage failed");

        let now = network::unix_seconds();
        let prep = make_room_offer(&world, &identity, "L-bad-key", [71; 32], now, vec![], vec![]);
        peer.manda(coordinator_message::Body::WorkOffer(prep.offer)).await;
        let reject = peer
            .attendi(3000, |b| match b {
                node_message::Body::LeaseReject(r) if r.lease_id == "L-bad-key" => Some(r.clone()),
                _ => None,
            })
            .await
            .unwrap();
        assert_eq!((reject.reason(), reject.detail.as_str()), (LeaseRejectReason::HostBusy, ""));
        peer.stop_tx.send(true).unwrap();
        assert!(matches!(peer.done().await, SessionEnd::Shutdown));
    }

    // 2. StageRelease during active room lease cancels cleanly without crashing the control session.
    {
        let dir = tempdir("room-stage-release");
        let world = RoomWorld::new(&dir);
        let (cfg, identity, assign, hf) = room_node_config_hf(&dir, &world, vec![("FAKE_STAGE_ROOM_ADMISSION", "1")]).await;
        let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
        welcome_msg.capability_pub = world.cap_pub.to_vec();
        let (finta, _) = Finta::start(cfg, welcome_msg).await;
        let mut peer = RoomPeer::new(finta);

        peer.manda(coordinator_message::Body::StageAssign(assign)).await;
        peer.stage(State::Ready).await;
        let now = network::unix_seconds();
        let prep = make_room_offer_for(&world, &identity, &hf.model, "L-sr", [72; 32], now, vec![1; 16], vec![]);
        let (mut send, mut reader, sess, _) = peer.open_room(prep, now).await;
        let (rec, _) = sess
            .seal_request(
                &ChatRequest {
                    messages: vec![Message { role: Role::User, content: "blocca".into() }],
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    max_tokens: None,
                    stop: None,
                },
                now,
            )
            .unwrap();
        send_room_input_chunks(&mut send, &rec, 1024).await;
        let Some(wn::Body::SlotTaken(_)) = reader.read::<WnMsg>().await.unwrap().unwrap().body else {
            panic!("expected SlotTaken");
        };

        peer.manda(coordinator_message::Body::StageRelease(StageRelease {
            chain_id: "room-chain".into(),
            assign_epoch: 1,
            reason: "recompose".into(),
        }))
        .await;
        peer.stage(State::Stopped).await;
        let rel = peer
            .attendi(3000, |b| match b {
                node_message::Body::LeaseRelease(r) if r.lease_id == "L-sr" => Some(r.clone()),
                _ => None,
            })
            .await
            .unwrap();
        assert_eq!(rel.reason(), LeaseReleaseReason::Cancelled);

        peer.manda(coordinator_message::Body::MeasurementPing(MeasurementPing {
            probe_id: "alive".into(),
            nonce: vec![1],
        }))
        .await;
        assert!(peer
            .attendi(2000, |b| match b {
                node_message::Body::MeasurementPong(p) if p.probe_id == "alive" => Some(()),
                _ => None,
            })
            .await
            .is_some());
        assert!(matches!(peer.shutdown().await, SessionEnd::Shutdown));
    }

    // 3. Unconfirmed stop (head ignores Cancel) isolates chain and closes session.
    {
        let dir = tempdir("room-unconfirmed-stop");
        let world = RoomWorld::new(&dir);
        let (cfg, identity) = room_node_config(&dir, &world, vec![]);
        let assign = room_assign(&world, "room-chain", "room-1", 1);
        let mut head_side = world.install_duplex_head(cfg.stages.as_ref().unwrap(), &assign);
        // Signal when the head pipe receives the request, then drain without sending Done so Cancel times out.
        let (req_seen_tx, req_seen_rx) = oneshot::channel();
        let _drain = tokio::spawn(async move {
            let mut req_seen_tx = Some(req_seen_tx);
            let mut buf = [0u8; 4096];
            while let Ok(n) = head_side.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                if let Some(tx) = req_seen_tx.take() {
                    let _ = tx.send(());
                }
            }
        });

        let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
        welcome_msg.capability_pub = world.cap_pub.to_vec();
        let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
        let now = network::unix_seconds();
        let prep = make_room_offer(&world, &identity, "L-hang", [73; 32], now, vec![], vec![]);
        let (mut send, _reader, sess, _) = accept_and_open_room(&mut peer, prep, now).await;
        let (rec, _) = sess
            .seal_request(
                &ChatRequest {
                    messages: vec![Message { role: Role::User, content: "hello".into() }],
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    max_tokens: None,
                    stop: None,
                },
                now,
            )
            .unwrap();
        send_room_input_chunks(&mut send, &rec, 1024).await;
        tokio::time::timeout(Duration::from_secs(2), req_seen_rx).await.unwrap().unwrap();
        framed::write(
            &mut send,
            &WcMsg { body: Some(wc::Body::CancelRequest(CancelRequest { request_id: String::new() })) },
        )
        .await
        .unwrap();
        let end = tokio::time::timeout(Duration::from_secs(6), peer.task).await.unwrap().unwrap();
        assert!(matches!(end, SessionEnd::Lost(_)), "{end:?}");
    }
}
