//! The control-stream fixture from proto/wire checks that both implementations
//! agree on framing and message decoding.

use bytes::BytesMut;
use publicompute_proto::{common, node, wire};

const GOLDEN: &[u8] = include_bytes!("../../testdata/control_stream.bin");

#[test]
fn decodes_go_golden_stream() {
    // Seven-byte reads force the decoder to wait for partial frames.
    let mut buf = BytesMut::new();
    let mut chunks = GOLDEN.chunks(7);
    let mut next = |buf: &mut BytesMut| -> bool {
        match chunks.next() {
            Some(c) => {
                buf.extend_from_slice(c);
                true
            }
            None => false,
        }
    };

    let hello: node::NodeMessage = loop {
        if let Some(m) = wire::try_decode_frame(&mut buf).unwrap() {
            break m;
        }
        assert!(next(&mut buf), "stream ended before Hello");
    };
    assert_eq!(hello.seq, 1);
    let Some(node::node_message::Body::Hello(h)) = hello.body else { panic!("expected Hello") };
    // The fixture represents an older peer and stays fixed across releases.
    assert_eq!(h.agent_version, "0.1.1");
    let hw = h.hardware.unwrap();
    assert!(hw.network.is_none());
    assert_eq!(hw.gpus[0].vram_bytes, 24 << 30);
    assert_eq!(hw.gpus[0].vendor(), node::GpuVendor::Nvidia);
    assert_eq!(hw.policy.unwrap().power_limit_percent, 70);
    assert_eq!(
        h.contribution.unwrap(),
        node::ContributionPreference {
            mode: node::ContributionMode::Lucky as i32,
            revision: 3,
        }
    );
    assert_eq!(
        h.features,
        vec![node::AgentFeature::Contribution as i32, node::AgentFeature::RoomE2eV1 as i32]
    );
    let cached = &h.models.unwrap().cached_custom_stages[0];
    assert_eq!(cached.commit_sha, "deadbeef");
    assert!(cached.seedable);

    let offer: node::CoordinatorMessage = loop {
        if let Some(m) = wire::try_decode_frame(&mut buf).unwrap() {
            break m;
        }
        assert!(next(&mut buf), "stream ended before WorkOffer");
    };
    let Some(node::coordinator_message::Body::WorkOffer(o)) = offer.body else { panic!("expected WorkOffer") };
    assert_eq!(o.lease.unwrap().lease_id, "lease-1");
    let Some(node::work_offer::Task::RoomTurn(turn)) = o.task else { panic!("expected RoomTurn") };
    assert_eq!(turn.grant, vec![0x01, 0x02]);
    assert_eq!(turn.signature, vec![0x03, 0x04]);
    assert_eq!(turn.affinity_owner, [0x1f; 16]);
    assert_eq!(turn.member_key, [0x2e; 16]);

    let mut read = || loop {
        if let Some(m) = wire::try_decode_frame::<node::CoordinatorMessage>(&mut buf).unwrap() {
            break m.body.unwrap();
        }
        assert!(next(&mut buf), "stream ended before trailing fixture");
    };
    let node::coordinator_message::Body::StageAssign(assign) = read() else { panic!("expected StageAssign") };
    assert_eq!((assign.park_ttl_s, assign.park_grace_s), (900, 60));
    assert_eq!(assign.room_id, "cr_room1");
    let node::coordinator_message::Body::ContributionStatus(status) = read() else {
        panic!("expected ContributionStatus")
    };
    assert_eq!(status.effective_mode, node::ContributionMode::Custom as i32);
    assert!(status.in_chain);
    assert!(status.free_seat);
    assert_eq!(status.reason, node::FreeSeatReason::Ok as i32);
    assert_eq!(status.room_id, "cr_room1");
    assert_eq!(status.room_active_chains, 1);
    assert!(buf.is_empty());
}

#[test]
fn round_trip_and_size_limit() {
    let msg = node::NodeMessage {
        seq: 7,
        body: Some(node::node_message::Body::Heartbeat(node::Heartbeat::default())),
    };
    let mut buf = BytesMut::new();
    wire::encode_frame(&msg, &mut buf).unwrap();
    let back: node::NodeMessage = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(back, msg);

    // Supply only the length to check that the limit applies before payload arrival.
    let mut big = BytesMut::new();
    prost::encoding::encode_varint(32 << 20, &mut big);
    assert!(matches!(
        wire::try_decode_frame::<node::NodeMessage>(&mut big),
        Err(wire::FrameError::TooLarge(_))
    ));
    let _ = publicompute_proto::PROTOCOL_VERSION;
    let _ = common::TrustTier::Attested;
}

#[test]
fn chain_messages_round_trip() {
    let assign = node::CoordinatorMessage {
        seq: 5,
        body: Some(node::coordinator_message::Body::StageAssign(node::StageAssign {
            chain_id: "catena-1".into(),
            stage_index: 2,
            n_stages: 3,
            model: Some(common::ModelRef {
                model_id: "qwen".into(),
                quantization: "IQ3_XXS".into(),
                weights_sha256: vec![0xcd; 32],
            }),
            layer_start: 16,
            layer_end: -1,
            slots: 4,
            ctx_per_slot: 8192,
            groups: 2,
            n_batch: 512,
            state_format: "fp16".into(),
            listen_addr: "0.0.0.0:7001".into(),
            next_addr: "192.0.2.3:7001".into(),
            head_token_addr: "192.0.2.1:7002".into(),
            capability: vec![1, 2, 3],
            assign_epoch: 9,
            park_ttl_s: 900,
            park_grace_s: 60,
            engine_profile: Some(node::StageEngineProfile {
                cache_type_k: "q8_0".into(),
                cache_type_v: "q8_0".into(),
                flash_attn: "on".into(),
                draft_source: "mtp".into(),
                draft_max_tokens: Some(1),
                offload_experts_cpu: true,
                offload_experts_layer_start: Some(20),
                moe_cache_mib: 2048,
                moe_cache_cpu_share: 0.75,
                ssd_streaming: true,
                ram_expert_cache_mib: 20480,
            }),
            ..Default::default()
        })),
    };
    let status = node::NodeMessage {
        seq: 6,
        body: Some(node::node_message::Body::StageStatus(node::StageStatus {
            chain_id: "catena-1".into(),
            assign_epoch: 9,
            state: node::stage_status::State::Ready as i32,
            error: String::new(),
            port: 7001,
            load_seconds: 12.5,
            ..Default::default()
        })),
    };
    let mut buf = BytesMut::new();
    wire::encode_frame(&assign, &mut buf).unwrap();
    wire::encode_frame(&status, &mut buf).unwrap();
    let a: node::CoordinatorMessage = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    let s: node::NodeMessage = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(a, assign);
    assert_eq!(s, status);

    // An explicit Some(0) must survive framing so receivers distinguish zero from an omitted field.
    let zero_profile = node::StageEngineProfile {
        cache_type_k: "f16".into(),
        cache_type_v: "f16".into(),
        flash_attn: "auto".into(),
        draft_source: "none".into(),
        draft_max_tokens: Some(0),
        offload_experts_cpu: false,
        offload_experts_layer_start: None,
        moe_cache_mib: 0,
        moe_cache_cpu_share: 0.0,
        ssd_streaming: false,
        ram_expert_cache_mib: 0,
    };
    wire::encode_frame(&zero_profile, &mut buf).unwrap();
    let decoded: node::StageEngineProfile = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(decoded, zero_profile);
    assert_eq!(decoded.draft_max_tokens, Some(0));
    assert_eq!(decoded.offload_experts_layer_start, None);

    // An explicit Some(0) on offload_experts_layer_start must survive framing distinct from None.
    let zero_start = node::StageEngineProfile {
        offload_experts_cpu: true,
        offload_experts_layer_start: Some(0),
        ..zero_profile.clone()
    };
    wire::encode_frame(&zero_start, &mut buf).unwrap();
    let decoded_zero_start: node::StageEngineProfile = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(decoded_zero_start.offload_experts_layer_start, Some(0));

    let omitted_depth = node::StageEngineProfile { draft_max_tokens: None, ..zero_profile };
    wire::encode_frame(&omitted_depth, &mut buf).unwrap();
    let decoded_omitted: node::StageEngineProfile = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(decoded_omitted.draft_max_tokens, None);

    let hw = node::HardwareProfile {
        storage: Some(node::StorageInfo {
            direct_io_supported: true,
            direct_read_bytes_per_sec: 4_200_000_000,
            is_nvme: true,
            fs_type: "ext4".into(),
        }),
        ..Default::default()
    };
    let hello = node::NodeMessage {
        seq: 77,
        body: Some(node::node_message::Body::Hello(node::Hello {
            hardware: Some(hw),
            features: vec![node::AgentFeature::SsdExpertStreaming as i32],
            ..Default::default()
        })),
    };
    wire::encode_frame(&hello, &mut buf).unwrap();
    let decoded_hello: node::NodeMessage = wire::try_decode_frame(&mut buf).unwrap().unwrap();
    assert_eq!(decoded_hello, hello);
}

#[test]
fn parking_round_trip() {
    use publicompute_proto::{service, stage};
    use stage::message::Body;

    let frames = [
        Body::Open(stage::Open {
            conversation_id: 17, attempt_id: 1, slot: 3, slot_generation: 22, start_position: 48,
            reuse_slot: true, restore_checkpoint: true,
            expected_prev_conv_id: 16, expected_prev_attempt_id: 2, expected_prev_slot_generation: 21,
            ..Default::default()
        }),
        Body::Block(stage::PrefillBlock { slot: 3, slot_generation: 22, save_checkpoint: true, ..Default::default() }),
        Body::Close(stage::Close { slot: 3, slot_generation: 22, keep_parked: true, ..Default::default() }),
        Body::Confirmation(stage::Confirmation {
            kind: stage::AckKind::CacheMiss as i32, epoch: 7, chain_epoch: 237, slot: 3, slot_generation: 22, start_position: 48, ..Default::default()
        }),
        Body::Reset(stage::Reset { chain_epoch: 237 }),
    ];
    for body in frames {
        check_round_trip(stage::Message { body: Some(body) });
    }
    check_round_trip(service::Request { id: 16, owner_key: vec![1; 16], member_seat: true, ..Default::default() });
    check_round_trip(service::Usage { prompt_tokens: 55, generated_tokens: 10, cached_prompt_tokens: 48 });
    check_round_trip(node::Usage { prompt_tokens: 55, completion_tokens: 10, cached_prompt_tokens: 48 });
}

fn check_round_trip<T: prost::Message + Default + PartialEq>(message: T) {
    let mut bytes = BytesMut::new();
    wire::encode_frame(&message, &mut bytes).unwrap();
    assert_eq!(wire::try_decode_frame::<T>(&mut bytes).unwrap(), Some(message));
    assert!(bytes.is_empty());
}

/// A reduced Hello schema for checking protobuf handling of omitted and unknown fields.
#[derive(Clone, PartialEq, prost::Message)]
struct MinimalHello {
    #[prost(message, optional, tag = "1")]
    protocol_version: Option<common::ProtocolVersion>,
    #[prost(string, tag = "2")]
    agent_version: String,
    #[prost(string, tag = "6")]
    region: String,
    #[prost(string, tag = "8")]
    iroh_node_id: String,
}

#[test]
fn hello_ignores_unknown_fields_and_defaults_missing_fields() {
    use prost::Message;
    let hello = node::Hello {
        protocol_version: Some(publicompute_proto::PROTOCOL_VERSION),
        agent_version: env!("CARGO_PKG_VERSION").into(),
        hardware: Some(node::HardwareProfile {
            usable_ram_bytes: 12 << 30,
            models_free_disk_bytes: 300 << 30,
            available_ram_bytes: 14 << 30,
            ram_bandwidth_bytes_per_sec: 54_000_000_000,
            os: Some(node::OsInfo {
                family: node::OsFamily::Linux as i32,
                version: "Ubuntu 24.04".into(),
                arch: "x86_64".into(),
                is_wsl2: true,
            }),
            gpus: vec![node::GpuInfo {
                vendor: node::GpuVendor::Nvidia as i32,
                name: "RTX 5060 Ti".into(),
                vram_bytes: 16 << 30,
                pcie_h2d_bytes_per_sec: 24_000_000_000,
                ..Default::default()
            }],
            ..Default::default()
        }),
        region: "EU-IT".into(),
        iroh_node_id: "ab".repeat(32),
        contribution: Some(node::ContributionPreference {
            mode: node::ContributionMode::Lucky as i32,
            revision: 99,
        }),
        features: vec![node::AgentFeature::Contribution as i32],
        ..Default::default()
    };
    let bytes = hello.encode_to_vec();
    // Decoding into the reduced schema must skip fields outside its definition.
    let minimal = MinimalHello::decode(bytes.as_slice()).expect("the reduced schema must decode Hello");
    assert_eq!(minimal.protocol_version.unwrap(), publicompute_proto::PROTOCOL_VERSION);
    assert_eq!(minimal.agent_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(minimal.region, "EU-IT");
    assert_eq!(minimal.iroh_node_id.len(), 64);
    // Fields absent from the encoded message decode to their protobuf defaults.
    let minimal_message = MinimalHello { agent_version: env!("CARGO_PKG_VERSION").into(), ..Default::default() };
    let new = node::Hello::decode(minimal_message.encode_to_vec().as_slice()).unwrap();
    assert!(new.contribution.is_none());
    assert!(new.features.is_empty());
    // A missing version decodes as None.
    let welcome = node::Welcome::decode(&b""[..]).unwrap();
    assert!(welcome.protocol_version.is_none());
    assert!(!welcome.peer_probes);
}

/// Legacy CachedCustomStage schema without include_mtp/seedable (before fields 9-10).
#[derive(Clone, PartialEq, prost::Message)]
struct LegacyCachedCustomStage {
    #[prost(bytes = "vec", tag = "1")]
    weights_sha256: Vec<u8>,
    #[prost(uint32, tag = "2")]
    layer_start: u32,
    #[prost(uint32, tag = "3")]
    layer_end: u32,
    #[prost(bool, tag = "4")]
    is_head: bool,
    #[prost(bool, tag = "5")]
    is_tail: bool,
    #[prost(bool, tag = "6")]
    has_ple: bool,
    #[prost(string, tag = "7")]
    commit_sha: String,
    #[prost(string, tag = "8")]
    header_sha256: String,
}

#[derive(Clone, PartialEq, prost::Message)]
struct LegacyCachedModelInventory {
    #[prost(message, repeated, tag = "2")]
    cached_custom_stages: Vec<LegacyCachedCustomStage>,
}

#[test]
fn model_inventory_cached_custom_stages_round_trip_and_wire_compat() {
    use prost::Message;

    let stage = node::CachedCustomStage {
        weights_sha256: vec![0xbb; 32],
        layer_start: 0,
        layer_end: 18,
        is_head: false,
        is_tail: true,
        has_ple: true,
        commit_sha: "a".repeat(40),
        header_sha256: "b".repeat(64),
        include_mtp: true,
        seedable: true,
    };
    let inv = node::ModelInventory {
        cached_custom_stages: vec![stage.clone()],
    };
    check_round_trip(inv.clone());
    check_round_trip(node::NodeMessage {
        seq: 42,
        body: Some(node::node_message::Body::ModelInventory(inv.clone())),
    });

    // Legacy CachedCustomStage decoders skip fields 9-10 cleanly.
    let bytes = inv.encode_to_vec();
    let legacy_with_stage = LegacyCachedModelInventory::decode(bytes.as_slice()).unwrap();
    assert_eq!(legacy_with_stage.cached_custom_stages.len(), 1);
    assert_eq!(legacy_with_stage.cached_custom_stages[0].commit_sha, stage.commit_sha);

    // Legacy payloads omitting fields 9-10 decode with include_mtp == false and seedable == false.
    let decoded_without_field9 =
        node::ModelInventory::decode(legacy_with_stage.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded_without_field9.cached_custom_stages.len(), 1);
    assert!(!decoded_without_field9.cached_custom_stages[0].include_mtp);
    assert!(!decoded_without_field9.cached_custom_stages[0].seedable);
}

/// Legacy ContributionStatus schema without fields 11-13 (multi-chain room status).
#[derive(Clone, PartialEq, prost::Message)]
struct LegacyContributionStatus {
    #[prost(enumeration = "node::ContributionMode", tag = "1")]
    effective_mode: i32,
    #[prost(message, optional, tag = "2")]
    serving: Option<common::ModelRef>,
    #[prost(bool, tag = "3")]
    in_chain: bool,
    #[prost(bool, tag = "4")]
    free_seat: bool,
    #[prost(enumeration = "node::FreeSeatReason", tag = "5")]
    reason: i32,
    #[prost(message, optional, tag = "6")]
    stable_until: Option<prost_types::Timestamp>,
    #[prost(uint64, tag = "7")]
    revision: u64,
    #[prost(string, tag = "8")]
    detail: String,
    #[prost(string, tag = "9")]
    room_id: String,
    #[prost(message, optional, tag = "10")]
    room_limits: Option<node::RoomLimits>,
}

#[test]
fn contribution_status_room_queue_round_trip_and_wire_compat() {
    use prost::Message;

    let status = node::ContributionStatus {
        effective_mode: node::ContributionMode::Custom as i32,
        serving: Some(common::ModelRef {
            model_id: "qwen4-35b-a3b".into(),
            quantization: "Q4_K".into(),
            weights_sha256: vec![0x11; 32],
        }),
        in_chain: false,
        free_seat: false,
        reason: node::FreeSeatReason::WaitingPeers as i32,
        revision: 7,
        detail: "Queued for another room chain.".into(),
        room_id: "cr_room1".into(),
        room_active_chains: 2,
        room_queue_position: 3,
        room_queue_size: 5,
        ..Default::default()
    };
    check_round_trip(status.clone());
    check_round_trip(node::CoordinatorMessage {
        seq: 99,
        body: Some(node::coordinator_message::Body::ContributionStatus(status.clone())),
    });

    // Legacy decoders without fields 11-13 skip them cleanly.
    let encoded = status.encode_to_vec();
    let legacy = LegacyContributionStatus::decode(encoded.as_slice()).unwrap();
    assert_eq!(legacy.room_id, "cr_room1");
    assert_eq!(legacy.revision, 7);
    assert_eq!(legacy.detail, "Queued for another room chain.");

    // Legacy messages without fields 11-13 decode to zeros.
    let decoded = node::ContributionStatus::decode(legacy.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded.room_id, "cr_room1");
    assert_eq!(decoded.room_active_chains, 0);
    assert_eq!(decoded.room_queue_position, 0);
    assert_eq!(decoded.room_queue_size, 0);
}
