//! Private room messages must encode to the same bytes here and in proto/wire.

use bytes::BytesMut;
use publicompute_proto::{common, node, wire};

// The Go test in proto/wire/room_test.go reads the same file, one frame per line.
const FRAMES: &str = include_str!("../../testdata/room_frames.hex");

fn unhex(line: &str) -> Vec<u8> {
    (0..line.len()).step_by(2).map(|i| u8::from_str_radix(&line[i..i + 2], 16).unwrap()).collect()
}

fn check<T: prost::Message + Default + PartialEq>(line: Option<&str>, want: T) {
    let frame = unhex(line.expect("missing frame"));
    let mut encoded = BytesMut::new();
    wire::encode_frame(&want, &mut encoded).unwrap();
    assert_eq!(&encoded[..], &frame[..]);
    let mut input = BytesMut::from(&frame[..]);
    assert_eq!(wire::try_decode_frame::<T>(&mut input).unwrap(), Some(want));
    assert!(input.is_empty());
}

#[test]
fn room_frames_match_go() {
    use node::{work_offer::Task, work_stream_coordinator_message::Body as Down, work_stream_node_message::Body as Up};
    let mut lines = FRAMES.split_whitespace();

    check(lines.next(), node::CoordinatorMessage {
        seq: 1,
        body: Some(node::coordinator_message::Body::WorkOffer(node::WorkOffer {
            task: Some(Task::RoomTurn(node::RoomTurn {
                grant: vec![1, 2], signature: vec![3], affinity_owner: vec![4], member_key: vec![5],
            })),
            ..Default::default()
        })),
    });
    check(lines.next(), node::WorkStreamCoordinatorMessage {
        body: Some(Down::RoomInput(node::RoomInput { offset: 1, total: 3, data: vec![6, 7] })),
    });
    check(lines.next(), node::WorkStreamNodeMessage {
        body: Some(Up::RoomReady(node::RoomReady { head_key: vec![8], head_signature: vec![9] })),
    });
    check(lines.next(), node::WorkStreamNodeMessage { body: Some(Up::RoomRecord(node::RoomRecord { record: vec![10] })) });
    check(lines.next(), node::WorkStreamNodeMessage {
        body: Some(Up::RoomEnd(node::RoomEnd {
            record: vec![11],
            success: true,
            slot_report: Some(common::SlotReport { slot: 1, generation: 2, parked: true }),
            usage: Some(node::Usage { prompt_tokens: 3, completion_tokens: 4, cached_prompt_tokens: 2 }),
        })),
    });
    check(lines.next(), node::NodeMessage {
        seq: 2,
        body: Some(node::node_message::Body::LeaseRelease(node::LeaseRelease {
            lease_id: "l".into(),
            reason: node::LeaseReleaseReason::Cancelled as i32,
            slot_report: Some(common::SlotReport { slot: 1, generation: 2, parked: false }),
        })),
    });
    check(lines.next(), node::ChainCapability { chain_id: "c".into(), room_id: "r".into(), ..Default::default() });
    check(lines.next(), node::Hello { features: vec![node::AgentFeature::RoomE2eV1 as i32], ..Default::default() });
    assert_eq!(lines.next(), None);
}
