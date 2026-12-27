use std::io::Read;

use publicompute_proto::room::{Assignment, Class, Grant, HeadIdentity, Message, ResponseSealer, Role};
use ring::{
    digest,
    rand::SystemRandom,
    signature::{self, Ed25519KeyPair, EcdsaKeyPair, KeyPair},
};
use serde_json::{json, Value};

use super::*;

const ORIGIN: &str = "http://127.0.0.1:8080";

fn selection() -> Selection {
    Selection {
        room_id: "room-1".into(),
        model_id: "qwen4-35b-a3b".into(),
        quantization: "Q4".into(),
        weights_sha256: [7; 32],
    }
}

fn now() -> u64 {
    unix_now().unwrap().as_secs()
}

/// The coordinator and the head of a chain, with fresh keys.
struct Chain {
    signer: Ed25519KeyPair,
    identity: EcdsaKeyPair,
    head: HeadIdentity,
}

impl Chain {
    fn new() -> Self {
        let random = SystemRandom::new();
        let signer = Ed25519KeyPair::from_pkcs8(Ed25519KeyPair::generate_pkcs8(&random).unwrap().as_ref()).unwrap();
        let algorithm = &signature::ECDSA_P256_SHA256_FIXED_SIGNING;
        let der = EcdsaKeyPair::generate_pkcs8(algorithm, &random).unwrap();
        Self {
            signer,
            identity: EcdsaKeyPair::from_pkcs8(algorithm, der.as_ref(), &random).unwrap(),
            head: HeadIdentity::from_pkcs8(der.as_ref()).unwrap(),
        }
    }

    fn pin(&self) -> Pin {
        let text = room::to_base64url(self.signer.public_key().as_ref());
        pin_for(ORIGIN, Some(&text)).unwrap()
    }

    fn turn(&self) -> (ClientTurn, Grant) {
        let turn = ClientTurn::new(self.pin(), selection()).unwrap();
        let metadata: Value = serde_json::from_str(&turn.reservation().unwrap()).unwrap();
        let bytes = |name: &str| room::from_base64url(metadata[name].as_str().unwrap()).unwrap();
        let issued = now();
        let grant = Grant {
            turn_id: bytes("turn_id").try_into().unwrap(),
            nonce: [2; 32],
            lease_id: "lease".into(),
            room_id: selection().room_id,
            chain_id: "chain".into(),
            assign_epoch: 1,
            node_id: "head".into(),
            identity_key: self.head.public_key().try_into().unwrap(),
            model_id: selection().model_id,
            quantization: selection().quantization,
            weights_sha256: selection().weights_sha256,
            client_key: bytes("client_key").try_into().unwrap(),
            class: Class::Seat,
            ctx_per_slot: 8192,
            max_output: 64,
            issued_at: issued,
            start_before: issued + 30,
            end_before: issued + 120,
        };
        (turn, grant)
    }

    /// An offer signed by both keys, whatever the grant and head key say.
    fn offer(&self, grant: &Grant, head_key: &[u8]) -> Value {
        let grant = grant.encode().unwrap();
        let signature = self.signer.sign(&grant);
        let mut context = digest::Context::new(&digest::SHA256);
        for part in [b"publicompute/room/handshake/1".as_slice(), &grant, signature.as_ref(), head_key] {
            context.update(part);
        }
        let proof = self.identity.sign(&SystemRandom::new(), context.finish().as_ref()).unwrap();
        json!({
            "grant": room::to_base64url(&grant),
            "signature": room::to_base64url(signature.as_ref()),
            "head_key": room::to_base64url(head_key),
            "head_signature": room::to_base64url(proof.as_ref()),
        })
    }

    /// Run the real head side and return both ends of an accepted turn.
    fn accept(&self) -> (ClientSession, room::HeadSession) {
        let (turn, grant) = self.turn();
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
        let bytes = grant.encode().unwrap();
        let signature = self.signer.sign(&bytes);
        let (hello, head) = self.head.accept(&self.pin(), &assignment, &bytes, signature.as_ref(), now()).unwrap();
        let offer = json!({
            "grant": room::to_base64url(&bytes),
            "signature": room::to_base64url(signature.as_ref()),
            "head_key": room::to_base64url(&hello.head_key),
            "head_signature": room::to_base64url(&hello.head_signature),
        });
        (turn.verify(offer.to_string().as_bytes(), now()).unwrap(), head)
    }

    /// A turn whose request reached the head, ready to answer.
    fn answering(&self) -> (ResponseOpener, ResponseSealer) {
        let (client, head) = self.accept();
        let (record, opener) = client.seal_request(&request(), now()).unwrap();
        let (_, sealer) = head.open_request(&record, now()).unwrap();
        (opener, sealer)
    }
}

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![Message { role: Role::User, content: "private question".into() }],
        temperature: None,
        top_p: None,
        top_k: None,
        max_tokens: None,
        stop: None,
    }
}

fn head_key() -> Vec<u8> {
    let private = ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::ECDH_P256, &SystemRandom::new()).unwrap();
    private.compute_public_key().unwrap().as_ref().to_vec()
}

#[test]
fn pin_needs_a_valid_local_key_and_a_loopback_origin() {
    let key = room::to_base64url(&[1; 32]);
    assert!(pin_for(ORIGIN, Some(&key)).is_ok());
    assert!(pin_for(ORIGIN, Some(&format!("  {key}\n"))).is_ok());
    let short = room::to_base64url(&[1; 31]);
    let padded = format!("{key}=");
    for value in [None, Some(""), Some("not a key!"), Some(short.as_str()), Some(padded.as_str())] {
        assert_eq!(pin_for(ORIGIN, value).unwrap_err().1, "room_disabled", "{value:?}");
    }
    let prod = pin_for(room::PRODUCTION_ORIGIN, None).unwrap();
    assert!(prod.matches(&room::PRODUCTION_KEY));
    let prod_override = pin_for(room::PRODUCTION_ORIGIN, Some(&key)).unwrap();
    assert!(prod_override.matches(&room::PRODUCTION_KEY));
    assert!(!prod_override.matches(&[1; 32]));
    for origin in [
        "http://api.publicompute.com:8444",
        "https://api.publicompute.com",
        "http://127.0.0.1.example.test",
        "http://198.51.100.2:8080",
    ] {
        assert_eq!(pin_for(origin, Some(&key)).unwrap_err().1, "room_disabled", "{origin}");
    }
}

#[test]
fn an_offer_is_accepted_only_when_everything_matches() {
    type Change = fn(&mut Grant);
    let chain = Chain::new();
    let verify = |turn: ClientTurn, offer: Value| turn.verify(offer.to_string().as_bytes(), now()).map(|_| ());

    let (turn, grant) = chain.turn();
    assert_eq!(verify(turn, chain.offer(&grant, &head_key())), Ok(()));

    let changes: [(&str, Change); 6] = [
        ("turn_id", |g| g.turn_id[0] ^= 1),
        ("client_key", |g| g.client_key = head_key().try_into().unwrap()),
        ("room_id", |g| g.room_id.push('x')),
        ("model_id", |g| g.model_id.push('x')),
        ("quantization", |g| g.quantization.push('x')),
        ("weights_sha256", |g| g.weights_sha256[0] ^= 1),
    ];
    for (name, change) in changes {
        let (turn, mut grant) = chain.turn();
        change(&mut grant);
        assert_eq!(verify(turn, chain.offer(&grant, &head_key())), Err(room::Error::Mismatch), "{name}");
    }

    let times: [(&str, Change); 4] = [
        ("expired", |g| (g.issued_at, g.start_before) = (g.issued_at - 40, g.issued_at - 10)),
        ("issued in the future", |g| (g.issued_at, g.start_before) = (g.issued_at + 9, g.issued_at + 30)),
        ("long start window", |g| g.start_before += 1),
        ("long turn", |g| g.end_before = g.issued_at + 901),
    ];
    for (name, change) in times {
        let (turn, mut grant) = chain.turn();
        change(&mut grant);
        assert_eq!(verify(turn, chain.offer(&grant, &head_key())), Err(room::Error::Time), "{name}");
    }

    // A head key that repeats a known point is refused even when correctly signed.
    let (turn, grant) = chain.turn();
    assert_eq!(verify(turn, chain.offer(&grant, &grant.client_key)), Err(room::Error::Mismatch));
    let (turn, grant) = chain.turn();
    assert_eq!(verify(turn, chain.offer(&grant, &grant.identity_key)), Err(room::Error::Mismatch));

    for name in ["signature", "head_signature", "head_key"] {
        let (turn, grant) = chain.turn();
        let mut offer = chain.offer(&grant, &head_key());
        offer[name] = if name == "head_key" {
            json!(room::to_base64url(&head_key()))
        } else {
            let mut bytes = room::from_base64url(offer[name].as_str().unwrap()).unwrap();
            bytes[5] ^= 1;
            json!(room::to_base64url(&bytes))
        };
        assert_eq!(verify(turn, offer), Err(room::Error::Signature), "{name}");
    }

    // Signed by a coordinator that is not the pinned one.
    let (turn, grant) = chain.turn();
    let other = Chain { signer: Chain::new().signer, ..chain };
    assert_eq!(verify(turn, other.offer(&grant, &head_key())), Err(room::Error::Signature));

    let (turn, grant) = other.turn();
    let mut offer = other.offer(&grant, &head_key());
    offer["extra"] = json!(1);
    assert_eq!(verify(turn, offer), Err(room::Error::Encoding));
}

#[test]
fn request_and_response_round_trip() {
    let chain = Chain::new();
    let (client, head) = chain.accept();
    let (record, opener) = client.seal_request(&request(), now()).unwrap();
    assert!(!record.windows(7).any(|part| part == b"private"));
    let (prompt, mut sealer) = head.open_request(&record, now()).unwrap();
    assert_eq!(prompt.ok().unwrap().messages[0].content, "private question");
    let usage = Usage { prompt_tokens: 4, completion_tokens: 2, cached_tokens: 1 };
    let mut records = sealer.delta("private answer").unwrap();
    records.push(sealer.finish(FinishReason::Length, usage).unwrap());

    let mut events = events(frames(&records).into_bytes(), 4096, opener);
    assert!(matches!(events.next(), Ok(Event::Delta(text)) if text == "private answer"));
    assert!(matches!(events.next(), Ok(Event::Final(FinishReason::Length, got)) if got == usage));
    assert!(events.settled);
}

/// Hands out a few bytes at a time, like a slow connection.
struct Fragments(std::io::Cursor<Vec<u8>>, usize);

impl Read for Fragments {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let size = out.len().min(self.1);
        self.0.read(&mut out[..size])
    }
}

fn events(body: Vec<u8>, size: usize, opener: ResponseOpener) -> Events<BufReader<Fragments>> {
    let reader = BufReader::new(Fragments(std::io::Cursor::new(body), size));
    Events::new(reader, opener, now() + 60, Instant::now() + Duration::from_secs(60))
}

fn frame(record: &[u8]) -> String {
    format!("event: room.record\ndata: {}\n\n", room::to_base64url(record))
}

fn frames(records: &[Vec<u8>]) -> String {
    records.iter().map(|record| frame(record)).collect()
}

/// Read to the end, returning the text shown, the outcome and whether the turn is over.
fn drain(body: &str, size: usize, opener: ResponseOpener) -> (String, Result<(), Failure>, bool) {
    let mut events = events(body.as_bytes().to_vec(), size, opener);
    let mut text = String::new();
    loop {
        match events.next() {
            Ok(Event::Keepalive) => {}
            Ok(Event::Delta(delta)) => text.push_str(&delta),
            Ok(Event::Final(..)) => return (text, Ok(()), events.settled),
            Err(error) => return (text, Err(error), events.settled),
        }
    }
}

/// Two deltas followed by the final record.
fn answer(chain: &Chain) -> (ResponseOpener, Vec<String>) {
    let (opener, mut sealer) = chain.answering();
    let usage = Usage { prompt_tokens: 1, completion_tokens: 2, cached_tokens: 0 };
    let mut records = sealer.delta("one ").unwrap();
    records.extend(sealer.delta("two").unwrap());
    records.push(sealer.finish(FinishReason::Stop, usage).unwrap());
    (opener, records.iter().map(|record| frame(record)).collect())
}

#[test]
fn accepts_fragmented_events_and_keepalives() {
    let chain = Chain::new();
    for size in [1, 3, 17, 4096] {
        let (opener, frames) = answer(&chain);
        let body = format!(": keepalive\r\n\r\n: note\n{}: keepalive\n\n{}", frames[0].replace('\n', "\r\n"), frames[1..].concat());
        assert_eq!(drain(&body, size, opener), ("one two".into(), Ok(()), true), "{size}");
    }
}

#[test]
fn refuses_anything_but_one_authentic_answer() {
    let chain = Chain::new();
    type Change = fn(&[String]) -> String;
    let cases: [(&str, &str, Change); 11] = [
        ("done after the end", "one two", |f| format!("{}data: [DONE]\n\n", f.concat())),
        ("done instead of the end", "one two", |f| format!("{}data: [DONE]\n\n", f[..2].concat())),
        ("unknown event", "one ", |f| format!("{}event: other\ndata: e30\n\n", f[0])),
        ("unnamed event", "one ", |f| format!("{}{}", f[0], f[1].replace("event: room.record\n", ""))),
        ("two data lines", "", |f| f[0].replace("\n\n", "\ndata: e30\n\n")),
        ("early end", "one two", |f| f[..2].concat()),
        ("end inside an event", "one two", |f| f.concat().trim_end().to_owned()),
        ("data after the end", "one two", |f| format!("{}{}", f.concat(), f[2])),
        ("partial line after the end", "one two", |f| format!("{}event", f.concat())),
        ("out of order", "", |f| format!("{}{}{}", f[1], f[0], f[2])),
        ("oversized line", "", |_| format!("data: {}\n\n", "A".repeat(MAX_SSE_LINE))),
    ];
    for (name, shown, change) in cases {
        let (opener, frames) = answer(&chain);
        let got = drain(&change(&frames), 4096, opener);
        assert_eq!(got, (shown.into(), Err(INTERRUPTED), false), "{name}");
    }
}

#[test]
fn a_changed_tag_shows_nothing() {
    let chain = Chain::new();
    let (opener, mut sealer) = chain.answering();
    let mut record = sealer.delta("never shown").unwrap().remove(0);
    *record.last_mut().unwrap() ^= 1;
    assert_eq!(drain(&frame(&record), 4096, opener), (String::new(), Err(INTERRUPTED), false));
}

#[test]
fn an_authentic_error_ends_the_turn() {
    let chain = Chain::new();
    let (opener, mut sealer) = chain.answering();
    let mut records = sealer.delta("partial").unwrap();
    records.push(sealer.fail(ErrorCode::OutOfMemory).unwrap());
    let (text, result, settled) = drain(&frames(&records), 4096, opener);
    assert_eq!((text.as_str(), result.unwrap_err().1, settled), ("partial", "out_of_memory", true));
}

#[test]
fn a_stream_past_the_turn_end_is_refused() {
    let chain = Chain::new();
    let (opener, frames) = answer(&chain);
    let reader = BufReader::new(Fragments(std::io::Cursor::new(frames.concat().into_bytes()), 4096));
    let mut events = Events::new(reader, opener, now(), Instant::now() + Duration::from_secs(60));
    assert!(matches!(events.next(), Err(EXPIRED)));
}
