use super::*;
use serde_json::{json, Value};

const VECTORS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/room.json");
const NOW: u64 = 1_800_000_001;
const MISSING: &str = "derived vectors are missing: run `cargo test -p publicompute-proto write_room_vectors -- --ignored`";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(value: &Value) -> Vec<u8> {
    let text = value.as_str().expect("hex string");
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex digit")).collect()
}

fn array<const N: usize>(value: &Value) -> [u8; N] {
    unhex(value).try_into().expect("hex length")
}

fn load() -> Value {
    serde_json::from_str(&std::fs::read_to_string(VECTORS).unwrap()).unwrap()
}

fn vector_grant(i: &Value) -> Grant {
    let text = |name: &str| i[name].as_str().unwrap().to_owned();
    let number = |name: &str| i[name].as_u64().unwrap();
    assert_eq!(number("class"), 2);
    Grant {
        turn_id: array(&i["turn_id"]),
        nonce: array(&i["nonce"]),
        lease_id: text("lease_id"),
        room_id: text("room_id"),
        chain_id: text("chain_id"),
        assign_epoch: number("assign_epoch"),
        node_id: text("node_id"),
        identity_key: array(&i["identity_public"]),
        model_id: text("model_id"),
        quantization: text("quantization"),
        weights_sha256: array(&i["weights_sha256"]),
        client_key: array(&i["client_public"]),
        class: Class::Quota,
        ctx_per_slot: number("ctx_per_slot") as u32,
        max_output: number("max_output") as u32,
        issued_at: number("issued_at"),
        start_before: number("start_before"),
        end_before: number("end_before"),
    }
}

fn signer(i: &Value) -> signature::Ed25519KeyPair {
    signature::Ed25519KeyPair::from_seed_and_public_key(
        &unhex(&i["grant_signer_seed"]),
        &unhex(&i["grant_signer_public"]),
    )
    .unwrap()
}

fn record_vector(key: &[u8; 32], t: &[u8; 32], seq: u64, kind: Kind, plaintext: &str) -> Value {
    let record = seal_record(&cipher(key).unwrap(), t, kind, seq, plaintext.as_bytes()).unwrap();
    json!({
        "nonce": hex(&nonce(seq)),
        "header": hex(&record[..HEADER_LEN]),
        "aad": hex(&[t.as_slice(), &record[..HEADER_LEN]].concat()),
        "record": hex(&record),
    })
}

fn response_vectors(key: &[u8; 32], t: &[u8; 32], list: &Value) -> Vec<Value> {
    let entries = list.as_array().unwrap().iter().enumerate();
    entries
        .map(|(seq, entry)| {
            let kind = match entry["kind"].as_u64().unwrap() {
                2 => Kind::Delta,
                3 => Kind::Final,
                4 => Kind::Error,
                other => panic!("unexpected kind {other}"),
            };
            record_vector(key, t, seq as u64, kind, entry["plaintext"].as_str().unwrap())
        })
        .collect()
}

fn derived_vectors(file: &Value) -> Value {
    let i = &file["inputs"];
    let grant = vector_grant(i).encode().unwrap();
    let s = signer(i).sign(&grant);
    let t = transcript(&grant, s.as_ref(), &array(&i["head_public"]));
    // ECDSA signatures are randomized, so keep a stored one while it is still valid.
    let identity = HeadIdentity::from_pkcs8(&unhex(&i["identity_pkcs8"])).unwrap();
    let stored = &file["derived"]["head_signature"];
    let f = if stored.is_string() && verify_head(&array(&i["identity_public"]), &t, &unhex(stored)).is_ok() {
        unhex(stored)
    } else {
        identity.sign(&t).unwrap().to_vec()
    };
    let keys = derive(&unhex(&file["expected"]["shared_secret"]), &t).unwrap();
    json!({
        "signature": hex(s.as_ref()),
        "transcript_hash": hex(&t),
        "head_signature": hex(&f),
        "request_key": hex(&keys.request[..]),
        "response_key": hex(&keys.response[..]),
        "request": record_vector(&keys.request, &t, 0, Kind::Request, i["request"].as_str().unwrap()),
        "response": response_vectors(&keys.response, &t, &i["response"]),
        "error_response": response_vectors(&keys.response, &t, &i["error_response"]),
    })
}

#[test]
#[ignore = "rewrites the fixture; run only after an intentional format change"]
fn write_room_vectors() {
    let mut file = load();
    file["derived"] = derived_vectors(&file);
    std::fs::write(VECTORS, serde_json::to_string_pretty(&file).unwrap() + "\n").unwrap();
}

// These values were written by hand or taken from published examples.
#[test]
fn fixed_inputs_are_consistent() {
    let file = load();
    let i = &file["inputs"];
    let grant = vector_grant(i);
    let expected = unhex(&file["expected"]["grant"]);
    assert_eq!(hex(&grant.encode().unwrap()), hex(&expected));
    assert_eq!(Grant::decode(&expected).unwrap(), grant);

    let identity = HeadIdentity::from_pkcs8(&unhex(&i["identity_pkcs8"])).unwrap();
    assert_eq!(identity.public_key(), unhex(&i["identity_public"]));
    signer(i);
    for name in ["client_public", "head_public"] {
        let (private, _) = ephemeral().unwrap();
        assert!(agree(private, &array(&i[name]), &[0; 32]).is_ok(), "{name} is not on the curve");
    }
}

#[test]
fn derived_vectors_match() {
    let file = load();
    let (i, derived) = (&file["inputs"], &file["derived"]);
    assert!(derived.is_object(), "{MISSING}");
    assert_eq!(derived, &derived_vectors(&file));

    let grant = vector_grant(i);
    let pin = Pin::for_origin("http://127.0.0.1", Some(array(&i["grant_signer_public"]))).unwrap();
    let encoded = grant.encode().unwrap();
    assert_eq!(pin.verify_grant(&encoded, &unhex(&derived["signature"])).unwrap(), grant);
    let t: [u8; 32] = array(&derived["transcript_hash"]);
    verify_head(&grant.identity_key, &t, &unhex(&derived["head_signature"])).unwrap();

    let keys = derive(&unhex(&file["expected"]["shared_secret"]), &t).unwrap();
    let session = HeadSession(Session { grant, transcript: t, keys });
    let (prompt, _) = session.open_request(&unhex(&derived["request"]["record"]), NOW).unwrap();
    assert!(prompt.is_ok());

    for (name, success) in [("response", true), ("error_response", false)] {
        let key = cipher(&array(&derived["response_key"])).unwrap();
        let mut opener = ResponseOpener { key, transcript: t, seq: 0, total: 0, state: State::Open };
        for entry in derived[name].as_array().unwrap() {
            opener.open(&unhex(&entry["record"])).unwrap();
        }
        assert_eq!(opener.complete().is_ok(), success, "{name}");
    }
}

const SEED: [u8; 32] = [7; 32];

fn coordinator() -> (signature::Ed25519KeyPair, Pin) {
    let key = signature::Ed25519KeyPair::from_seed_unchecked(&SEED).unwrap();
    let public: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    (key, Pin::for_origin("http://127.0.0.1:8080", Some(public)).unwrap())
}

fn identity() -> HeadIdentity {
    // The same generator the agent uses for its enrollment key.
    HeadIdentity::from_pkcs8(&rcgen::KeyPair::generate().unwrap().serialize_der()).unwrap()
}

fn selection() -> Selection {
    Selection {
        room_id: "room".into(),
        model_id: "model".into(),
        quantization: "Q4".into(),
        weights_sha256: [3; 32],
    }
}

fn grant_for(turn: &ClientTurn, head: &HeadIdentity) -> Grant {
    Grant {
        turn_id: turn.turn_id,
        nonce: [2; 32],
        lease_id: "lease".into(),
        room_id: "room".into(),
        chain_id: "chain".into(),
        assign_epoch: 4,
        node_id: "node".into(),
        identity_key: head.public_key().try_into().unwrap(),
        model_id: "model".into(),
        quantization: "Q4".into(),
        weights_sha256: [3; 32],
        client_key: turn.client_key,
        class: Class::Seat,
        ctx_per_slot: 4096,
        max_output: 512,
        issued_at: NOW,
        start_before: NOW + 30,
        end_before: NOW + 900,
    }
}

fn assignment() -> Assignment<'static> {
    Assignment {
        lease_id: "lease",
        room_id: "room",
        chain_id: "chain",
        assign_epoch: 4,
        node_id: "node",
        model_id: "model",
        quantization: "Q4",
        weights_sha256: [3; 32],
        ctx_per_slot: 4096,
        max_output: 512,
    }
}

struct Handshake {
    turn: ClientTurn,
    head: HeadSession,
    offer: Value,
}

fn handshake() -> Handshake {
    let (signer, pin) = coordinator();
    let identity = identity();
    let turn = ClientTurn::new(pin, selection()).unwrap();
    let grant = grant_for(&turn, &identity).encode().unwrap();
    let s = signer.sign(&grant);
    let (hello, head) = identity.accept(&pin, &assignment(), &grant, s.as_ref(), NOW).unwrap();
    let offer = json!({
        "grant": to_base64url(&grant),
        "signature": to_base64url(s.as_ref()),
        "head_key": to_base64url(&hello.head_key),
        "head_signature": to_base64url(&hello.head_signature),
    });
    Handshake { turn, head, offer }
}

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![Message { role: Role::Developer, content: "hello".into() }],
        temperature: None,
        top_p: None,
        top_k: None,
        max_tokens: Some(9000),
        stop: None,
    }
}

fn sealed_turn() -> (Vec<u8>, ResponseOpener, HeadSession) {
    let h = handshake();
    let client = h.turn.verify(h.offer.to_string().as_bytes(), NOW).unwrap();
    let (record, opener) = client.seal_request(&request(), NOW).unwrap();
    (record, opener, h.head)
}

fn streams() -> (ResponseSealer, ResponseOpener) {
    let (record, opener, head) = sealed_turn();
    let (_, sealer) = head.open_request(&record, NOW).unwrap();
    (sealer, opener)
}

const USAGE: Usage = Usage { prompt_tokens: 3, completion_tokens: 2, cached_tokens: 1 };

#[test]
fn completes_a_turn() {
    let (record, mut opener, head) = sealed_turn();
    let (prompt, mut sealer) = head.open_request(&record, NOW).unwrap();
    let prompt = prompt.unwrap();
    assert!(prompt.messages[0].role == Role::System);
    assert_eq!(prompt.messages[0].content, "hello");
    assert_eq!((prompt.max_tokens, prompt.temperature, prompt.top_p, prompt.top_k), (512, 0.7, 1.0, 0));

    let records = sealer.delta("hi").unwrap();
    assert!(matches!(opener.open(&records[0]), Ok(Reply::Delta(text)) if text == "hi"));
    assert_eq!(opener.complete(), Err(Error::Incomplete));
    let last = sealer.finish(FinishReason::Stop, USAGE).unwrap();
    assert!(matches!(
        opener.open(&last),
        Ok(Reply::Final { finish_reason: FinishReason::Stop, usage }) if usage == USAGE
    ));
    assert_eq!(opener.complete(), Ok(()));
    assert_eq!(sealer.delta("late").err(), Some(Error::Closed));
    assert_eq!(sealer.fail(ErrorCode::EngineError).err(), Some(Error::Closed));
}

#[test]
fn reservation_has_only_the_agreed_fields() {
    let turn = ClientTurn::new(coordinator().1, selection()).unwrap();
    let body: Value = serde_json::from_str(&turn.reservation().unwrap()).unwrap();
    let fields = body.as_object().unwrap();
    assert_eq!(fields.len(), 7);
    assert_eq!(body["mode"], MODE);
    for name in ["room_id", "model_id", "quantization", "weights_sha256", "turn_id", "client_key"] {
        assert!(fields.contains_key(name), "{name}");
    }
    assert_eq!(from_base64url(body["turn_id"].as_str().unwrap()).unwrap(), turn.turn_id());
}

#[test]
fn client_rejects_changed_offers() {
    for name in ["grant", "signature", "head_key", "head_signature"] {
        let h = handshake();
        let mut offer = h.offer.clone();
        let mut bytes = from_base64url(offer[name].as_str().unwrap()).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        offer[name] = to_base64url(&bytes).into();
        assert!(h.turn.verify(offer.to_string().as_bytes(), NOW).is_err(), "{name}");
    }

    let h = handshake();
    let repeated = h.offer.to_string().replacen('{', r#"{"grant":"AA","#, 1);
    assert_eq!(h.turn.verify(repeated.as_bytes(), NOW).err(), Some(Error::Encoding));

    let h = handshake();
    let mut extra = h.offer.clone();
    extra["pin"] = "AA".into();
    assert_eq!(h.turn.verify(extra.to_string().as_bytes(), NOW).err(), Some(Error::Encoding));

    let h = handshake();
    let array = json!([h.offer["grant"], h.offer["signature"], h.offer["head_key"], h.offer["head_signature"]]);
    assert_eq!(h.turn.verify(array.to_string().as_bytes(), NOW).err(), Some(Error::Encoding));

    let mut h = handshake();
    h.turn.selection.model_id = "other".into();
    assert_eq!(h.turn.verify(h.offer.to_string().as_bytes(), NOW).err(), Some(Error::Mismatch));

    let mut h = handshake();
    h.turn.pin = Pin([0; 32]);
    assert_eq!(h.turn.verify(h.offer.to_string().as_bytes(), NOW).err(), Some(Error::Signature));

    for now in [NOW + 30, NOW - 6] {
        let h = handshake();
        assert_eq!(h.turn.verify(h.offer.to_string().as_bytes(), now).err(), Some(Error::Time));
    }
}

#[test]
fn head_rejects_grants_for_something_else() {
    let (signer, pin) = coordinator();
    let head = identity();
    let turn = ClientTurn::new(pin, selection()).unwrap();
    let good = grant_for(&turn, &head);
    let attempt = |grant: &Grant, expected: Assignment<'_>| {
        let bytes = grant.encode().unwrap();
        head.accept(&pin, &expected, &bytes, signer.sign(&bytes).as_ref(), NOW).err()
    };
    assert_eq!(attempt(&good, assignment()), None);

    let changes: [fn(&mut Assignment<'static>); 10] = [
        |a| a.lease_id = "x",
        |a| a.room_id = "x",
        |a| a.chain_id = "x",
        |a| a.assign_epoch += 1,
        |a| a.node_id = "x",
        |a| a.model_id = "x",
        |a| a.quantization = "x",
        |a| a.weights_sha256 = [0; 32],
        |a| a.ctx_per_slot -= 1,
        |a| a.max_output -= 1,
    ];
    for change in changes {
        let mut expected = assignment();
        change(&mut expected);
        assert_eq!(attempt(&good, expected), Some(Error::Mismatch));
    }

    let other_identity = grant_for(&turn, &identity());
    assert_eq!(attempt(&other_identity, assignment()), Some(Error::Mismatch));
    let mut off_curve = good.clone();
    off_curve.client_key = [4; 65];
    assert_eq!(attempt(&off_curve, assignment()), Some(Error::Crypto));
    let mut long_start = good.clone();
    long_start.start_before += 1;
    assert_eq!(attempt(&long_start, assignment()), Some(Error::Time));
}

#[test]
fn request_is_authenticated() {
    for at in [0, 8, 12, HEADER_LEN, usize::MAX] {
        let (mut record, _, head) = sealed_turn();
        let at = at.min(record.len() - 1);
        record[at] ^= 1;
        assert!(head.open_request(&record, NOW).is_err(), "byte {at}");
    }
    let (mut record, _, head) = sealed_turn();
    record.push(0);
    assert_eq!(head.open_request(&record, NOW).err(), Some(Error::Record));
    let (record, _, head) = sealed_turn();
    assert_eq!(head.open_request(&record, NOW + 30).err(), Some(Error::Time));
    // A record from another turn has other keys.
    let (record, _, _) = sealed_turn();
    let (_, _, head) = sealed_turn();
    assert_eq!(head.open_request(&record, NOW).err(), Some(Error::Crypto));
}

#[test]
fn invalid_plaintext_gets_an_encrypted_error() {
    let ok = r#"{"messages":[{"role":"user","content":"x"}]}"#;
    let cases = [
        r#"{"messages":[]}"#,
        r#"{"messages":[{"role":"tool","content":"x"}]}"#,
        r#"{"messages":[{"role":{"user":null},"content":"x"}]}"#,
        r#"{"messages":[["user","x"]]}"#,
        r#"{"messages":[{"role":"user","content":"x","content":"y"}]}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"model":"other"}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"top_p":0}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"temperature":2.1}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"stop":[""]}"#,
        r#"{"messages":[{"role":"user","content":"x"}]} {}"#,
    ];
    for (text, valid) in std::iter::once((ok, true)).chain(cases.map(|c| (c, false))) {
        let (_, mut opener, head) = sealed_turn();
        let key = cipher(&head.0.keys.request).unwrap();
        let record = seal_record(&key, &head.0.transcript, Kind::Request, 0, text.as_bytes()).unwrap();
        let (prompt, mut sealer) = head.open_request(&record, NOW).unwrap();
        assert_eq!(prompt.is_ok(), valid, "{text}");
        if let Err(code) = prompt {
            let reply = opener.open(&sealer.fail(code).unwrap());
            assert!(matches!(reply, Ok(Reply::Error(ErrorCode::InvalidRequest))));
            assert_eq!(opener.complete(), Err(Error::Incomplete));
        }
    }
}

#[test]
fn response_order_and_end_are_enforced() {
    // Skipped, repeated and altered records all end the turn.
    let (mut sealer, mut opener) = streams();
    let first = sealer.delta("a").unwrap().remove(0);
    let second = sealer.delta("b").unwrap().remove(0);
    assert_eq!(opener.open(&second).err(), Some(Error::Record));
    assert_eq!(opener.open(&first).err(), Some(Error::Closed));

    let (mut sealer, mut opener) = streams();
    let first = sealer.delta("a").unwrap().remove(0);
    opener.open(&first).unwrap();
    assert_eq!(opener.open(&first).err(), Some(Error::Record));

    let (mut sealer, mut opener) = streams();
    let mut changed = sealer.delta("a").unwrap().remove(0);
    changed[0] = Kind::Final as u8;
    assert_eq!(opener.open(&changed).err(), Some(Error::Crypto));

    let (mut sealer, mut opener) = streams();
    let last = sealer.finish(FinishReason::Length, USAGE).unwrap();
    opener.open(&last).unwrap();
    assert_eq!(opener.open(&last).err(), Some(Error::Closed));
    assert_eq!(opener.complete(), Err(Error::Incomplete));
}

#[test]
fn long_text_is_split_within_limits() {
    let (mut sealer, mut opener) = streams();
    let text = "a\"\\\n\u{1}\u{7f}è🌍".repeat(5000);
    let records = sealer.delta(&text).unwrap();
    assert!(records.len() > 1);
    let mut joined = String::new();
    for record in &records {
        assert!(RecordHeader::check(Direction::Response, record).unwrap().len <= MAX_RESPONSE_LEN);
        match opener.open(record).unwrap() {
            Reply::Delta(part) => joined.push_str(&part),
            _ => panic!("expected a delta"),
        }
    }
    assert_eq!(joined, text);
    assert!(sealer.delta("").unwrap().is_empty());
}

#[test]
fn turn_limits_leave_room_for_the_end() {
    let (mut sealer, _) = streams();
    sealer.seq = MAX_RESPONSE_RECORDS - 1;
    assert_eq!(sealer.delta("x").err(), Some(Error::Limit));
    assert!(sealer.fail(ErrorCode::CapacityUnavailable).is_ok());

    let (mut sealer, _) = streams();
    sealer.total = MAX_RESPONSE_TOTAL - TERMINAL_RESERVE;
    assert_eq!(sealer.delta("x").err(), Some(Error::Limit));
    assert!(sealer.finish(FinishReason::Length, USAGE).is_ok());
}

#[test]
fn headers_are_checked_before_allocation() {
    let header = |kind: u8, seq: u64, len: u32| {
        let mut out = vec![kind];
        out.extend_from_slice(&seq.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        out
    };
    let max = MAX_REQUEST_LEN as u32;
    assert!(RecordHeader::parse(Direction::Request, &header(1, 0, max)).is_ok());
    assert_eq!(RecordHeader::parse(Direction::Request, &header(1, 0, max + 1)), Err(Error::Limit));
    assert_eq!(RecordHeader::parse(Direction::Request, &header(1, 1, 0)), Err(Error::Record));
    assert_eq!(RecordHeader::parse(Direction::Request, &header(2, 0, 0)), Err(Error::Record));
    assert_eq!(RecordHeader::parse(Direction::Response, &header(1, 0, 0)), Err(Error::Record));
    assert_eq!(RecordHeader::parse(Direction::Response, &header(2, MAX_RESPONSE_RECORDS, 0)), Err(Error::Record));
    let over = MAX_RESPONSE_LEN as u32 + 1;
    assert_eq!(RecordHeader::parse(Direction::Response, &header(2, 0, over)), Err(Error::Limit));
    assert!(RecordHeader::parse(Direction::Response, &[2; HEADER_LEN - 1]).is_err());
}

#[test]
fn grant_encoding_is_strict() {
    let turn = ClientTurn::new(coordinator().1, selection()).unwrap();
    let good = grant_for(&turn, &identity());
    let bytes = good.encode().unwrap();
    assert_eq!(Grant::decode(&bytes).unwrap(), good);
    assert!(Grant::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(Grant::decode(&[bytes.as_slice(), &[0]].concat()).is_err());
    for text in [String::new(), "a\0b".into(), "x".repeat(MAX_TEXT_LEN + 1)] {
        let mut grant = good.clone();
        grant.lease_id = text;
        assert!(grant.encode().is_err());
    }
    assert!(from_base64url("AA==").is_err());
    assert!(from_base64url("AB").is_err(), "unused bits must be zero");
}

#[test]
fn production_pin_and_loopback_development_keys() {
    assert_eq!(to_base64url(&PRODUCTION_KEY), "677tobqICGUCPtJIV-1RFajz-Yp6K3Ty2XkvMalrJSA");
    let key = Some([1; 32]);
    for origin in [PRODUCTION_ORIGIN, "https://api.publicompute.com:8444/"] {
        for dev_key in [None, key] {
            let pin = Pin::for_origin(origin, dev_key).unwrap();
            assert!(pin.matches(&PRODUCTION_KEY), "{origin}");
            assert!(!pin.matches(&[1; 32]), "{origin}");
        }
    }
    for origin in [
        "http://127.0.0.1",
        "http://127.0.0.1:8080/",
        "https://localhost:443",
        "http://[::1]",
        "http://[::1]:8080",
    ] {
        assert!(Pin::for_origin(origin, key).is_ok(), "{origin}");
        assert_eq!(Pin::for_origin(origin, None), Err(Error::Disabled), "{origin}");
    }
    for origin in [
        "http://api.publicompute.com:8444",
        "https://api.publicompute.com",
        "https://api.publicompute.com:8444/path",
        "https://example.com",
        "http://198.51.100.1",
        "http://127.0.0.1.example.com",
        "http://localhost.example.com",
        "http://localhost@example.com",
        "http://localhost:80@example.com",
        "http://[::1].example.com",
        "http://127.0.0.1/path",
        "127.0.0.1:8080",
    ] {
        assert_eq!(Pin::for_origin(origin, key), Err(Error::Disabled), "{origin}");
    }
    for host in [PRODUCTION_HOST, "API.PUBLICOMPUTE.COM", "api.publicompute.com."] {
        for addr in ["198.51.100.10:7443", "127.0.0.1:7443"] {
            for dev_key in [None, key] {
                let pin = Pin::for_coordinator(host, addr.parse().unwrap(), dev_key).unwrap();
                assert!(pin.matches(&PRODUCTION_KEY), "{host} {addr}");
                assert!(!pin.matches(&[1; 32]), "{host} {addr}");
            }
        }
    }
    assert!(Pin::for_coordinator("localhost", "127.0.0.1:7443".parse().unwrap(), key).is_ok());
    assert_eq!(Pin::for_coordinator("localhost", "127.0.0.1:7443".parse().unwrap(), None), Err(Error::Disabled));
    assert_eq!(Pin::for_coordinator(PRODUCTION_HOST, "198.51.100.10:8444".parse().unwrap(), key), Err(Error::Disabled));
    assert_eq!(Pin::for_coordinator("example.com", "192.0.2.1:7443".parse().unwrap(), key), Err(Error::Disabled));
    assert_eq!(Pin::for_coordinator("localhost", "192.0.2.1:7443".parse().unwrap(), key), Err(Error::Disabled));
}
