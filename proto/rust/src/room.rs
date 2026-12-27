//! End-to-end encryption between a room member and the first host of a private
//! chain. The coordinator relays these bytes but holds none of the keys that
//! open them.
//!
//! A client calls [`ClientTurn::new`], [`ClientTurn::reservation`],
//! [`ClientTurn::verify`] and [`ClientSession::seal_request`], then feeds every
//! response record to [`ResponseOpener`]. The head calls
//! [`HeadIdentity::accept`] and [`HeadSession::open_request`], then answers
//! through [`ResponseSealer`].
//!
//! All times are Unix seconds supplied by the caller. Tracking used grants,
//! leases and cancellation is also the caller's job.
//!
//! So is enforcing `end_before`: [`ResponseSealer`] and [`ResponseOpener`]
//! never read a clock. Take it from [`ClientSession::grant`] or
//! [`HeadSession::grant`] before the session is consumed, and abandon the turn
//! once it passes.

use std::marker::PhantomData;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use ring::rand::{SecureRandom as _, SystemRandom};
use ring::signature::{self, KeyPair as _};
use ring::{aead, agreement, digest, hkdf};
use serde::de::{self, DeserializeOwned, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

pub const MODE: &str = "ROOM_E2E_V1";
pub const PRODUCTION_ORIGIN: &str = "https://api.publicompute.com:8444";
pub const PRODUCTION_HOST: &str = "api.publicompute.com";
pub const PRODUCTION_PORT: u16 = 7443;
pub const PRODUCTION_KEY: [u8; 32] = [
    0xeb, 0xbe, 0xed, 0xa1, 0xba, 0x88, 0x08, 0x65,
    0x02, 0x3e, 0xd2, 0x48, 0x57, 0xed, 0x51, 0x15,
    0xa8, 0xf3, 0xf9, 0x8a, 0x7a, 0x2b, 0x74, 0xf2,
    0xd9, 0x79, 0x2f, 0x31, 0xa9, 0x6b, 0x25, 0x20,
];

const GRANT_DOMAIN: &[u8] = b"publicompute/room/grant/1";
const HANDSHAKE_DOMAIN: &[u8] = b"publicompute/room/handshake/1";
const REQUEST_LABEL: &[u8] = b"publicompute/room/request/1";
const RESPONSE_LABEL: &[u8] = b"publicompute/room/response/1";

/// Record kind (1 byte), sequence number (8) and ciphertext length (4).
pub const HEADER_LEN: usize = 13;
pub const TAG_LEN: usize = 16;
// The record limits count ciphertext bytes, which is what the header declares.
pub const MAX_REQUEST_LEN: usize = 2 << 20;
pub const MAX_RESPONSE_LEN: usize = 16 << 10;
pub const MAX_RESPONSE_TOTAL: usize = 16 << 20;
pub const MAX_RESPONSE_RECORDS: u64 = 65536;

// Deltas stop early enough to leave space for the terminal record.
const TERMINAL_RESERVE: usize = 256;
const MAX_JSON_LEN: usize = 8 << 10;
const MAX_TEXT_LEN: usize = 256;
const CLOCK_SKEW_S: u64 = 5;
const START_WINDOW_S: u64 = 30;
const MAX_TURN_S: u64 = 15 * 60;

/// An uncompressed SEC1 point on P-256.
pub type PublicKey = [u8; 65];

/// Errors carry no text, so nothing from a peer or a prompt can reach a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// No trusted key exists for this coordinator, so rooms stay unavailable.
    Disabled,
    Encoding,
    Signature,
    Mismatch,
    Time,
    Crypto,
    Record,
    Limit,
    Closed,
    Incomplete,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Disabled => "private rooms are disabled for this coordinator",
            Error::Encoding => "invalid room encoding",
            Error::Signature => "invalid room signature",
            Error::Mismatch => "room grant does not match",
            Error::Time => "room grant is not valid at this time",
            Error::Crypto => "room cryptography failed",
            Error::Record => "invalid room record",
            Error::Limit => "room limit exceeded",
            Error::Closed => "room stream is closed",
            Error::Incomplete => "room response did not complete",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Canonical unpadded base64url, used by the HTTP messages and event data.
pub fn to_base64url(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

pub fn from_base64url(text: &str) -> Result<Vec<u8>> {
    URL_SAFE_NO_PAD.decode(text).map_err(|_| Error::Encoding)
}

fn fixed<const N: usize>(text: &str) -> Result<[u8; N]> {
    from_base64url(text)?.try_into().map_err(|_| Error::Encoding)
}

// Derived struct decoders also accept arrays. Requiring an object leaves a
// single accepted shape, and the derived decoder rejects repeated keys.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OnlyMap<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for OnlyMap<T> {
            type Value = Object<T>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }
        deserializer.deserialize_map(OnlyMap(PhantomData))
    }
}

fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> std::result::Result<T, D::Error> {
    Ok(Object::<T>::deserialize(d)?.0)
}

fn objects<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> std::result::Result<Vec<T>, D::Error> {
    Ok(Vec::<Object<T>>::deserialize(d)?.into_iter().map(|o| o.0).collect())
}

fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let text = std::str::from_utf8(bytes).map_err(|_| Error::Encoding)?;
    serde_json::from_str::<Object<T>>(text).map(|o| o.0).map_err(|_| Error::Encoding)
}

fn to_json<T: Serialize>(value: &T) -> Result<Zeroizing<Vec<u8>>> {
    serde_json::to_vec(value).map(Zeroizing::new).map_err(|_| Error::Encoding)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            return Err(Error::Encoding);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| Error::Encoding)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.array()?))
    }

    fn text(&mut self) -> Result<String> {
        let len = u16::from_be_bytes(self.array()?);
        let text = std::str::from_utf8(self.take(len.into())?).map_err(|_| Error::Encoding)?;
        check_text(text)?;
        Ok(text.to_owned())
    }

    // Curve membership is checked by the library when the key is used.
    fn public_key(&mut self) -> Result<PublicKey> {
        let key: PublicKey = self.array()?;
        check_point(&key)?;
        Ok(key)
    }
}

fn check_text(text: &str) -> Result<()> {
    if text.is_empty() || text.len() > MAX_TEXT_LEN || text.contains('\0') {
        return Err(Error::Encoding);
    }
    Ok(())
}

fn check_point(key: &PublicKey) -> Result<()> {
    if key[0] != 0x04 {
        return Err(Error::Encoding);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Seat = 1,
    Quota = 2,
    Borrowed = 3,
}

/// What the coordinator signs when it assigns a turn to a head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub turn_id: [u8; 32],
    pub nonce: [u8; 32],
    pub lease_id: String,
    pub room_id: String,
    pub chain_id: String,
    pub assign_epoch: u64,
    pub node_id: String,
    pub identity_key: PublicKey,
    pub model_id: String,
    pub quantization: String,
    pub weights_sha256: [u8; 32],
    pub client_key: PublicKey,
    pub class: Class,
    pub ctx_per_slot: u32,
    pub max_output: u32,
    pub issued_at: u64,
    pub start_before: u64,
    pub end_before: u64,
}

impl Grant {
    /// The exact bytes that are signed. Field order is part of the protocol.
    pub fn encode(&self) -> Result<Vec<u8>> {
        fn text(out: &mut Vec<u8>, value: &str) -> Result<()> {
            check_text(value)?;
            out.extend_from_slice(&(value.len() as u16).to_be_bytes());
            out.extend_from_slice(value.as_bytes());
            Ok(())
        }
        check_point(&self.identity_key)?;
        check_point(&self.client_key)?;
        let mut out = GRANT_DOMAIN.to_vec();
        out.extend_from_slice(&self.turn_id);
        out.extend_from_slice(&self.nonce);
        text(&mut out, &self.lease_id)?;
        text(&mut out, &self.room_id)?;
        text(&mut out, &self.chain_id)?;
        out.extend_from_slice(&self.assign_epoch.to_be_bytes());
        text(&mut out, &self.node_id)?;
        out.extend_from_slice(&self.identity_key);
        text(&mut out, &self.model_id)?;
        text(&mut out, &self.quantization)?;
        out.extend_from_slice(&self.weights_sha256);
        out.extend_from_slice(&self.client_key);
        out.push(self.class as u8);
        for value in [self.ctx_per_slot, self.max_output] {
            out.extend_from_slice(&value.to_be_bytes());
        }
        for value in [self.issued_at, self.start_before, self.end_before] {
            out.extend_from_slice(&value.to_be_bytes());
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader(bytes);
        if r.take(GRANT_DOMAIN.len())? != GRANT_DOMAIN {
            return Err(Error::Encoding);
        }
        // Struct fields are evaluated in the order written, which is wire order.
        let grant = Grant {
            turn_id: r.array()?,
            nonce: r.array()?,
            lease_id: r.text()?,
            room_id: r.text()?,
            chain_id: r.text()?,
            assign_epoch: r.u64()?,
            node_id: r.text()?,
            identity_key: r.public_key()?,
            model_id: r.text()?,
            quantization: r.text()?,
            weights_sha256: r.array()?,
            client_key: r.public_key()?,
            class: match r.u8()? {
                1 => Class::Seat,
                2 => Class::Quota,
                3 => Class::Borrowed,
                _ => return Err(Error::Encoding),
            },
            ctx_per_slot: r.u32()?,
            max_output: r.u32()?,
            issued_at: r.u64()?,
            start_before: r.u64()?,
            end_before: r.u64()?,
        };
        // A grant that could never be started or served is refused before anyone acts on it.
        if !r.0.is_empty() || grant.start_before <= grant.issued_at || grant.ctx_per_slot == 0 || grant.max_output == 0 {
            return Err(Error::Encoding);
        }
        Ok(grant)
    }

    fn check_start(&self, now: u64) -> Result<()> {
        let latest_start = self.issued_at.saturating_add(START_WINDOW_S).min(self.end_before);
        if self.issued_at > now.saturating_add(CLOCK_SKEW_S)
            || now >= self.start_before
            || self.start_before < self.issued_at
            || self.start_before > latest_start
            || self.end_before > self.issued_at.saturating_add(MAX_TURN_S)
        {
            return Err(Error::Time);
        }
        Ok(())
    }
}

/// The coordinator key trusted for one origin. The production coordinator uses
/// its built-in key and ignores any development override. Other origins accept
/// only an explicit development key for a loopback coordinator. The development
/// key must come from local configuration, never from the coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pin([u8; 32]);

impl Pin {
    /// For HTTP clients, with an origin such as `https://api.publicompute.com:8444`
    /// or `http://127.0.0.1:8080`.
    pub fn for_origin(origin: &str, development_key: Option<[u8; 32]>) -> Result<Self> {
        if origin.strip_suffix('/').unwrap_or(origin) == PRODUCTION_ORIGIN {
            return Ok(Pin(PRODUCTION_KEY));
        }
        Self::development(is_loopback_origin(origin), development_key)
    }

    /// For agents, which verify the coordinator by TLS server name and socket address.
    pub fn for_coordinator(server_name: &str, address: SocketAddr, development_key: Option<[u8; 32]>) -> Result<Self> {
        let host = server_name.strip_suffix('.').unwrap_or(server_name);
        if host.eq_ignore_ascii_case(PRODUCTION_HOST) && address.port() == PRODUCTION_PORT {
            return Ok(Pin(PRODUCTION_KEY));
        }
        // Only the addresses the other clients accept, not the whole 127.0.0.0/8 block.
        let loopback = address.ip() == Ipv4Addr::LOCALHOST || address.ip() == Ipv6Addr::LOCALHOST;
        Self::development(loopback, development_key)
    }

    fn development(loopback: bool, key: Option<[u8; 32]>) -> Result<Self> {
        match key {
            Some(key) if loopback => Ok(Pin(key)),
            _ => Err(Error::Disabled),
        }
    }

    pub fn matches(&self, capability_key: &[u8]) -> bool {
        self.0.as_slice() == capability_key
    }

    pub fn verify_grant(&self, grant: &[u8], signature: &[u8]) -> Result<Grant> {
        signature::UnparsedPublicKey::new(&signature::ED25519, self.0)
            .verify(grant, signature)
            .map_err(|_| Error::Signature)?;
        Grant::decode(grant)
    }
}

// The same three host names the browser client accepts, spelled the same way.
fn is_loopback_origin(origin: &str) -> bool {
    let Some(rest) = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://")) else {
        return false;
    };
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    ["localhost", "127.0.0.1", "[::1]"].iter().any(|host| {
        rest.strip_prefix(host).is_some_and(|after| {
            after.is_empty()
                || after
                    .strip_prefix(':')
                    .is_some_and(|port| port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok())
        })
    })
}

fn transcript(grant: &[u8], signature: &[u8], head_key: &PublicKey) -> [u8; 32] {
    let mut context = digest::Context::new(&digest::SHA256);
    for part in [HANDSHAKE_DOMAIN, grant, signature, head_key] {
        context.update(part);
    }
    let mut out = [0; 32];
    out.copy_from_slice(context.finish().as_ref());
    out
}

struct Keys {
    request: Zeroizing<[u8; 32]>,
    response: Zeroizing<[u8; 32]>,
}

fn derive(shared: &[u8], transcript: &[u8; 32]) -> Result<Keys> {
    let secret = hkdf::Salt::new(hkdf::HKDF_SHA256, transcript).extract(shared);
    let expand = |label: &[u8]| -> Result<Zeroizing<[u8; 32]>> {
        let mut key = Zeroizing::new([0; 32]);
        secret
            .expand(&[label], hkdf::HKDF_SHA256)
            .and_then(|okm| okm.fill(&mut key[..]))
            .map_err(|_| Error::Crypto)?;
        Ok(key)
    };
    Ok(Keys { request: expand(REQUEST_LABEL)?, response: expand(RESPONSE_LABEL)? })
}

fn ephemeral() -> Result<(agreement::EphemeralPrivateKey, PublicKey)> {
    let private = agreement::EphemeralPrivateKey::generate(&agreement::ECDH_P256, &SystemRandom::new())
        .map_err(|_| Error::Crypto)?;
    let public = private.compute_public_key().map_err(|_| Error::Crypto)?;
    let public: PublicKey = public.as_ref().try_into().map_err(|_| Error::Crypto)?;
    Ok((private, public))
}

// Consuming the private key lets each ephemeral secret be used only once.
fn agree(private: agreement::EphemeralPrivateKey, peer: &PublicKey, transcript: &[u8; 32]) -> Result<Keys> {
    let peer = agreement::UnparsedPublicKey::new(&agreement::ECDH_P256, peer);
    agreement::agree_ephemeral(private, &peer, |shared| derive(shared, transcript)).map_err(|_| Error::Crypto)?
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Request,
    Response,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Request = 1,
    Delta = 2,
    Final = 3,
    Error = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordHeader {
    pub kind: Kind,
    pub seq: u64,
    pub len: usize,
}

impl RecordHeader {
    /// Check the first [`HEADER_LEN`] bytes before allocating for the rest.
    /// These fields are authenticated only when the record is opened.
    pub fn parse(direction: Direction, bytes: &[u8]) -> Result<Self> {
        let mut r = Reader(bytes);
        let (kind, seq, len) = (r.u8()?, r.u64()?, r.u32()?);
        let len = usize::try_from(len).map_err(|_| Error::Limit)?;
        let kind = match (direction, kind) {
            (Direction::Request, 1) => Kind::Request,
            (Direction::Response, 2) => Kind::Delta,
            (Direction::Response, 3) => Kind::Final,
            (Direction::Response, 4) => Kind::Error,
            _ => return Err(Error::Record),
        };
        let (max_len, records) = match direction {
            Direction::Request => (MAX_REQUEST_LEN, 1),
            Direction::Response => (MAX_RESPONSE_LEN, MAX_RESPONSE_RECORDS),
        };
        if seq >= records {
            return Err(Error::Record);
        }
        if len > max_len {
            return Err(Error::Limit);
        }
        Ok(RecordHeader { kind, seq, len })
    }

    /// Size of the whole record, including header and tag.
    pub fn record_len(&self) -> usize {
        HEADER_LEN + self.len + TAG_LEN
    }

    /// Check a complete record, with no missing or extra bytes.
    pub fn check(direction: Direction, record: &[u8]) -> Result<Self> {
        let header = Self::parse(direction, record)?;
        if record.len() != header.record_len() {
            return Err(Error::Record);
        }
        Ok(header)
    }
}

// Each direction has its own key, so the sequence number alone keeps nonces unique.
fn nonce(seq: u64) -> [u8; 12] {
    let mut nonce = [0; 12];
    nonce[4..].copy_from_slice(&seq.to_be_bytes());
    nonce
}

fn cipher(key: &[u8; 32]) -> Result<aead::LessSafeKey> {
    let key = aead::UnboundKey::new(&aead::AES_256_GCM, key).map_err(|_| Error::Crypto)?;
    Ok(aead::LessSafeKey::new(key))
}

fn seal_record(key: &aead::LessSafeKey, transcript: &[u8; 32], kind: Kind, seq: u64, plaintext: &[u8]) -> Result<Vec<u8>> {
    let mut record = vec![kind as u8];
    record.extend_from_slice(&seq.to_be_bytes());
    let len = u32::try_from(plaintext.len()).map_err(|_| Error::Limit)?;
    record.extend_from_slice(&len.to_be_bytes());
    let aad = [transcript.as_slice(), &record].concat();
    // Reserve the tag space up front so no plaintext copy is left by a reallocation.
    let mut body = Vec::with_capacity(plaintext.len() + TAG_LEN);
    body.extend_from_slice(plaintext);
    key.seal_in_place_append_tag(aead::Nonce::assume_unique_for_key(nonce(seq)), aead::Aad::from(aad), &mut body)
        .map_err(|_| Error::Crypto)?;
    record.append(&mut body);
    Ok(record)
}

// The caller has already checked the header against the whole record.
fn open_record(key: &aead::LessSafeKey, transcript: &[u8; 32], seq: u64, record: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
    let (header, body) = record.split_at(HEADER_LEN);
    let aad = [transcript.as_slice(), header].concat();
    let mut body = Zeroizing::new(body.to_vec());
    let len = key
        .open_in_place(aead::Nonce::assume_unique_for_key(nonce(seq)), aead::Aad::from(aad), &mut body[..])
        .map_err(|_| Error::Crypto)?
        .len();
    body.truncate(len);
    Ok(body)
}

/// The assignment the head holds when a turn is offered to it.
#[derive(Debug, Clone, Copy)]
pub struct Assignment<'a> {
    pub lease_id: &'a str,
    pub room_id: &'a str,
    pub chain_id: &'a str,
    pub assign_epoch: u64,
    pub node_id: &'a str,
    pub model_id: &'a str,
    pub quantization: &'a str,
    pub weights_sha256: [u8; 32],
    /// Largest context and output the head can serve for this model.
    pub ctx_per_slot: u32,
    pub max_output: u32,
}

impl Assignment<'_> {
    fn covers(&self, g: &Grant) -> bool {
        g.lease_id == self.lease_id
            && g.room_id == self.room_id
            && g.chain_id == self.chain_id
            && g.assign_epoch == self.assign_epoch
            && g.node_id == self.node_id
            && g.model_id == self.model_id
            && g.quantization == self.quantization
            && g.weights_sha256 == self.weights_sha256
            && (1..=self.ctx_per_slot).contains(&g.ctx_per_slot)
            && (1..=self.max_output).contains(&g.max_output)
    }
}

/// The head's answer to a verified offer.
pub struct HeadHello {
    pub head_key: PublicKey,
    pub head_signature: [u8; 64],
}

/// The node's enrollment key. It signs only handshakes for verified grants.
pub struct HeadIdentity(signature::EcdsaKeyPair);

impl HeadIdentity {
    /// Load an ECDSA P-256 private key in PKCS #8 DER form.
    pub fn from_pkcs8(der: &[u8]) -> Result<Self> {
        signature::EcdsaKeyPair::from_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, der, &SystemRandom::new())
            .map(HeadIdentity)
            .map_err(|_| Error::Encoding)
    }

    pub fn public_key(&self) -> &[u8] {
        self.0.public_key().as_ref()
    }

    fn sign(&self, transcript: &[u8; 32]) -> Result<[u8; 64]> {
        let signature = self.0.sign(&SystemRandom::new(), transcript).map_err(|_| Error::Crypto)?;
        signature.as_ref().try_into().map_err(|_| Error::Crypto)
    }

    /// Verify an offered grant and create this turn's keys.
    pub fn accept(
        &self,
        pin: &Pin,
        assignment: &Assignment<'_>,
        grant: &[u8],
        signature: &[u8],
        now: u64,
    ) -> Result<(HeadHello, HeadSession)> {
        let parsed = pin.verify_grant(grant, signature)?;
        if parsed.identity_key.as_slice() != self.public_key() || !assignment.covers(&parsed) {
            return Err(Error::Mismatch);
        }
        parsed.check_start(now)?;
        let (private, head_key) = ephemeral()?;
        let transcript = transcript(grant, signature, &head_key);
        // Key agreement also rejects a client point outside the curve before anything is signed.
        let keys = agree(private, &parsed.client_key, &transcript)?;
        let head_signature = self.sign(&transcript)?;
        Ok((HeadHello { head_key, head_signature }, HeadSession(Session { grant: parsed, transcript, keys })))
    }
}

/// The room and model fixed by the user before anything is serialized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub room_id: String,
    pub model_id: String,
    pub quantization: String,
    pub weights_sha256: [u8; 32],
}

#[derive(Serialize)]
struct Reservation<'a> {
    mode: &'a str,
    room_id: &'a str,
    model_id: &'a str,
    quantization: &'a str,
    weights_sha256: String,
    turn_id: String,
    client_key: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Offer {
    grant: String,
    signature: String,
    head_key: String,
    head_signature: String,
}

/// A client turn waiting for the head. Every turn has a new ID and key pair.
pub struct ClientTurn {
    pin: Pin,
    selection: Selection,
    turn_id: [u8; 32],
    private: agreement::EphemeralPrivateKey,
    client_key: PublicKey,
}

impl ClientTurn {
    pub fn new(pin: Pin, selection: Selection) -> Result<Self> {
        for text in [&selection.room_id, &selection.model_id, &selection.quantization] {
            check_text(text)?;
        }
        let mut turn_id = [0; 32];
        SystemRandom::new().fill(&mut turn_id).map_err(|_| Error::Crypto)?;
        let (private, client_key) = ephemeral()?;
        Ok(ClientTurn { pin, selection, turn_id, private, client_key })
    }

    pub fn turn_id(&self) -> &[u8; 32] {
        &self.turn_id
    }

    /// JSON body of the request that reserves the turn.
    pub fn reservation(&self) -> Result<String> {
        serde_json::to_string(&Reservation {
            mode: MODE,
            room_id: &self.selection.room_id,
            model_id: &self.selection.model_id,
            quantization: &self.selection.quantization,
            weights_sha256: to_base64url(&self.selection.weights_sha256),
            turn_id: to_base64url(&self.turn_id),
            client_key: to_base64url(&self.client_key),
        })
        .map_err(|_| Error::Encoding)
    }

    /// Verify both signatures and the selection before any text can be sealed.
    pub fn verify(self, response: &[u8], now: u64) -> Result<ClientSession> {
        if response.len() > MAX_JSON_LEN {
            return Err(Error::Limit);
        }
        let offer: Offer = parse_json(response)?;
        let grant_bytes = from_base64url(&offer.grant)?;
        let signature: [u8; 64] = fixed(&offer.signature)?;
        let head_key: PublicKey = fixed(&offer.head_key)?;
        let head_signature: [u8; 64] = fixed(&offer.head_signature)?;
        check_point(&head_key)?;
        let grant = self.pin.verify_grant(&grant_bytes, &signature)?;
        if grant.turn_id != self.turn_id
            || grant.client_key != self.client_key
            || grant.room_id != self.selection.room_id
            || grant.model_id != self.selection.model_id
            || grant.quantization != self.selection.quantization
            || grant.weights_sha256 != self.selection.weights_sha256
        {
            return Err(Error::Mismatch);
        }
        grant.check_start(now)?;
        // The head key must be fresh: neither our own point nor the long lived identity.
        if head_key == self.client_key || head_key == grant.identity_key {
            return Err(Error::Mismatch);
        }
        let transcript = transcript(&grant_bytes, &signature, &head_key);
        verify_head(&grant.identity_key, &transcript, &head_signature)?;
        let keys = agree(self.private, &head_key, &transcript)?;
        Ok(ClientSession(Session { grant, transcript, keys }))
    }
}

// Both valid values of `s` are accepted; signatures are never used as identifiers.
fn verify_head(identity_key: &PublicKey, transcript: &[u8; 32], signature: &[u8]) -> Result<()> {
    signature::UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, identity_key)
        .verify(transcript, signature)
        .map_err(|_| Error::Signature)
}

struct Session {
    grant: Grant,
    transcript: [u8; 32],
    keys: Keys,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
}

impl TryFrom<String> for Role {
    type Error = &'static str;
    fn try_from(text: String) -> std::result::Result<Self, Self::Error> {
        match text.as_str() {
            "system" => Ok(Role::System),
            "developer" => Ok(Role::Developer),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            _ => Err("unknown role"),
        }
    }
}

// Types holding chat text deliberately do not implement `Debug`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// The plaintext of a request record.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    #[serde(deserialize_with = "objects")]
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
}

/// A validated request with the same defaults and limits as the public chat API.
pub struct Prompt {
    pub messages: Vec<Message>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_tokens: u32,
    pub stop: Vec<String>,
}

impl ChatRequest {
    fn into_prompt(self, max_output: u32) -> Option<Prompt> {
        let temperature = self.temperature.unwrap_or(0.7);
        let top_p = self.top_p.unwrap_or(1.0);
        let top_k = self.top_k.unwrap_or(0);
        let max_tokens = match self.max_tokens {
            None => max_output,
            Some(n) if n >= 1 => u32::try_from(n).map_or(max_output, |n| n.min(max_output)),
            Some(_) => return None,
        };
        let stop = self.stop.unwrap_or_default();
        if self.messages.is_empty()
            || self.messages.len() > 1000
            || !(0.0..=2.0).contains(&temperature)
            || !(top_p > 0.0 && top_p <= 1.0)
            || !(0..=1000).contains(&top_k)
            || stop.len() > 4
            || stop.iter().any(|s| s.is_empty() || s.len() > 64)
        {
            return None;
        }
        let mut messages = self.messages;
        for message in &mut messages {
            if message.role == Role::Developer {
                message.role = Role::System;
            }
        }
        Some(Prompt {
            messages,
            temperature: temperature as f32,
            top_p: top_p as f32,
            top_k: top_k as u32,
            max_tokens,
            stop,
        })
    }
}

/// The client side after the head has been authenticated.
pub struct ClientSession(Session);

impl ClientSession {
    pub fn grant(&self) -> &Grant {
        &self.0.grant
    }

    /// Seal the only request of this turn. Taking `self` prevents a second use of the nonce.
    pub fn seal_request(self, request: &ChatRequest, now: u64) -> Result<(Vec<u8>, ResponseOpener)> {
        let Session { grant, transcript, keys } = self.0;
        grant.check_start(now)?;
        // JSON has no way to carry these and would silently turn them into defaults.
        if [request.temperature, request.top_p].into_iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Encoding);
        }
        let plaintext = to_json(request)?;
        if plaintext.len() > MAX_REQUEST_LEN {
            return Err(Error::Limit);
        }
        let record = seal_record(&cipher(&keys.request)?, &transcript, Kind::Request, 0, &plaintext)?;
        let opener = ResponseOpener { key: cipher(&keys.response)?, transcript, seq: 0, total: 0, state: State::Open };
        Ok((record, opener))
    }
}

/// The head side, waiting for the sealed request.
pub struct HeadSession(Session);

impl HeadSession {
    pub fn grant(&self) -> &Grant {
        &self.0.grant
    }

    /// Open the request. Any failure drops the keys, so a turn gets one attempt.
    ///
    /// An authenticated but unacceptable request still returns a sealer, so
    /// the head can report the enclosed code to the client.
    pub fn open_request(
        self,
        record: &[u8],
        now: u64,
    ) -> Result<(std::result::Result<Prompt, ErrorCode>, ResponseSealer)> {
        let Session { grant, transcript, keys } = self.0;
        grant.check_start(now)?;
        let header = RecordHeader::check(Direction::Request, record)?;
        let plaintext = open_record(&cipher(&keys.request)?, &transcript, header.seq, record)?;
        let prompt = parse_json::<ChatRequest>(&plaintext)
            .ok()
            .and_then(|r| r.into_prompt(grant.max_output))
            .ok_or(ErrorCode::InvalidRequest);
        let sealer = ResponseSealer { key: cipher(&keys.response)?, transcript, seq: 0, total: 0, closed: false };
        Ok((prompt, sealer))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum FinishReason {
    Stop,
    Length,
}

impl TryFrom<String> for FinishReason {
    type Error = &'static str;
    fn try_from(text: String) -> std::result::Result<Self, Self::Error> {
        match text.as_str() {
            "stop" => Ok(FinishReason::Stop),
            "length" => Ok(FinishReason::Length),
            _ => Err("unknown finish reason"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", try_from = "String")]
pub enum ErrorCode {
    InvalidRequest,
    ContextTooLong,
    EngineError,
    OutOfMemory,
    CapacityUnavailable,
}

impl TryFrom<String> for ErrorCode {
    type Error = &'static str;
    fn try_from(text: String) -> std::result::Result<Self, Self::Error> {
        match text.as_str() {
            "invalid_request" => Ok(ErrorCode::InvalidRequest),
            "context_too_long" => Ok(ErrorCode::ContextTooLong),
            "engine_error" => Ok(ErrorCode::EngineError),
            "out_of_memory" => Ok(ErrorCode::OutOfMemory),
            "capacity_unavailable" => Ok(ErrorCode::CapacityUnavailable),
            _ => Err("unknown error code"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeltaBody {
    text: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FinalBody {
    finish_reason: FinishReason,
    #[serde(deserialize_with = "object")]
    usage: Usage,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ErrorBody {
    code: ErrorCode,
}

/// One authenticated response record.
pub enum Reply {
    Delta(String),
    Final { finish_reason: FinishReason, usage: Usage },
    Error(ErrorCode),
}

// Split on character boundaries, counting the bytes that JSON escaping adds.
fn split_text(text: &str) -> Vec<&str> {
    const SPACE: usize = MAX_RESPONSE_LEN - br#"{"text":""}"#.len();
    let mut chunks = Vec::new();
    let (mut start, mut size) = (0, 0);
    for (at, c) in text.char_indices() {
        let escaped = match c {
            '"' | '\\' | '\u{8}' | '\u{c}' | '\n' | '\r' | '\t' => 2,
            '\0'..='\u{1f}' => 6,
            _ => c.len_utf8(),
        };
        if size + escaped > SPACE {
            chunks.push(&text[start..at]);
            (start, size) = (at, 0);
        }
        size += escaped;
    }
    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

/// Seals the head's ordered response. Nothing can follow the terminal record.
/// The caller must stop using it at the grant's `end_before`.
pub struct ResponseSealer {
    key: aead::LessSafeKey,
    transcript: [u8; 32],
    seq: u64,
    total: usize,
    closed: bool,
}

impl ResponseSealer {
    /// Seal text, split into as many records as needed. When the turn limit
    /// is reached nothing is sealed and a terminal record can still be sent.
    pub fn delta(&mut self, text: &str) -> Result<Vec<Vec<u8>>> {
        if self.closed {
            return Err(Error::Closed);
        }
        let bodies = split_text(text)
            .into_iter()
            .map(|chunk| to_json(&DeltaBody { text: chunk.to_owned() }))
            .collect::<Result<Vec<_>>>()?;
        let bytes: usize = bodies.iter().map(|b| b.len()).sum();
        if self.seq + bodies.len() as u64 >= MAX_RESPONSE_RECORDS
            || self.total + bytes + TERMINAL_RESERVE > MAX_RESPONSE_TOTAL
        {
            return Err(Error::Limit);
        }
        bodies.iter().map(|body| self.record(Kind::Delta, body)).collect()
    }

    pub fn finish(&mut self, finish_reason: FinishReason, usage: Usage) -> Result<Vec<u8>> {
        self.terminal(Kind::Final, &to_json(&FinalBody { finish_reason, usage })?)
    }

    pub fn fail(&mut self, code: ErrorCode) -> Result<Vec<u8>> {
        self.terminal(Kind::Error, &to_json(&ErrorBody { code })?)
    }

    fn terminal(&mut self, kind: Kind, body: &[u8]) -> Result<Vec<u8>> {
        if self.closed {
            return Err(Error::Closed);
        }
        let record = self.record(kind, body);
        self.closed = true;
        record
    }

    fn record(&mut self, kind: Kind, body: &[u8]) -> Result<Vec<u8>> {
        // Spend the sequence number first: it must not be reused even after an error.
        let seq = self.seq;
        self.seq += 1;
        self.total += body.len();
        let record = seal_record(&self.key, &self.transcript, kind, seq, body);
        self.closed |= record.is_err();
        record
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Open,
    Succeeded,
    ReportedError,
    Broken,
}

/// Opens response records in order. Any invalid input makes the turn fail.
/// The caller must refuse records received after the grant's `end_before`.
pub struct ResponseOpener {
    key: aead::LessSafeKey,
    transcript: [u8; 32],
    seq: u64,
    total: usize,
    state: State,
}

impl ResponseOpener {
    pub fn open(&mut self, record: &[u8]) -> Result<Reply> {
        // Data after a terminal record also cancels an earlier success.
        let reply = match self.state {
            State::Open => self.next(record),
            _ => Err(Error::Closed),
        };
        if reply.is_err() {
            self.state = State::Broken;
        }
        reply
    }

    fn next(&mut self, record: &[u8]) -> Result<Reply> {
        let header = RecordHeader::check(Direction::Response, record)?;
        if header.seq != self.seq {
            return Err(Error::Record);
        }
        // The last allowed record has to be the terminal one.
        if self.total + header.len > MAX_RESPONSE_TOTAL
            || (header.kind == Kind::Delta && header.seq == MAX_RESPONSE_RECORDS - 1)
        {
            return Err(Error::Limit);
        }
        let body = open_record(&self.key, &self.transcript, header.seq, record)?;
        let (reply, state) = match header.kind {
            Kind::Delta => (Reply::Delta(parse_json::<DeltaBody>(&body)?.text), State::Open),
            Kind::Final => {
                let FinalBody { finish_reason, usage } = parse_json(&body)?;
                (Reply::Final { finish_reason, usage }, State::Succeeded)
            }
            Kind::Error => (Reply::Error(parse_json::<ErrorBody>(&body)?.code), State::ReportedError),
            Kind::Request => return Err(Error::Record),
        };
        self.seq += 1;
        self.total += header.len;
        self.state = state;
        Ok(reply)
    }

    /// Call at end of stream. Only an authenticated final record means success.
    pub fn complete(&self) -> Result<()> {
        match self.state {
            State::Succeeded => Ok(()),
            _ => Err(Error::Incomplete),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod strictness_tests {
    use super::*;

    #[test]
    fn decode_refuses_grants_that_cannot_be_served() {
        let good = Grant {
            turn_id: [1; 32],
            nonce: [2; 32],
            lease_id: "lease".into(),
            room_id: "room".into(),
            chain_id: "chain".into(),
            assign_epoch: 1,
            node_id: "node".into(),
            identity_key: [4; 65],
            model_id: "model".into(),
            quantization: "Q4".into(),
            weights_sha256: [3; 32],
            client_key: [4; 65],
            class: Class::Seat,
            ctx_per_slot: 1,
            max_output: 1,
            issued_at: 100,
            start_before: 101,
            end_before: 200,
        };
        assert!(Grant::decode(&good.encode().unwrap()).is_ok());
        let changes: [fn(&mut Grant); 4] = [
            |g| g.start_before = g.issued_at,
            |g| g.start_before = g.issued_at - 1,
            |g| g.ctx_per_slot = 0,
            |g| g.max_output = 0,
        ];
        for change in changes {
            let mut bad = good.clone();
            change(&mut bad);
            assert_eq!(Grant::decode(&bad.encode().unwrap()), Err(Error::Encoding));
        }
    }

    #[test]
    fn loopback_pins_match_the_browser_hosts() {
        let key = Some([1; 32]);
        for origin in ["http://127.0.0.2", "http://[0:0:0:0:0:0:0:1]", "http://[127.0.0.1]", "http://127.0.0.1:+80"] {
            assert_eq!(Pin::for_origin(origin, key), Err(Error::Disabled), "{origin}");
        }
        assert!(Pin::for_coordinator("localhost", "[::1]:7443".parse().unwrap(), key).is_ok());
        assert_eq!(Pin::for_coordinator("localhost", "127.0.0.2:7443".parse().unwrap(), key), Err(Error::Disabled));
    }
}
