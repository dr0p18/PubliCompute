//! `ROOM_E2E_V1` capability verification, grant admission, and head request routing.

use super::{Attivo, HeadConnection, Role, StageAssign, Stages};
use anyhow::{ensure, Context, Result};
use prost::Message;
use publicompute_proto::{
    node::{stage_status::State, ChainCapability, RoomTurn, SignedCapability},
    room::{self, Assignment, Grant, HeadHello, HeadIdentity, HeadSession, Pin},
};
use std::{collections::HashMap, net::SocketAddr, sync::Arc};

const MAX_REPLAY_ENTRIES: usize = 4096;

pub(super) struct RoomIdentity {
    node_id: String,
    pin: Pin,
    signer: HeadIdentity,
    confirmed: bool,
}

pub struct RoomHead {
    pub link: Arc<HeadConnection>,
    pub slots: u32,
    pub groups: u32,
    pub grant: Grant,
    offer: RoomTurn,
}

impl RoomHead {
    pub fn affinity_owner(&self) -> &[u8] {
        &self.offer.affinity_owner
    }

    pub fn member_key(&self) -> &[u8] {
        &self.offer.member_key
    }

    pub fn valid_slot(&self, slot: u32) -> bool {
        if self.slots == 0 {
            return false;
        }
        let groups = self.groups.clamp(1, self.slots);
        let (group, local) = (slot >> 16, slot & 0xffff);
        let per_group = self.slots / groups + u32::from(group < self.slots % groups);
        group < groups && local < per_group
    }
}

fn coordinator_pin(server_name: &str, address: SocketAddr, key: Option<[u8; 32]>) -> Option<Pin> {
    Pin::for_coordinator(server_name, address, key).ok()
}

fn parse_dev_pin_env() -> Option<[u8; 32]> {
    let value = std::env::var("PUBLICOMPUTE_ROOM_DEV_PIN").ok()?;
    room::from_base64url(value.trim()).ok()?.try_into().ok()
}

fn check_p256_point(point: &room::PublicKey) -> Result<()> {
    use ring::{agreement, rand::SystemRandom};
    let ephemeral = agreement::EphemeralPrivateKey::generate(&agreement::ECDH_P256, &SystemRandom::new())
        .map_err(|_| anyhow::anyhow!("room key check failed"))?;
    let peer = agreement::UnparsedPublicKey::new(&agreement::ECDH_P256, point);
    agreement::agree_ephemeral(ephemeral, &peer, |_| ())
        .map_err(|_| anyhow::anyhow!("invalid room client key"))
}

impl Stages {
    pub fn configure_rooms(&self, server_name: &str, address: SocketAddr, identity: &crate::identity::Identity) {
        self.configure_rooms_with_pin(server_name, address, identity, parse_dev_pin_env());
    }

    pub fn configure_rooms_with_pin(&self, server_name: &str, address: SocketAddr, identity: &crate::identity::Identity, key: Option<[u8; 32]>) {
        let room = (|| {
            let pin = coordinator_pin(server_name, address, key)?;
            let signer = identity.room_signer().ok()?;
            Some(RoomIdentity { node_id: identity.node_id.clone(), pin, signer, confirmed: false })
        })();
        self.interno.lock().unwrap().room_identity = room;
    }

    pub fn rooms_configured(&self) -> bool {
        let i = self.interno.lock().unwrap();
        self.cfg.ca_path.is_some() && self.cfg.stage_bin.is_file()
            && i.tls.cert.is_some() && i.tls.key.is_some() && i.room_identity.is_some()
    }

    pub(super) fn confirm_room_pin(&self, key: &[u8]) {
        if let Some(identity) = &mut self.interno.lock().unwrap().room_identity {
            identity.confirmed = identity.pin.matches(key);
        }
    }

    pub(super) fn room_capability(&self, a: &StageAssign) -> Result<Option<ChainCapability>> {
        if a.room_id.is_empty() {
            return Ok(None);
        }
        let i = self.interno.lock().unwrap();
        let identity = i.room_identity.as_ref().filter(|id| id.confirmed).context("room signing pin unavailable")?;
        let key = i.room_capability_key.as_deref().context("room signing key unavailable")?;
        ensure!(identity.pin.matches(key), "room signing pin mismatch");
        verify_assignment(a, key, &identity.node_id, crate::network::unix_seconds()).map(Some)
    }

    pub fn has_room_assignment(&self) -> bool {
        let i = self.interno.lock().unwrap();
        i.attivo.as_ref().is_some_and(|active| !active.room_id.is_empty())
    }

    // Verify offer bounds, pinned coordinator signature, active head/lease/identity,
    // P-256 client key, clock window, seat-only member tag, and nonce replay cache.
    pub fn admit_room(&self, lease_id: &str, offer: RoomTurn, seen: &mut HashMap<[u8; 32], u64>, now: u64) -> Result<RoomHead> {
        ensure!(offer.grant.len() <= 2048 && offer.signature.len() == 64
            && matches!(offer.affinity_owner.len(), 0 | 16) && matches!(offer.member_key.len(), 0 | 16), "invalid room offer");
        let i = self.interno.lock().unwrap();
        let identity = i.room_identity.as_ref().filter(|id| id.confirmed).context("room identity unavailable")?;
        let grant = identity.pin.verify_grant(&offer.grant, &offer.signature)?;
        let active = i.attivo.as_ref().filter(|a| room_matches(a, &grant, now)).context("room head assignment changed")?;
        let link = i.link.as_ref().filter(|link| link.aperto()).context("room service unavailable")?.clone();
        ensure!(grant.lease_id == lease_id && grant.node_id == identity.node_id
            && grant.identity_key.as_slice() == identity.signer.public_key(), "room grant identity mismatch");
        check_p256_point(&grant.client_key)?;
        ensure!(grant.issued_at <= now.saturating_add(5) && grant.start_before > now
            && grant.start_before <= grant.issued_at.saturating_add(30).min(grant.end_before)
            && grant.end_before <= grant.issued_at.saturating_add(15 * 60), "room grant expired or outside its time window");
        ensure!(grant.class == room::Class::Seat || offer.member_key.is_empty(), "unexpected room member tag");
        seen.retain(|_, expiry| *expiry > now);
        ensure!(seen.len() < MAX_REPLAY_ENTRIES && !seen.contains_key(&grant.nonce), "room replay or admission limit");
        seen.insert(grant.nonce, grant.start_before.saturating_add(5));
        Ok(RoomHead { link, slots: active.slots, groups: active.groups, grant, offer })
    }

    pub fn room_hello(&self, head: &RoomHead, now: u64) -> Result<(HeadHello, HeadSession)> {
        let i = self.interno.lock().unwrap();
        let identity = i.room_identity.as_ref().filter(|id| id.confirmed).context("room identity unavailable")?;
        let grant = &head.grant;
        let active = i.attivo.as_ref().filter(|a| room_matches(a, grant, now)).context("room head assignment changed")?;
        ensure!(i.link.as_ref().is_some_and(|link| link.aperto() && Arc::ptr_eq(link, &head.link)), "room service changed");
        let assignment = Assignment {
            lease_id: &grant.lease_id,
            room_id: &active.room_id,
            chain_id: &active.chain_id,
            assign_epoch: active.epoch,
            node_id: &identity.node_id,
            model_id: &grant.model_id,
            quantization: &grant.quantization,
            weights_sha256: grant.weights_sha256,
            ctx_per_slot: active.ctx_per_slot,
            // The grant supplies the catalog limit and the head also caps output to its context.
            max_output: u32::MAX,
        };
        Ok(identity.signer.accept(&identity.pin, &assignment, &head.offer.grant, &head.offer.signature, now)?)
    }

    pub fn room_is_current(&self, head: &RoomHead, now: u64) -> bool {
        let i = self.interno.lock().unwrap();
        i.room_identity.as_ref().is_some_and(|id| id.confirmed)
            && i.attivo.as_ref().is_some_and(|a| room_matches(a, &head.grant, now))
            && i.link.as_ref().is_some_and(|link| link.aperto() && Arc::ptr_eq(link, &head.link))
    }
}

// Require exact match on room, chain, epoch, ctx, model, digest, and live capability expiry.
fn room_matches(active: &Attivo, grant: &Grant, now: u64) -> bool {
    !active.closing && active.role == Role::Head && matches!(active.last.state(), State::Ready | State::Running)
        && active.room_id == grant.room_id && active.chain_id == grant.chain_id && active.epoch == grant.assign_epoch
        && active.ctx_per_slot == grant.ctx_per_slot
        && now < grant.end_before
        && active.room_capability.as_ref().is_some_and(|cap| cap.expires_unix > now as i64)
        && active.model.as_ref().is_some_and(|model| model.model_id == grant.model_id && model.quantization == grant.quantization
            && model.weights_sha256 == grant.weights_sha256)
}

fn check_label(value: &str) -> bool {
    !value.is_empty() && value.len() <= 256 && !value.contains('\0')
}

fn verify_assignment(a: &StageAssign, key: &[u8], node_id: &str, now: u64) -> Result<ChainCapability> {
    ensure!(check_label(&a.room_id) && check_label(&a.chain_id) && a.assign_epoch != 0 && a.capability.len() <= 64 << 10,
        "invalid room assignment");
    let envelope = SignedCapability::decode(a.capability.as_slice())?;
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, key)
        .verify(&envelope.body, &envelope.signature).map_err(|_| anyhow::anyhow!("invalid room chain signature"))?;
    let cap = ChainCapability::decode(envelope.body.as_slice())?;
    ensure!(cap.room_id == a.room_id && cap.chain_id == a.chain_id && cap.assign_epoch == a.assign_epoch
        && cap.expires_unix > now as i64 && cap.stages.len() == a.n_stages as usize && a.n_stages >= 2,
        "room chain assignment mismatch");
    let model = a.model.as_ref().context("missing room model")?;
    ensure!(check_label(&model.model_id) && check_label(&model.quantization) && model.weights_sha256.len() == 32,
        "invalid room weights fingerprint");
    let mut nodes = std::collections::HashSet::new();
    for (index, stage) in cap.stages.iter().enumerate() {
        ensure!(stage.index as usize == index + 1 && !stage.node_id.is_empty() && nodes.insert(&stage.node_id)
            && stage.model_sha256 == model.weights_sha256, "invalid room chain stage");
    }
    let slot = a.stage_index.checked_sub(1).and_then(|index| cap.stages.get(index as usize)).context("invalid room stage position")?;
    ensure!(slot.node_id == node_id && slot.layer_start == a.layer_start && slot.layer_end == a.layer_end, "room stage identity or layers differ");
    Ok(cap)
}

use super::{output, pb, HeadResponses, OutgoingLink, OutputSender};
use std::{sync::Mutex, time::Duration};
use publicompute_proto::common::SlotTaken;
use tokio::{sync::oneshot, task::JoinHandle};

const PIPE_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) struct RoomRoute {
    events: OutputSender<OutgoingLink>,
    stopped: oneshot::Sender<pb::Done>,
    latest_slot: Arc<Mutex<Option<SlotTaken>>>,
}

/// The terminal event uses a separate route so a full text queue cannot hide that the slot stopped.
pub struct RoomRequest {
    link: Arc<HeadConnection>,
    id: u64,
    sending: Option<JoinHandle<Result<()>>>,
    pub responses: HeadResponses,
    stopped: Option<oneshot::Receiver<pb::Done>>,
    latest_slot: Arc<Mutex<Option<SlotTaken>>>,
}

impl HeadConnection {
    pub(super) fn route_room(&self, message: &pb::FromHead) -> bool {
        let mut routes = self.room_routes.lock().unwrap();
        match &message.body {
            Some(pb::from_head::Body::Token(token)) => {
                let Some(route) = routes.get(&token.id) else { return false };
                let _ = route.events.send(OutgoingLink::Token(token.clone()));
            }
            Some(pb::from_head::Body::Admission(admission)) => {
                let Some(route) = routes.get(&admission.id) else { return false };
                if let Some(slot) = admission.slot_taken {
                    *route.latest_slot.lock().unwrap() = Some(slot);
                    let _ = route.events.send(OutgoingLink::Admission(slot));
                } else {
                    route.events.fail();
                }
            }
            Some(pb::from_head::Body::Done(done)) => {
                let Some(route) = routes.remove(&done.id) else { return false };
                let _ = route.stopped.send(done.clone());
            }
            _ => return false,
        }
        true
    }

    pub fn request_room(self: &Arc<Self>, request: pb::Request) -> Result<RoomRequest> {
        let id = request.id;
        let (events, messages, status) = output::channel(16, 256 << 10);
        let (stopped, done) = oneshot::channel();
        let latest_slot = Arc::new(Mutex::new(None));
        {
            let mut routes = self.room_routes.lock().unwrap();
            ensure!(self.aperto(), "room service closed");
            routes.insert(id, RoomRoute { events, stopped, latest_slot: latest_slot.clone() });
        }
        let link = self.clone();
        let sending = tokio::spawn(async move {
            link.write_until(pb::FromAgent { body: Some(pb::from_agent::Body::Request(request)) }, PIPE_TIMEOUT).await
        });
        Ok(RoomRequest { link: self.clone(), id, sending: Some(sending), responses: HeadResponses { messages, status }, stopped: Some(done), latest_slot })
    }
}

impl RoomRequest {
    pub async fn wait_sent(&mut self) -> Result<()> {
        if let Some(task) = &mut self.sending {
            let result = task.await;
            self.sending = None;
            result??;
        }
        Ok(())
    }

    pub fn latest_slot(&self) -> Option<SlotTaken> {
        *self.latest_slot.lock().unwrap()
    }

    pub async fn done(&mut self) -> Result<pb::Done> {
        let stopped = self.stopped.as_mut().context("room stop already read")?;
        let done = stopped.await.context("room service ended before confirming stop")?;
        self.stopped = None;
        Ok(done)
    }

    pub async fn stop(&mut self) -> Result<pb::Done> {
        tokio::time::timeout(Duration::from_millis(2500), async {
            self.wait_sent().await?;
            if let Some(stopped) = &mut self.stopped {
                match stopped.try_recv() {
                    Ok(done) => {
                        self.stopped = None;
                        return Ok(done);
                    }
                    Err(oneshot::error::TryRecvError::Empty) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            let cancel = pb::Cancel { id: self.id };
            self.link.write_until(pb::FromAgent { body: Some(pb::from_agent::Body::Cancel(cancel)) }, PIPE_TIMEOUT).await?;
            self.done().await
        }).await.context("room engine did not confirm stop")?
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::identity::Identity;
    use publicompute_proto::node::{CapStage, ChainCapability, SignedCapability};
    use rcgen::{BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair, KeyUsagePurpose, SanType};
    use ring::{
        rand::SystemRandom,
        signature::{Ed25519KeyPair, KeyPair as _},
    };
    use std::path::PathBuf;

    pub(crate) struct RoomWorld {
        pub ca_pem: PathBuf,
        issuer: Issuer<'static, KeyPair>,
        signer: Ed25519KeyPair,
        pub cap_pub: [u8; 32],
    }

    impl RoomWorld {
        pub fn new(dir: &std::path::Path) -> Self {
            std::fs::create_dir_all(dir).unwrap();
            let ca_key = KeyPair::generate().unwrap();
            let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
            params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
            params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
            params.distinguished_name.push(DnType::CommonName, "Test Room CA");
            let ca = params.self_signed(&ca_key).unwrap();
            let ca_pem = dir.join("room-ca.pem");
            std::fs::write(&ca_pem, ca.pem()).unwrap();
            let issuer = Issuer::new(params, ca_key);
            let pk8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
            let signer = Ed25519KeyPair::from_pkcs8(pk8.as_ref()).unwrap();
            let cap_pub: [u8; 32] = signer.public_key().as_ref().try_into().unwrap();
            Self { ca_pem, issuer, signer, cap_pub }
        }

        pub fn node_identity(&self, node_id: &str) -> Identity {
            let key = KeyPair::generate().unwrap();
            let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
            params.subject_alt_names = vec![SanType::URI(format!("publicompute:node:{node_id}").try_into().unwrap())];
            params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth, ExtendedKeyUsagePurpose::ServerAuth];
            params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
            let cert = params.signed_by(&key, &self.issuer).unwrap();
            Identity::for_test(node_id, vec![cert.der().to_vec()], key.serialize_der())
        }

        pub fn sign_capability(
            &self,
            chain_id: &str,
            room_id: &str,
            epoch: u64,
            expires_unix: i64,
            stages: &[(&str, u32, i32)],
            sha: &[u8],
        ) -> Vec<u8> {
            let cap = ChainCapability {
                chain_id: chain_id.into(),
                assign_epoch: epoch,
                expires_unix,
                stages: stages
                    .iter()
                    .enumerate()
                    .map(|(idx, (node_id, start, end))| CapStage {
                        index: idx as u32 + 1,
                        node_id: (*node_id).into(),
                        model_sha256: sha.to_vec(),
                        layer_start: *start,
                        layer_end: *end,
                    })
                    .collect(),
                room_id: room_id.into(),
            };
            let body = cap.encode_to_vec();
            let signature = self.signer.sign(&body).as_ref().to_vec();
            SignedCapability { body, signature, key_id: "test".into() }.encode_to_vec()
        }

        pub fn sign_grant(&self, grant: &Grant) -> (Vec<u8>, Vec<u8>) {
            let bytes = grant.encode().unwrap();
            let sig = self.signer.sign(&bytes).as_ref().to_vec();
            (bytes, sig)
        }

        pub fn pin(&self) -> Pin {
            Pin::for_coordinator("localhost", "127.0.0.1:7443".parse().unwrap(), Some(self.cap_pub)).unwrap()
        }

        pub fn configure(&self, stages: &Stages, identity: &Identity) {
            stages.set_identity(identity).unwrap();
            stages.configure_rooms_with_pin("localhost", "127.0.0.1:7443".parse().unwrap(), identity, Some(self.cap_pub));
            stages.set_capability_key(&self.cap_pub).unwrap();
        }

        pub fn install_duplex_head(&self, stages: &Stages, assign: &StageAssign) -> tokio::io::DuplexStream {
            let cap = stages.room_capability(assign).unwrap();
            let (agent_side, head_side) = tokio::io::duplex(64 << 10);
            let (r, w) = tokio::io::split(agent_side);
            let link = crate::stages::HeadConnection::from_io(r, w, bytes::BytesMut::new());
            let mut i = stages.interno.lock().unwrap();
            i.link = Some(link);
            i.attivo = Some(crate::stages::Attivo {
                chain_id: assign.chain_id.clone(),
                role: crate::stages::Role::Head,
                stage_index: 1,
                n_stages: assign.n_stages,
                slots: assign.slots,
                epoch: assign.assign_epoch,
                engine_profile: assign.engine_profile.clone(),
                parking: (assign.park_ttl_s, assign.park_grace_s),
                model: assign.model.clone(),
                room_id: assign.room_id.clone(),
                ctx_per_slot: assign.ctx_per_slot,
                groups: assign.groups,
                n_batch: assign.n_batch,
                state_format: assign.state_format.clone(),
                room_capability: cap,
                layer_start: assign.layer_start,
                layer_end: assign.layer_end,
                custom_source: None,
                custom_download: None,
                download_sent: None,
                ferma: None,
                finito: tokio::sync::watch::channel(false).1,
                last: crate::stages::status_message(assign, State::Ready, "", 0, 0.0),
                closing: false,
            });
            head_side
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::RoomWorld;
    use super::*;
    use crate::stages::tests::{assignment, cfg_test, prossimo, tempdir};
    use crate::stages::{HeadConnection, StagesConfig};
    use bytes::BytesMut;
    use publicompute_proto::node::{StageAssign, StageRelease};
    use publicompute_proto::room::{ClientTurn, Selection};
    use tokio::sync::mpsc;

    fn room_assign(world: &RoomWorld, chain: &str, room: &str, epoch: u64, index: u32, expires: i64, sha: &[u8]) -> StageAssign {
        let mut a = assignment(chain, epoch, index, 2, if index == 1 { 0 } else { 19998 });
        a.room_id = room.into();
        a.model.as_mut().unwrap().weights_sha256 = sha.to_vec();
        a.capability = world.sign_capability(chain, room, epoch, expires, &[("head-node", 0, 10), ("tail-node", 10, -1)], sha);
        a
    }

    fn sample_grant(id: &crate::identity::Identity, turn_id: [u8; 32], client_key: room::PublicKey, now: u64) -> Grant {
        let signer = id.room_signer().unwrap();
        Grant {
            turn_id,
            nonce: [2; 32],
            lease_id: "lease-1".into(),
            room_id: "room-1".into(),
            chain_id: "chain-1".into(),
            assign_epoch: 1,
            node_id: id.node_id.clone(),
            identity_key: signer.public_key().try_into().unwrap(),
            model_id: "m".into(),
            quantization: "q".into(),
            weights_sha256: vec![7; 32].try_into().unwrap(),
            client_key,
            class: room::Class::Seat,
            ctx_per_slot: 512,
            max_output: 256,
            issued_at: now,
            start_before: now + 30,
            end_before: now + 300,
        }
    }

    fn client_turn(world: &RoomWorld) -> (ClientTurn, room::PublicKey) {
        let selection = Selection {
            room_id: "room-1".into(),
            model_id: "m".into(),
            quantization: "q".into(),
            weights_sha256: [7; 32],
        };
        let turn = ClientTurn::new(world.pin(), selection).unwrap();
        let req: serde_json::Value = serde_json::from_str(&turn.reservation().unwrap()).unwrap();
        let key: room::PublicKey = room::from_base64url(req["client_key"].as_str().unwrap()).unwrap().try_into().unwrap();
        (turn, key)
    }

    #[tokio::test]
    async fn missing_wrong_or_non_loopback_pin_disables_rooms() {
        let dir = tempdir("room-pin");
        let world = RoomWorld::new(&dir);
        let id = world.node_identity("head-node");
        let mut cfg = cfg_test(&dir);
        cfg.ca_path = Some(world.ca_pem.clone());
        let stages = Stages::new(cfg);
        stages.set_identity(&id).unwrap();

        // Missing pin leaves rooms disabled.
        stages.configure_rooms_with_pin("localhost", "127.0.0.1:7443".parse().unwrap(), &id, None);
        assert!(!stages.rooms_configured());
        stages.set_capability_key(&world.cap_pub).unwrap();
        let now = crate::network::unix_seconds();
        let a = room_assign(&world, "c", "room-1", 1, 1, now as i64 + 3600, &[7; 32]);
        assert!(stages.room_capability(&a).is_err());

        // Non-loopback non-production coordinator address disables rooms even with a key.
        stages.configure_rooms_with_pin("example.com", "198.51.100.10:443".parse().unwrap(), &id, Some(world.cap_pub));
        assert!(!stages.rooms_configured());
        stages.set_capability_key(&world.cap_pub).unwrap();
        assert!(stages.room_capability(&a).is_err());

        // Loopback dev pin with wrong Welcome key stays unconfirmed and never learns the server key.
        stages.configure_rooms_with_pin("localhost", "127.0.0.1:7443".parse().unwrap(), &id, Some(world.cap_pub));
        assert!(stages.rooms_configured());
        let other = RoomWorld::new(&dir.join("other"));
        stages.set_capability_key(&other.cap_pub).unwrap();
        assert!(stages.room_capability(&a).is_err());

        // Confirming with the matching key enables verification.
        stages.set_capability_key(&world.cap_pub).unwrap();
        assert!(stages.room_capability(&a).unwrap().is_some());

        // Production coordinator enables rooms without a dev key, accepts only the pinned key,
        // and ignores any development override (even on loopback).
        for (addr, dev_key) in [
            ("198.51.100.10:7443", None),
            ("198.51.100.10:7443", Some(other.cap_pub)),
            ("127.0.0.1:7443", Some(other.cap_pub)),
        ] {
            stages.configure_rooms_with_pin(room::PRODUCTION_HOST, addr.parse().unwrap(), &id, dev_key);
            assert!(stages.rooms_configured(), "{addr}");
            stages.set_capability_key(&other.cap_pub).unwrap();
            let err = stages.room_capability(&a).unwrap_err();
            assert!(err.to_string().contains("room signing pin unavailable"), "{addr}: {err}");
            stages.set_capability_key(&room::PRODUCTION_KEY).unwrap();
            assert!(stages.interno.lock().unwrap().room_identity.as_ref().unwrap().confirmed, "{addr}");
            let err = stages.room_capability(&a).unwrap_err();
            assert!(err.to_string().contains("invalid room chain signature"), "{addr}: {err}");
        }
    }

    #[tokio::test]
    async fn capability_verification_checks_room_stage_slots_and_expiry() {
        let dir = tempdir("room-cap");
        let world = RoomWorld::new(&dir);
        let head_id = world.node_identity("head-node");
        let tail_id = world.node_identity("tail-node");
        let other_world = RoomWorld::new(&dir.join("other"));
        let now = crate::network::unix_seconds() as i64;

        let mk = |id: &crate::identity::Identity| {
            let mut cfg = cfg_test(&dir);
            cfg.ca_path = Some(world.ca_pem.clone());
            let s = Stages::new(cfg);
            world.configure(&s, id);
            s
        };
        let head = mk(&head_id);
        let tail = mk(&tail_id);

        // Matching head and tail assignments verify.
        let a_head = room_assign(&world, "c", "room-1", 1, 1, now + 3600, &[7; 32]);
        let a_tail = room_assign(&world, "c", "room-1", 1, 2, now + 3600, &[7; 32]);
        assert!(head.room_capability(&a_head).unwrap().is_some());
        assert!(tail.room_capability(&a_tail).unwrap().is_some());

        // Mismatched room_id, node_id, layers, digest, epoch, signature, or expired capability fail.
        let mut bad_room = a_head.clone();
        bad_room.room_id = "room-2".into();
        assert!(head.room_capability(&bad_room).is_err());

        let wrong_sig = other_world.sign_capability("c", "room-1", 1, now + 3600, &[("head-node", 0, 10), ("tail-node", 10, -1)], &[7; 32]);
        assert!(head.room_capability(&StageAssign { capability: wrong_sig, ..a_head.clone() }).is_err());

        let expired = room_assign(&world, "c", "room-1", 1, 1, now - 1, &[7; 32]);
        assert!(head.room_capability(&expired).is_err());

        let wrong_node = room_assign(&world, "c", "room-1", 1, 2, now + 3600, &[7; 32]);
        assert!(head.room_capability(&wrong_node).is_err());

        let wrong_sha = world.sign_capability("c", "room-1", 1, now + 3600, &[("head-node", 0, 10), ("tail-node", 10, -1)], &[8; 32]);
        assert!(head.room_capability(&StageAssign { capability: wrong_sha, ..a_head.clone() }).is_err());

        let mut wrong_layers = a_head.clone();
        wrong_layers.layer_end = 11;
        assert!(head.room_capability(&wrong_layers).is_err());
    }

    #[tokio::test]
    async fn admit_room_and_hello_validate_grant_identity_point_and_replay() {
        let dir = tempdir("room-admit");
        let world = RoomWorld::new(&dir);
        let head_id = world.node_identity("head-node");
        let other_id = world.node_identity("other-node");
        let mut cfg = cfg_test(&dir);
        cfg.ca_path = Some(world.ca_pem.clone());
        let stages = Stages::new(cfg);
        world.configure(&stages, &head_id);

        let now = crate::network::unix_seconds();
        let assign = room_assign(&world, "chain-1", "room-1", 1, 1, now as i64 + 3600, &[7; 32]);
        let cap = stages.room_capability(&assign).unwrap();
        let (agent_side, _head_side) = tokio::io::duplex(4096);
        let (r, w) = tokio::io::split(agent_side);
        let link = HeadConnection::from_io(r, w, BytesMut::new());

        {
            let mut i = stages.interno.lock().unwrap();
            i.link = Some(link.clone());
            i.attivo = Some(crate::stages::Attivo {
                chain_id: "chain-1".into(),
                role: crate::stages::Role::Head,
                stage_index: 1,
                n_stages: 2,
                slots: 4,
                epoch: 1,
                engine_profile: assign.engine_profile.clone(),
                parking: (0, 0),
                model: assign.model.clone(),
                room_id: "room-1".into(),
                ctx_per_slot: 512,
                groups: 2,
                n_batch: 64,
                state_format: "fp16".into(),
                room_capability: cap,
                layer_start: 0,
                layer_end: 10,
                custom_source: None,
                custom_download: None,
                download_sent: None,
                ferma: None,
                finito: tokio::sync::watch::channel(false).1,
                last: crate::stages::status_message(&assign, State::Ready, "", 0, 0.0),
                closing: false,
            });
        }

        let (turn, client_key) = client_turn(&world);
        let base_grant = sample_grant(&head_id, *turn.turn_id(), client_key, now);
        let mk_offer = |g: &Grant| {
            let (grant, signature) = world.sign_grant(g);
            RoomTurn { grant, signature, affinity_owner: vec![1; 16], member_key: vec![2; 16] }
        };

        // Invalid signature, expired grant, future issued_at (> now + 5s), invalid C point, wrong node, wrong room/model, unexpected member_key.
        let mut seen = HashMap::new();
        let mut bad_sig = mk_offer(&base_grant);
        bad_sig.signature[0] ^= 1;
        assert!(stages.admit_room("lease-1", bad_sig, &mut seen, now).is_err());

        let mut expired = base_grant.clone();
        expired.issued_at = now - 40;
        expired.start_before = now - 1;
        assert!(stages.admit_room("lease-1", mk_offer(&expired), &mut seen, now).is_err());

        let mut future_issue = base_grant.clone();
        future_issue.issued_at = now + 6;
        future_issue.start_before = now + 20;
        assert!(stages.admit_room("lease-1", mk_offer(&future_issue), &mut seen, now).is_err());

        let mut off_curve = base_grant.clone();
        off_curve.client_key = [0x04; 65];
        assert!(stages.admit_room("lease-1", mk_offer(&off_curve), &mut seen, now).is_err());

        let mut wrong_node = base_grant.clone();
        wrong_node.node_id = other_id.node_id.clone();
        wrong_node.identity_key = other_id.room_signer().unwrap().public_key().try_into().unwrap();
        assert!(stages.admit_room("lease-1", mk_offer(&wrong_node), &mut seen, now).is_err());

        let mut wrong_room = base_grant.clone();
        wrong_room.room_id = "room-2".into();
        assert!(stages.admit_room("lease-1", mk_offer(&wrong_room), &mut seen, now).is_err());

        let mut wrong_model = base_grant.clone();
        wrong_model.model_id = "other-model".into();
        assert!(stages.admit_room("lease-1", mk_offer(&wrong_model), &mut seen, now).is_err());

        let mut quota_with_member_key = base_grant.clone();
        quota_with_member_key.class = room::Class::Quota;
        assert!(stages.admit_room("lease-1", mk_offer(&quota_with_member_key), &mut seen, now).is_err());
        assert!(seen.is_empty());

        // Valid grant succeeds, records nonce, produces HeadHello verifiable by client, and blocks replay.
        let head = stages.admit_room("lease-1", mk_offer(&base_grant), &mut seen, now).unwrap();
        assert!(seen.contains_key(&base_grant.nonce));
        let (hello, _head_session) = stages.room_hello(&head, now).unwrap();
        let (grant_bytes, grant_sig) = world.sign_grant(&base_grant);
        let verify_json = serde_json::to_vec(&serde_json::json!({
            "grant": room::to_base64url(&grant_bytes),
            "signature": room::to_base64url(&grant_sig),
            "head_key": room::to_base64url(&hello.head_key),
            "head_signature": room::to_base64url(&hello.head_signature),
        }))
        .unwrap();
        assert!(turn.verify(&verify_json, now).is_ok());

        // Replay of the same nonce fails while within start_before + 5s, and expires afterward.
        assert!(stages.admit_room("lease-1", mk_offer(&base_grant), &mut seen, now + 1).is_err());
        assert!(stages.admit_room("lease-1", mk_offer(&base_grant), &mut seen, base_grant.start_before + 5).is_err());
        seen.retain(|_, exp| *exp > base_grant.start_before + 5);
        assert!(seen.is_empty());

        // Changing epoch invalidates room_is_current and room_hello.
        assert!(stages.room_is_current(&head, now));
        stages.interno.lock().unwrap().attivo.as_mut().unwrap().epoch = 2;
        assert!(!stages.room_is_current(&head, now));
        assert!(stages.room_hello(&head, now).is_err());
    }

    #[tokio::test]
    async fn room_assignment_renewal_and_error_scrubbing() {
        let dir = tempdir("room-renew-scrub");
        let world = RoomWorld::new(&dir);
        let hf = crate::gguf_partial::tests::HfMock::layers(Duration::ZERO, crate::gguf_partial::tests::HfReply::Normal).await;
        let cache = crate::custom_cache::CustomCache::open(&dir, &dir.join("models"), Duration::from_millis(50), || {}).await.unwrap();
        let head_id = world.node_identity("head-node");
        let mut cfg = cfg_test(&dir);
        cfg.ca_path = Some(world.ca_pem.clone());
        cfg.custom_cache = Some(cache.clone());
        cfg.http_client = Some(hf.client());
        cfg.models_dir = dir.join("models");
        let stages = Stages::new(cfg.clone());
        world.configure(&stages, &head_id);
        let (tx, mut rx) = mpsc::channel(16);
        stages.connect_peer(tx);

        let sha = hf.model.weights_sha256.clone();
        let attach = |mut a: StageAssign| {
            a.model = Some(hf.model.clone());
            a.custom_source = Some(hf.source.clone());
            a
        };
        let now = crate::network::unix_seconds() as i64;
        let assign = attach(room_assign(&world, "room-chain", "room-1", 1, 1, now + 60, &sha));
        stages.queue_assignment(assign.clone());
        loop {
            let st = prossimo(&mut rx).await.state();
            if st == State::Loading {
                break;
            }
            assert_eq!(st, State::Downloading);
        }
        assert_eq!(prossimo(&mut rx).await.state(), State::Ready);
        assert!(!dir.join("log/stage-room-chain-1.log").exists(), "room stages must not write stderr logs");

        // Coherent renewal extending capability expiry succeeds and keeps stage running.
        let extended = attach(room_assign(&world, "room-chain", "room-1", 1, 1, now + 3600, &sha));
        stages.queue_assignment(extended);
        assert_eq!(prossimo(&mut rx).await.state(), State::Ready);

        // Renewal changing room_id fails with scrubbed error and closes room admission.
        let tampered = attach(room_assign(&world, "room-chain", "room-2", 1, 1, now + 7200, &sha));
        stages.queue_assignment(tampered);
        let failed = prossimo(&mut rx).await;
        assert_eq!(failed.state(), State::Failed);
        assert_eq!(failed.error, "room stage failed");

        stages.queue_release(StageRelease { chain_id: "room-chain".into(), assign_epoch: 1, reason: "secret internal detail".into() });
        let stopped = prossimo(&mut rx).await;
        assert_eq!(stopped.state(), State::Stopped);
        assert_eq!(stopped.error, "room stage stopped");

        // Readiness failure on a room head scrubs stderr and writes no log file.
        let mut bad_cfg = StagesConfig { env: vec![("FAKE_STAGE_INVALID_READY".into(), "1".into()), ("FAKE_STAGE_STDERR_LINE".into(), "SECRET_PROMPT_TEXT".into())], ..cfg };
        bad_cfg.tls_dir = dir.join("tls-2");
        let bad_stages = Stages::new(bad_cfg);
        world.configure(&bad_stages, &head_id);
        let (tx2, mut rx2) = mpsc::channel(16);
        bad_stages.connect_peer(tx2);
        let assign2 = attach(room_assign(&world, "room-bad", "room-1", 1, 1, now + 3600, &sha));
        bad_stages.queue_assignment(assign2);
        loop {
            let st = prossimo(&mut rx2).await.state();
            if st == State::Loading {
                break;
            }
            assert_eq!(st, State::Downloading);
        }
        let failed2 = prossimo(&mut rx2).await;
        assert_eq!(failed2.state(), State::Failed);
        assert_eq!(failed2.error, "room stage failed");
        assert!(!dir.join("log/stage-room-bad-1.log").exists());
    }
}
