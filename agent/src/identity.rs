//! The data directory holds the ECDSA P-256 signing key separately from the
//! serialized enrollment response. Both are needed to reconnect under the
//! enrolled identity. Keep the key private when writing it for the agent or
//! for a stage process.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use prost::Message;
use publicompute_proto::node::EnrollResult;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use sha2::{Digest, Sha256};

#[derive(Clone)]
pub struct Identity {
    pub node_id: String,
    pub chain: Vec<Vec<u8>>,
    key_pkcs8: Vec<u8>,
}

impl Identity {
    /// Sign a short-lived local API token (`pcn1.<node_id>.<exp_unix>.<sig_b64url>`)
    /// using the node's P-256 key (or Ed25519 PKCS#8 key in tests).
    pub fn sign_api_token(&self, now_unix: u64, ttl_secs: u64) -> Result<(String, u64)> {
        let exp_unix = now_unix.saturating_add(ttl_secs);
        let mut msg = Vec::with_capacity(b"PUBLICOMPUTE_API_V1\0".len() + self.node_id.len() + 1 + 8);
        msg.extend_from_slice(b"PUBLICOMPUTE_API_V1\0");
        msg.extend_from_slice(self.node_id.as_bytes());
        msg.push(0);
        msg.extend_from_slice(&exp_unix.to_be_bytes());

        let rng = ring::rand::SystemRandom::new();
        let sig_bytes: Vec<u8> = if let Ok(kp) = ring::signature::EcdsaKeyPair::from_pkcs8(
            &ring::signature::ECDSA_P256_SHA256_FIXED_SIGNING,
            &self.key_pkcs8,
            &rng,
        ) {
            kp.sign(&rng, &msg)
                .map_err(|_| anyhow::anyhow!("ECDSA signing failed"))?
                .as_ref()
                .to_vec()
        } else {
            let kp = ring::signature::Ed25519KeyPair::from_pkcs8(&self.key_pkcs8)
                .map_err(|_| anyhow::anyhow!("signing key is neither P-256 nor Ed25519 PKCS#8"))?;
            kp.sign(&msg).as_ref().to_vec()
        };
        let sig_b64url = publicompute_proto::room::to_base64url(&sig_bytes);
        Ok((format!("pcn1.{}.{}.{}", self.node_id, exp_unix, sig_b64url), exp_unix))
    }
    pub fn cert_chain(&self) -> Vec<CertificateDer<'static>> {
        self.chain.iter().map(|c| CertificateDer::from(c.clone())).collect()
    }

    /// Export the private key as PKCS #8 DER for a stage process to use in TLS.
    pub fn key_der(&self) -> &[u8] {
        &self.key_pkcs8
    }

    pub fn private_key(&self) -> PrivateKeyDer<'static> {
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.key_pkcs8.clone()))
    }

    pub fn room_signer(&self) -> Result<publicompute_proto::room::HeadIdentity> {
        use x509_parser::{extensions::GeneralName, oid_registry::{OID_EC_P256, OID_KEY_TYPE_EC_PUBLIC_KEY}, parse_x509_certificate};

        let leaf = self.chain.first().context("missing enrollment certificate")?;
        let (rest, cert) = parse_x509_certificate(leaf).map_err(|_| anyhow::anyhow!("invalid enrollment certificate"))?;
        let san = cert.subject_alternative_name().map_err(|_| anyhow::anyhow!("invalid certificate identity"))?
            .context("missing certificate identity")?;
        let mut ids = san.value.general_names.iter().filter_map(|name| match name {
            GeneralName::URI(uri) => uri.strip_prefix("publicompute:node:"),
            _ => None,
        });
        anyhow::ensure!(!self.node_id.is_empty() && ids.next() == Some(self.node_id.as_str()) && ids.next().is_none(),
            "certificate identity does not match enrollment");
        let key = cert.public_key();
        anyhow::ensure!(rest.is_empty() && key.algorithm.algorithm == OID_KEY_TYPE_EC_PUBLIC_KEY
            && key.algorithm.parameters.as_ref().and_then(|params| params.as_oid().ok()) == Some(OID_EC_P256)
            && key.subject_public_key.unused_bits == 0, "room identity requires a P-256 certificate");
        let signer = publicompute_proto::room::HeadIdentity::from_pkcs8(self.key_der())?;
        anyhow::ensure!(
            signer.public_key().len() == 65
                && signer.public_key()[0] == 0x04
                && signer.public_key() == key.subject_public_key.data.as_ref(),
            "certificate and signing key differ"
        );
        Ok(signer)
    }

    #[cfg(test)]
    pub(crate) fn for_test(node_id: impl Into<String>, chain: Vec<Vec<u8>>, key_pkcs8: Vec<u8>) -> Self {
        Self { node_id: node_id.into(), chain, key_pkcs8 }
    }
}

/// A generated key awaiting its signed certificate.
pub struct PendingKey {
    key: rcgen::KeyPair,
    pub csr_der: Vec<u8>,
}

impl PendingKey {
    pub fn generate() -> Result<Self> {
        let key = rcgen::KeyPair::generate().context("generate the key")?;
        // The coordinator assigns the certificate subject, so the request can omit it.
        let params = rcgen::CertificateParams::new(Vec::<String>::new())?;
        let csr = params.serialize_request(&key).context("create the CSR")?;
        Ok(Self { csr_der: csr.der().to_vec(), key })
    }
}

fn key_path(dir: &Path) -> PathBuf {
    dir.join("key.pem")
}

fn identity_path(dir: &Path) -> PathBuf {
    dir.join("identity.bin")
}

pub fn load(dir: &Path) -> Result<Option<Identity>> {
    let (kp, ip) = (key_path(dir), identity_path(dir));
    if !kp.exists() || !ip.exists() {
        return Ok(None);
    }
    let key = rcgen::KeyPair::from_pem(&std::fs::read_to_string(&kp)?).context("read key.pem")?;
    let res = EnrollResult::decode(std::fs::read(&ip)?.as_slice()).context("read identity.bin")?;
    Ok(Some(Identity { node_id: res.node_id, chain: res.certificate_chain_der, key_pkcs8: key.serialize_der() }))
}

pub fn save(dir: &Path, pending: PendingKey, res: EnrollResult) -> Result<Identity> {
    std::fs::create_dir_all(dir)?;
    write_private(&key_path(dir), pending.key.serialize_pem().as_bytes())?;
    std::fs::write(identity_path(dir), res.encode_to_vec())?;
    Ok(Identity { node_id: res.node_id, chain: res.certificate_chain_der, key_pkcs8: pending.key.serialize_der() })
}

/// Remove local enrollment state so the next session can enroll again.
pub fn forget(dir: &Path) -> Result<()> {
    for p in [key_path(dir), identity_path(dir)] {
        if p.exists() {
            std::fs::remove_file(p)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
    f.write_all(data)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    // Restrict access to the Windows file before writing any key bytes.
    let mut f = std::fs::File::create(path)?;
    acl::riserva_all_utente(path)?;
    f.write_all(data)?;
    Ok(())
}

/// Build and apply an owner-only Windows ACL for private keys. Command
/// construction stays portable so its arguments can be tested on any platform.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod acl {
    #[cfg(windows)]
    use anyhow::{bail, Context, Result};
    use std::ffi::OsString;
    use std::path::Path;

    /// Extract the account SID from the second column of the identity command's CSV output.
    pub fn sid_da_whoami(output: &str) -> Option<String> {
        let sid = output.lines().next()?.split(',').nth(1)?.trim().trim_matches('"').to_string();
        let valido = sid.starts_with("S-1-") && sid.len() > 4 && sid[2..].chars().all(|c| c.is_ascii_digit() || c == '-');
        valido.then_some(sid)
    }

    /// Disable inherited permissions and grant full control to this account SID.
    pub fn argomenti_icacls(path: &Path, sid: &str) -> Vec<OsString> {
        vec![path.as_os_str().to_owned(), "/inheritance:r".into(), "/grant:r".into(), format!("*{sid}:F").into()]
    }

    #[cfg(windows)]
    pub fn riserva_all_utente(path: &Path) -> Result<()> {
        use std::process::Command;
        let out = Command::new("whoami").args(["/user", "/fo", "csv", "/nh"]).output().context("whoami")?;
        let sid = sid_da_whoami(&String::from_utf8_lossy(&out.stdout)).context("whoami did not return the current user's SID")?;
        let r = Command::new("icacls").args(argomenti_icacls(path, &sid)).output().context("icacls")?;
        if !r.status.success() {
            bail!("icacls on {}: {}", path.display(), String::from_utf8_lossy(&r.stdout));
        }
        Ok(())
    }
}

/// Hash a fixed salt with a stable host identifier for enrollment. Treat
/// the fingerprint as a hint because it is easy to reproduce.
pub fn hardware_fingerprint(dir: &Path) -> Result<Vec<u8>> {
    const SALT: &[u8] = b"publicompute-hw-fingerprint-v1";
    let id = match std::fs::read_to_string("/etc/machine-id") {
        Ok(s) if !s.trim().is_empty() => s.trim().to_string(),
        // Use a persisted random identifier when the platform has no readable system identifier.
        _ => {
            let p = dir.join("machine-id");
            if let Ok(s) = std::fs::read_to_string(&p) {
                s
            } else {
                std::fs::create_dir_all(dir)?;
                let s = hex::encode(rand::random::<[u8; 16]>());
                std::fs::write(&p, &s)?;
                s
            }
        }
    };
    let mut h = Sha256::new();
    h.update(SALT);
    h.update(id.as_bytes());
    Ok(h.finalize().to_vec())
}

/// Find the enrollment nonce whose hash satisfies the coordinator's difficulty.
pub fn pow_digest(nonce: &[u8], csr: &[u8], counter: u64) -> [u8; 32] {
    let csr_hash = Sha256::digest(csr);
    let mut h = Sha256::new();
    h.update(nonce);
    h.update(csr_hash);
    h.update(counter.to_be_bytes());
    h.finalize().into()
}

fn leading_zero_bits(d: &[u8; 32]) -> u32 {
    let mut n = 0;
    for b in d {
        if *b == 0 {
            n += 8;
            continue;
        }
        return n + b.leading_zeros();
    }
    n
}

pub fn solve_pow(nonce: &[u8], csr: &[u8], difficulty: u32) -> u64 {
    (0u64..).find(|c| leading_zero_bits(&pow_digest(nonce, csr, *c)) >= difficulty).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check that private-key access is granted only to the selected account.
    #[test]
    fn windows_acl_sid_and_icacls_arguments() {
        let sid = acl::sid_da_whoami("\"pc\\user\",\"S-1-5-21-111-222-333-1001\"\r\n");
        assert_eq!(sid.as_deref(), Some("S-1-5-21-111-222-333-1001"));
        assert_eq!(acl::sid_da_whoami("arbitrary error"), None);
        assert_eq!(acl::sid_da_whoami("\"a\",\"non-un-sid\""), None);
        let a = acl::argomenti_icacls(Path::new("C:\\dati\\key.pem"), "S-1-5-21-1-2-3-1001");
        let a: Vec<String> = a.iter().map(|x| x.to_string_lossy().into_owned()).collect();
        assert_eq!(a, ["C:\\dati\\key.pem", "/inheritance:r", "/grant:r", "*S-1-5-21-1-2-3-1001:F"]);
    }

    #[test]
    fn pow_matches_go_vector() {
        // Keep this proof-of-work vector in sync with the enrollment verifier.
        assert_eq!(solve_pow(&[1u8; 32], b"csr", 12), 248);
    }

    #[test]
    fn csr_is_valid_der() {
        let k = PendingKey::generate().unwrap();
        assert!(k.csr_der.len() > 50 && k.csr_der[0] == 0x30);
    }

    #[test]
    fn room_signer_validates_p256_identity_and_san() {
        use rcgen::{CertificateParams, KeyPair, SanType, PKCS_ED25519};

        let make_cert = |key: &KeyPair, sans: Vec<String>| {
            let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
            params.subject_alt_names = sans
                .into_iter()
                .map(|uri| SanType::URI(uri.try_into().unwrap()))
                .collect();
            params.self_signed(key).unwrap().der().to_vec()
        };

        let key = KeyPair::generate().unwrap();
        let cert = make_cert(&key, vec!["publicompute:node:node-1".into()]);
        let id = Identity::for_test("node-1", vec![cert.clone()], key.serialize_der());
        let signer = id.room_signer().unwrap();
        assert_eq!(signer.public_key().len(), 65);
        assert_eq!(signer.public_key()[0], 0x04);

        // Wrong node_id or duplicate node SAN fails.
        assert!(Identity::for_test("node-2", vec![cert.clone()], key.serialize_der()).room_signer().is_err());
        let dup_cert = make_cert(&key, vec!["publicompute:node:node-1".into(), "publicompute:node:node-1".into()]);
        assert!(Identity::for_test("node-1", vec![dup_cert], key.serialize_der()).room_signer().is_err());

        // Mismatched private key fails.
        let other_key = KeyPair::generate().unwrap();
        assert!(Identity::for_test("node-1", vec![cert], other_key.serialize_der()).room_signer().is_err());

        // Non-P-256 certificate fails.
        let ed_key = KeyPair::generate_for(&PKCS_ED25519).unwrap();
        let ed_cert = make_cert(&ed_key, vec!["publicompute:node:node-1".into()]);
        assert!(Identity::for_test("node-1", vec![ed_cert], ed_key.serialize_der()).room_signer().is_err());
    }

    #[test]
    fn sign_api_token_p256_and_ed25519_verify() {
        use rcgen::{KeyPair, PKCS_ED25519};
        use ring::signature::{KeyPair as _, UnparsedPublicKey, ECDSA_P256_SHA256_FIXED, ED25519};

        let expected_msg = |node_id: &str, exp: u64| {
            let mut msg = Vec::new();
            msg.extend_from_slice(b"PUBLICOMPUTE_API_V1\0");
            msg.extend_from_slice(node_id.as_bytes());
            msg.push(0);
            msg.extend_from_slice(&exp.to_be_bytes());
            msg
        };

        // P-256 key
        let p256_key = KeyPair::generate().unwrap();
        let p256_pkcs8 = p256_key.serialize_der();
        let p256_id = Identity::for_test("node-p256", vec![], p256_pkcs8.clone());
        let (token, exp) = p256_id.sign_api_token(1_700_000_000, 300).unwrap();
        assert_eq!(exp, 1_700_000_300);
        let parts: Vec<&str> = token.split('.').collect();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0], "pcn1");
        assert_eq!(parts[1], "node-p256");
        assert_eq!(parts[2], "1700000300");
        assert!(!parts[3].contains('='));
        assert!(!parts[3].contains('+') && !parts[3].contains('/'));
        let sig = publicompute_proto::room::from_base64url(parts[3]).unwrap();
        assert_eq!(sig.len(), 64);
        let rng = ring::rand::SystemRandom::new();
        let kp = ring::signature::EcdsaKeyPair::from_pkcs8(
            &ring::signature::ECDSA_P256_SHA256_FIXED_SIGNING,
            &p256_pkcs8,
            &rng,
        ).unwrap();
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, kp.public_key().as_ref())
            .verify(&expected_msg("node-p256", exp), &sig)
            .unwrap();

        // Ed25519 key fallback
        let ed_key = KeyPair::generate_for(&PKCS_ED25519).unwrap();
        let ed_pkcs8 = ed_key.serialize_der();
        let ed_id = Identity::for_test("node-ed", vec![], ed_pkcs8.clone());
        let (token, exp) = ed_id.sign_api_token(1_700_000_000, 60).unwrap();
        assert_eq!(exp, 1_700_000_060);
        let parts: Vec<&str> = token.split('.').collect();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0], "pcn1");
        assert_eq!(parts[1], "node-ed");
        assert_eq!(parts[2], "1700000060");
        assert!(!parts[3].contains('='));
        let sig = publicompute_proto::room::from_base64url(parts[3]).unwrap();
        assert_eq!(sig.len(), 64);
        let kp = ring::signature::Ed25519KeyPair::from_pkcs8(&ed_pkcs8).unwrap();
        UnparsedPublicKey::new(&ED25519, kp.public_key().as_ref())
            .verify(&expected_msg("node-ed", exp), &sig)
            .unwrap();
    }
}
