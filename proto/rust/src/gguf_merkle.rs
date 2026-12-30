//! Per-tensor Merkle integrity for peer-to-peer GGUF chunk seeding (`pc-gguf-merkle-v1`).
//!
//! Each tensor is split into fixed-size chunks (4 MiB by default). Every chunk received from
//! a peer is verified in RAM against its Merkle proof before writing to the partial stage file,
//! so a hostile peer on a public room board cannot poison weights or metadata.

use ring::digest::{Context, SHA256};

/// Default chunk size for GGUF peer seeding (4 MiB).
pub const DEFAULT_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Domain prefix hashed ahead of the canonical manifest.
pub const MANIFEST_DOMAIN: &[u8] = b"pc-gguf-merkle-v1\n";

/// Leaf hash with domain separation:
/// `SHA256(0x00 || u32_le(len(name)) || name || u64_le(chunk_index) || data)`.
pub fn leaf_hash(tensor_name: &str, chunk_index: u64, data: &[u8]) -> [u8; 32] {
    let mut ctx = Context::new(&SHA256);
    ctx.update(&[0x00]);
    ctx.update(&(tensor_name.len() as u32).to_le_bytes());
    ctx.update(tensor_name.as_bytes());
    ctx.update(&chunk_index.to_le_bytes());
    ctx.update(data);
    digest_to_array(ctx.finish())
}

/// Internal Merkle node hash with domain separation: `SHA256(0x01 || left || right)`.
pub fn node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut ctx = Context::new(&SHA256);
    ctx.update(&[0x01]);
    ctx.update(left);
    ctx.update(right);
    digest_to_array(ctx.finish())
}

fn digest_to_array(d: ring::digest::Digest) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_ref());
    out
}

/// Inclusion proof for one chunk of one tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkProof {
    pub chunk_index: u64,
    pub total_chunks: u64,
    pub siblings: Vec<[u8; 32]>,
}

/// Complete binary Merkle tree over all chunks of a single tensor.
#[derive(Clone, Debug)]
pub struct TensorMerkleTree {
    levels: Vec<Vec<[u8; 32]>>,
    total_chunks: u64,
}

impl TensorMerkleTree {
    /// Build a per-tensor Merkle tree over raw tensor bytes using `chunk_size`.
    pub fn build(tensor_name: &str, data: &[u8], chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be positive");
        let leaves: Vec<[u8; 32]> = if data.is_empty() {
            vec![leaf_hash(tensor_name, 0, &[])]
        } else {
            data.chunks(chunk_size)
                .enumerate()
                .map(|(idx, chunk)| leaf_hash(tensor_name, idx as u64, chunk))
                .collect()
        };
        Self::from_leaves(leaves)
    }

    /// Build a tree directly from precomputed chunk leaf hashes.
    pub fn from_leaves(leaves: Vec<[u8; 32]>) -> Self {
        assert!(!leaves.is_empty(), "a tensor tree needs at least one leaf");
        let total_chunks = leaves.len() as u64;
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let mut next = Vec::with_capacity(prev.len().div_ceil(2));
            let mut i = 0;
            while i < prev.len() {
                let left = &prev[i];
                let right = if i + 1 < prev.len() { &prev[i + 1] } else { left };
                next.push(node_hash(left, right));
                i += 2;
            }
            levels.push(next);
        }
        Self { levels, total_chunks }
    }

    pub fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }

    pub fn chunk_count(&self) -> u64 {
        self.total_chunks
    }

    /// Generate the inclusion proof for `chunk_index`.
    pub fn proof(&self, chunk_index: u64) -> Option<ChunkProof> {
        if chunk_index >= self.total_chunks {
            return None;
        }
        let mut idx = chunk_index as usize;
        let mut siblings = Vec::with_capacity(self.levels.len().saturating_sub(1));
        for level in &self.levels[..self.levels.len() - 1] {
            let sib_idx = if idx % 2 == 0 {
                (idx + 1).min(level.len() - 1)
            } else {
                idx - 1
            };
            siblings.push(level[sib_idx]);
            idx /= 2;
        }
        Some(ChunkProof { chunk_index, total_chunks: self.total_chunks, siblings })
    }
}

/// Verify one chunk in RAM against its tensor Merkle root before writing it to disk.
pub fn verify_chunk_proof(
    tensor_name: &str,
    data: &[u8],
    proof: &ChunkProof,
    expected_root: &[u8; 32],
) -> bool {
    if proof.total_chunks == 0 || proof.chunk_index >= proof.total_chunks {
        return false;
    }
    let expected_depth = expected_tree_depth(proof.total_chunks);
    if proof.siblings.len() != expected_depth {
        return false;
    }
    let mut current = leaf_hash(tensor_name, proof.chunk_index, data);
    let mut idx = proof.chunk_index;
    for sibling in &proof.siblings {
        current = if idx % 2 == 0 {
            node_hash(&current, sibling)
        } else {
            node_hash(sibling, &current)
        };
        idx /= 2;
    }
    current == *expected_root
}

fn expected_tree_depth(mut count: u64) -> usize {
    let mut depth = 0;
    while count > 1 {
        count = count.div_ceil(2);
        depth += 1;
    }
    depth
}

/// One tensor's metadata and Merkle root inside the canonical model manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestEntry {
    pub name: String,
    pub ggml_type: u32,
    pub shape: Vec<u64>,
    pub nbytes: u64,
    pub tensor_root: [u8; 32],
}

/// Canonical manifest binding the GGUF header digest and every tensor root to a single 32-byte `merkle_root`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleManifest {
    pub header_sha256: String,
    pub entries: Vec<ManifestEntry>,
}

impl MerkleManifest {
    /// Compute `SHA256("pc-gguf-merkle-v1\n" || canonical_manifest)` with entries sorted by tensor name.
    pub fn merkle_root(&self) -> [u8; 32] {
        let mut sorted: Vec<&ManifestEntry> = self.entries.iter().collect();
        sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

        let mut ctx = Context::new(&SHA256);
        ctx.update(MANIFEST_DOMAIN);
        ctx.update(&(self.header_sha256.len() as u32).to_le_bytes());
        ctx.update(self.header_sha256.as_bytes());
        ctx.update(&(sorted.len() as u32).to_le_bytes());
        for entry in sorted {
            ctx.update(&(entry.name.len() as u32).to_le_bytes());
            ctx.update(entry.name.as_bytes());
            ctx.update(&entry.ggml_type.to_le_bytes());
            ctx.update(&(entry.shape.len() as u32).to_le_bytes());
            for &dim in &entry.shape {
                ctx.update(&dim.to_le_bytes());
            }
            ctx.update(&entry.nbytes.to_le_bytes());
            ctx.update(&entry.tensor_root);
        }
        digest_to_array(ctx.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn merkle_tree_verifies_every_chunk_and_rejects_corruption() {
        let data: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let tree = TensorMerkleTree::build("blk.0.ffn_gate_exps.weight", &data, 256);
        assert_eq!(tree.chunk_count(), 4);
        let root = tree.root();

        for (i, chunk) in data.chunks(256).enumerate() {
            let proof = tree.proof(i as u64).unwrap();
            assert!(verify_chunk_proof("blk.0.ffn_gate_exps.weight", chunk, &proof, &root));
            // Flipping one bit must fail verification.
            let mut bad = chunk.to_vec();
            bad[0] ^= 0x01;
            assert!(!verify_chunk_proof("blk.0.ffn_gate_exps.weight", &bad, &proof, &root));
            // Wrong tensor name must fail domain separation.
            assert!(!verify_chunk_proof("blk.1.ffn_gate_exps.weight", chunk, &proof, &root));
        }
        assert!(tree.proof(4).is_none());
    }

    #[test]
    fn merkle_tree_handles_odd_chunk_count_and_empty_tensor() {
        let odd: Vec<u8> = (0..700).map(|i| (i * 7 % 256) as u8).collect();
        let tree = TensorMerkleTree::build("blk.0.attn_q.weight", &odd, 256);
        assert_eq!(tree.chunk_count(), 3);
        let root = tree.root();
        for (i, chunk) in odd.chunks(256).enumerate() {
            let proof = tree.proof(i as u64).unwrap();
            assert!(verify_chunk_proof("blk.0.attn_q.weight", chunk, &proof, &root));
        }

        let empty_tree = TensorMerkleTree::build("empty.scale", &[], 256);
        assert_eq!(empty_tree.chunk_count(), 1);
        let proof = empty_tree.proof(0).unwrap();
        assert!(verify_chunk_proof("empty.scale", &[], &proof, &empty_tree.root()));
    }

    #[test]
    fn manifest_root_is_order_independent_and_matches_golden_fixture() {
        let t1_data = b"alpha-tensor-payload-0123456789abcdef";
        let t2_data = b"beta-tensor-payload-fedcba9876543210-extra";
        let tree1 = TensorMerkleTree::build("blk.0.attn_q.weight", t1_data, 16);
        let tree2 = TensorMerkleTree::build("token_embd.weight", t2_data, 16);

        let e1 = ManifestEntry {
            name: "blk.0.attn_q.weight".into(),
            ggml_type: 12,
            shape: vec![4096, 4096],
            nbytes: t1_data.len() as u64,
            tensor_root: tree1.root(),
        };
        let e2 = ManifestEntry {
            name: "token_embd.weight".into(),
            ggml_type: 14,
            shape: vec![4096, 32000],
            nbytes: t2_data.len() as u64,
            tensor_root: tree2.root(),
        };

        let m_a = MerkleManifest {
            header_sha256: "deadbeef".repeat(8),
            entries: vec![e1.clone(), e2.clone()],
        };
        let m_b = MerkleManifest {
            header_sha256: "deadbeef".repeat(8),
            entries: vec![e2, e1],
        };
        assert_eq!(m_a.merkle_root(), m_b.merkle_root());

        // Cross-language golden vector shared across implementations.
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/gguf_merkle.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&fixture_path).unwrap()).unwrap();
        assert_eq!(hex(&tree1.root()), fixture["tensor1_root"].as_str().unwrap());
        assert_eq!(hex(&tree2.root()), fixture["tensor2_root"].as_str().unwrap());
        assert_eq!(hex(&m_a.merkle_root()), fixture["merkle_root"].as_str().unwrap());
    }
}
