//! A stage evaluates a contiguous layer range in an inference chain. The
//! head schedules conversations and records tokens, intermediate stages
//! forward activations, and the tail samples. Engine-independent modules
//! implement the protocol and scheduling rules without native libraries.

pub mod admission;
pub mod draft;
pub mod sampling;
pub mod seed_check;
pub mod conversation;
pub mod experts;
pub mod kv_cache;
pub mod slot;
pub mod offload;
pub mod parking;
pub mod pcie;
pub mod safeguards;
pub mod network;
pub mod service;
#[cfg(test)]
mod simulator;
pub mod calibration;
pub mod timings;
pub mod tls;
pub mod output;

#[cfg(feature = "llama")]
pub mod engine;
#[cfg(feature = "llama")]
pub mod stage;
#[cfg(feature = "llama")]
pub mod head;

/// In-memory capture of raw FP16 activation rows on the head→next hop, flushed to disk on clean exit.
pub mod activation_dump {
    use publicompute_proto::stage as pb;
    use std::path::PathBuf;

    /// Default per-phase memory cap in MiB (`--dump-activations-max-mib`).
    pub const DEFAULT_MAX_MIB: usize = 64;

    pub struct ActivationDump {
        dir: PathBuf,
        n_embd: usize,
        stream_count: usize,
        row_bytes: usize,
        max_bytes: usize,
        prefill: Vec<u8>,
        decode: Vec<u8>,
        flushed: bool,
    }

    impl ActivationDump {
        /// Create a bounded activation dumper for FP16 little-endian rows.
        /// Returns `None` when disabled (`max_mib == 0`) or when the cap cannot hold a single row.
        pub fn new(dir: PathBuf, n_embd: usize, stream_count: usize, max_mib: usize) -> Option<Self> {
            let max_bytes = max_mib.saturating_mul(1024 * 1024);
            Self::with_max_bytes(dir, n_embd, stream_count, max_bytes)
        }

        /// Create a dumper with an explicit raw byte cap per phase (rounded down to whole rows).
        pub fn with_max_bytes(dir: PathBuf, n_embd: usize, stream_count: usize, max_bytes_raw: usize) -> Option<Self> {
            let row_bytes = crate::network::bytes_per_row(n_embd, stream_count, pb::StateFormat::Fp16Le);
            if row_bytes == 0 || max_bytes_raw == 0 {
                return None;
            }
            let max_bytes = (max_bytes_raw / row_bytes) * row_bytes;
            if max_bytes == 0 {
                return None;
            }
            Some(Self {
                dir,
                n_embd,
                stream_count,
                row_bytes,
                max_bytes,
                prefill: Vec::new(),
                decode: Vec::new(),
                flushed: false,
            })
        }

        pub fn row_bytes(&self) -> usize {
            self.row_bytes
        }

        pub fn max_bytes(&self) -> usize {
            self.max_bytes
        }

        pub fn prefill_bytes(&self) -> usize {
            self.prefill.len()
        }

        pub fn decode_bytes(&self) -> usize {
            self.decode.len()
        }

        pub fn record_prefill(&mut self, encoded: &[u8]) {
            push_aligned(&mut self.prefill, encoded, self.row_bytes, self.max_bytes);
        }

        pub fn record_decode(&mut self, encoded: &[u8]) {
            push_aligned(&mut self.decode, encoded, self.row_bytes, self.max_bytes);
        }

        /// Write captured buffers and metadata JSON once. Safe to call more than once.
        pub fn flush(&mut self) -> Result<(), String> {
            if self.flushed {
                return Ok(());
            }
            self.flushed = true;
            std::fs::create_dir_all(&self.dir)
                .map_err(|e| format!("create activation dump dir {}: {e}", self.dir.display()))?;
            if !self.prefill.is_empty() {
                let path = self.dir.join("attivazioni-prefill.bin");
                std::fs::write(&path, &self.prefill)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
            }
            if !self.decode.is_empty() {
                let path = self.dir.join("attivazioni-decode.bin");
                std::fs::write(&path, &self.decode)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
            }
            let prefill_rows = self.prefill.len() / self.row_bytes;
            let decode_rows = self.decode.len() / self.row_bytes;
            let meta = serde_json::json!({
                "n_embd": self.n_embd,
                "stream_count": self.stream_count,
                "row_bytes": self.row_bytes,
                "prefill_rows": prefill_rows,
                "prefill_bytes": self.prefill.len(),
                "decode_rows": decode_rows,
                "decode_bytes": self.decode.len(),
            });
            let json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
            let meta_path = self.dir.join("attivazioni-meta.json");
            std::fs::write(&meta_path, format!("{json}\n"))
                .map_err(|e| format!("write {}: {e}", meta_path.display()))?;
            eprintln!(
                "[head] wrote activation dumps to {} (prefill: {prefill_rows} rows / {} B, decode: {decode_rows} rows / {} B)",
                self.dir.display(),
                self.prefill.len(),
                self.decode.len(),
            );
            Ok(())
        }
    }

    impl Drop for ActivationDump {
        fn drop(&mut self) {
            if !self.flushed {
                if let Err(e) = self.flush() {
                    eprintln!("[head] activation dump flush on drop failed: {e}");
                }
            }
        }
    }

    fn push_aligned(buf: &mut Vec<u8>, encoded: &[u8], row_bytes: usize, max_bytes: usize) {
        if row_bytes == 0 || max_bytes == 0 || buf.len() >= max_bytes {
            return;
        }
        let remaining = max_bytes - buf.len();
        let take = encoded.len().min(remaining) / row_bytes * row_bytes;
        if take > 0 {
            buf.extend_from_slice(&encoded[..take]);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn disabled_when_cap_is_zero_or_smaller_than_one_row() {
            let tmp = tempfile::tempdir().unwrap();
            assert!(ActivationDump::new(tmp.path().to_path_buf(), 8192, 4, 0).is_none());
            // One Qwen4 FP16 row is 16_384 B; a smaller raw cap cannot hold a row.
            assert!(ActivationDump::with_max_bytes(tmp.path().to_path_buf(), 8192, 4, 16_383).is_none());
            assert!(ActivationDump::with_max_bytes(tmp.path().to_path_buf(), 0, 1, 1024).is_none());
        }

        #[test]
        fn truncates_cap_and_chunks_to_whole_rows() {
            let tmp = tempfile::tempdir().unwrap();
            // n_embd = 8 -> row_bytes = 16 B. Cap 40 B rounds down to 32 B (2 rows).
            let mut dump = ActivationDump::with_max_bytes(tmp.path().to_path_buf(), 8, 4, 40).unwrap();
            assert_eq!(dump.row_bytes(), 16);
            assert_eq!(dump.max_bytes(), 32);

            // First chunk: 1 row + 5 trailing bytes -> captures 1 row (16 B).
            dump.record_prefill(&vec![1u8; 21]);
            assert_eq!(dump.prefill_bytes(), 16);

            // Second chunk: 2 rows (32 B), only 16 B remaining -> captures 1 row (16 B) and stops at 32 B.
            dump.record_prefill(&vec![2u8; 32]);
            assert_eq!(dump.prefill_bytes(), 32);

            // Further chunks are ignored once full.
            dump.record_prefill(&vec![3u8; 16]);
            assert_eq!(dump.prefill_bytes(), 32);

            // Decode buffer has its own independent cap.
            dump.record_decode(&vec![9u8; 16]);
            assert_eq!(dump.decode_bytes(), 16);

            dump.flush().unwrap();
            let prefill = std::fs::read(tmp.path().join("attivazioni-prefill.bin")).unwrap();
            let decode = std::fs::read(tmp.path().join("attivazioni-decode.bin")).unwrap();
            assert_eq!(prefill.len(), 32);
            assert_eq!(&prefill[..16], &[1u8; 16]);
            assert_eq!(&prefill[16..], &[2u8; 16]);
            assert_eq!(decode, vec![9u8; 16]);

            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(tmp.path().join("attivazioni-meta.json")).unwrap()).unwrap();
            assert_eq!(meta["n_embd"], 8);
            assert_eq!(meta["stream_count"], 4);
            assert_eq!(meta["row_bytes"], 16);
            assert_eq!(meta["prefill_rows"], 2);
            assert_eq!(meta["prefill_bytes"], 32);
            assert_eq!(meta["decode_rows"], 1);
            assert_eq!(meta["decode_bytes"], 16);
        }

        #[test]
        fn writes_only_non_empty_phase_files_and_flushes_on_drop() {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("nested/out");
            {
                // Qwen4 dimensions: 8192 values (4 streams x 2048) -> 16_384 B/row.
                let mut dump = ActivationDump::new(dir.clone(), 8192, 4, 1).unwrap();
                assert_eq!(dump.row_bytes(), 16_384);
                assert_eq!(dump.max_bytes(), 1024 * 1024);
                dump.record_prefill(&vec![0xAB; 16_384]);
                // Leave decode empty and rely on Drop to flush.
            }
            assert!(dir.join("attivazioni-prefill.bin").is_file());
            assert!(!dir.join("attivazioni-decode.bin").exists());
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("attivazioni-meta.json")).unwrap()).unwrap();
            assert_eq!(meta["n_embd"], 8192);
            assert_eq!(meta["stream_count"], 4);
            assert_eq!(meta["row_bytes"], 16_384);
            assert_eq!(meta["prefill_rows"], 1);
            assert_eq!(meta["prefill_bytes"], 16_384);
            assert_eq!(meta["decode_rows"], 0);
            assert_eq!(meta["decode_bytes"], 0);
        }
    }
}
