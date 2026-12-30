# Architecture

Process map, transport boundaries, MoE memory tiers, and invariants for the PubliCompute node repository (`v0.6.0`). See [AGENTS.md](../AGENTS.md) for test commands and `docs/codebase-map.html` for the doc-to-file tree map.

## System Overview

- No accounts. `publicompute-agent` generates a local Ed25519 identity at startup.
- Every Chain runs inside a `ROOM_E2E_V1` encrypted room across two or more nodes.
- Transformer layers are split into half-open ranges `[layer_start, layer_end)`:
  - **Head (`stage_index == 1`)**: token embeddings, `ROOM_E2E_V1` turn decryption/encryption, optional `ngram` or MTP drafting.
  - **Middle (`1 < stage_index < n_stages`)**: activation forwarding over its layer range.
  - **Tail (`stage_index == n_stages`)**: final layers, logits, token sampling, optional MTP draft block.

## Crates and Components

| Path | Output | Responsibility |
| --- | --- | --- |
| `client/` | `publicompute` | CLI, TUI (Simple/Expert), encrypted chat, loopback HTTP server (`serve`). |
| `agent/` | `publicompute-agent` | Identity, hardware/`O_DIRECT` probes, coordinator session, slice-first GGUF downloads, P2P seeding, stage supervision. |
| `stage/` | `publicompute-stage` | Layer-range worker via `stage/llama-sys`, peer activation transport, MoE offload/cache. Excluded from default workspace members. |
| `proto/` | `publicompute-proto` | Protobuf schemas (`proto/publicompute/`), framing (`proto/rust/src/wire.rs`), `ROOM_E2E_V1` (`proto/rust/src/room.rs`), `pc-gguf-merkle-v1` (`proto/rust/src/gguf_merkle.rs`). |
| `engine/` | Patch series `0001`–`0022` | Pinned `llama.cpp` commit + patches for partial-range loading, CUDA `q4_0` fast attention, shared MoE cache, `O_DIRECT`/`io_uring` SSD tier. |
| `web/chat/` | Embedded assets | Local browser UI served at `http://127.0.0.1:8421/ui/`. |
| `tools/install/` | Scripts & unit | Linux `systemd` unit, uninstaller, Windows 11 WSL2 installer and tests. |
| `tools/pacchetto/` | Packager | Linux release build and signing scripts. |

## Control and Data Flow

```mermaid
flowchart LR
    UI["Browser UI / Coding Tools\n127.0.0.1:8421"] -->|HTTP loopback| CLI["client (publicompute)"]
    CLI -->|Unix socket\nagent.sock| AG["agent (publicompute-agent)"]
    AG <-->|QUIC / mTLS| CO["Coordinator\n(metadata only)"]
    AG -->|spawn / supervise| ST["stage (publicompute-stage)"]
    ST <-->|QUIC / mTLS\nactivations & tokens| PEER["Peer stages"]
    CLI -.->|ROOM_E2E_V1 ciphertext\nrelayed| ST
```

- **Local IPC (`client <-> agent`)**: Unix socket (`agent.sock`), gated by `publicompute-agent` group membership. No login token or cookies.
- **Control (`agent <-> coordinator`)**: QUIC/mTLS. Reports hardware, bandwidth, RTT, and `O_DIRECT` probe results; receives signed `StageAssign` / `StageRelease`.
- **Pipeline (`stage <-> stage`)**: QUIC/mTLS (direct or relayed). Linux children use `PR_SET_PDEATHSIG` (`SIGKILL`) to prevent orphan GPU locks.
- **Chat (`ROOM_E2E_V1`)**: Client verifies coordinator signing key against a local pin (`PRODUCTION_KEY` in `proto/rust/src/room.rs` or `PUBLICOMPUTE_ROOM_DEV_PIN` in dev). Coordinator relays ciphertext only and sees only scheduling metadata. Fails closed; no plaintext fallback.
- **Local HTTP (`127.0.0.1:8421`)**: OpenAI (`/v1/chat/completions`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), browser UI (`/ui/`). Browser UI enforces strict same-origin CSP and allow-listed proxy routes (`/ui/models`, `/v1/custom`, `/v1/custom/turns/...`). Optional API auth via `PUBLICOMPUTE_SERVE_KEY`.

## Three-Tier MoE Memory Hierarchy

Enabled by default on rooms (`allow_ram_offload`; disable with `--no-ram-offload`). Routed experts (`blk.*.ffn_*_exps`) span:

1. **Tier 1 — VRAM**: resident layers, KV cache, and dynamic MoE cache (`--moe-cache-mib`) shared across context groups via `ctx_other` (patch `0019`). `--moe-cache-cpu-share` sets `[0.0, 1.0]` misses executed on CPU instead of PCIe upload.
2. **Tier 2 — Host RAM**: offloaded experts; with `--ssd-streaming` + `--ram-expert-cache-mib`, bounded `ClassLRU` expert cache replaces static pinning (patch `0022`).
3. **Tier 3 — NVMe / SSD**: `O_DIRECT` reads into pinned slots via raw Linux `io_uring` syscalls, falling back to a `pread` pool on `ENOSYS`/`EPERM` (patch `0022`). Advertised only when the startup `O_DIRECT` probe passes (`agent/src/session.rs`).

## Slice-First GGUF Distribution and P2P Seeding

- **Slice-first**: Both `--slice` and `--full` download and recompose the assigned layer slice first so the Chain starts. `--full` fetches remaining weights in the background and pauses during inference.
- **Merkle verification (`pc-gguf-merkle-v1`)**: Root is `SHA256("pc-gguf-merkle-v1\n" || canonical_manifest)` sorted by tensor name (`proto/rust/src/gguf_merkle.rs`). Peer chunks are verified in RAM before disk write (`agent/src/gguf_seed.rs`).
- **P2P seeding**: Verified chunks are served to peers over QUIC.

## Key Invariants

- **GGUF alignment**: Input Hugging Face GGUFs default to `32` bytes; recomposed stage slices use `RECOMPOSED_ALIGNMENT = 4096` (`agent/src/gguf_partial.rs`) for `O_DIRECT` / `io_uring`.
- **Single-owner stage lifecycle**: Agent serializes assign/release/stop in one task; Linux stage children carry `PR_SET_PDEATHSIG`.
- **Fail-closed crypto**: `ROOM_E2E_V1` requires a pinned coordinator key and strips peer/prompt text from error values (`proto/rust/src/room.rs`).
- **Flag authority**: `validate_extra_args` (`agent/src/stages.rs`) rejects `--stage-arg` overrides for coordinator-owned layout, paths, TLS, room, or MoE cache flags.
- **Engine tree hash**: `engine/BASE` pins `HEAD^{tree}` after applying `engine/patches/*.patch`, including comments.
- **Route separation**: `/v1/models` returns OpenAI JSON only; browser UI metadata proxies through `/ui/models`.
- **Stdin ownership**: `ReaderGate` (`client/src/main.rs`) pauses the TUI key reader while chat owns stdin.
