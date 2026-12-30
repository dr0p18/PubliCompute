# AGENTS.md

Orientation for coding agents and contributors in the PubliCompute node repo (`v0.6.0`). All code, docs, UI text, and comments are in English.

Docs: [docs/architecture.md](docs/architecture.md) | [CONTRIBUTING.md](CONTRIBUTING.md) | `docs/codebase-map.html` (doc-to-file tree map).
Coding agents: read `tools/docmap/manifest.json` directly for machine-readable doc-to-file mapping; `docs/codebase-map.html` is the interactive visual tree for humans.

## Repository Map

| Path | Contents |
| --- | --- |
| `agent/` | `publicompute-agent`: Unix socket IPC, Ed25519 identity, probes, coordinator QUIC session, slice-first GGUF, P2P seeding, stage supervision. |
| `client/` | `publicompute`: CLI, TUI (Simple/Expert), encrypted chat, loopback HTTP server (`serve`). |
| `stage/` | `publicompute-stage`: layer-range worker, peer transport, `llama-sys` FFI, MoE offload config. Not in default workspace members. |
| `proto/` | Protobuf (`proto/publicompute/`), framing (`wire.rs`), `ROOM_E2E_V1` (`room.rs`), `pc-gguf-merkle-v1` (`gguf_merkle.rs`). |
| `engine/` | `BASE` commit/tree pin, `source.sh`, `patches/0001-*.patch`..`0022-*.patch`. |
| `web/chat/` | Embedded browser UI served at `http://127.0.0.1:8421/ui/`. |
| `tools/` | `install/` (systemd, WSL2), `pacchetto/` (Linux build/sign), `docmap/` (codebase map generator). |
| `docs/` | Architecture, beta guide, `serve` guide, Windows WSL2 guide. |

## Test Commands (Linux, No GPU or Weights)

```sh
cargo test --locked -p publicompute-proto -p publicompute-agent -p publicompute
RUST_TEST_THREADS=2 cargo test --locked -p publicompute-stage --no-default-features
cargo build --locked -p publicompute && python3 -B client/tests/serve_loopback.py
python3 -B tools/install/test_windows_wsl2.py
python3 -B tools/docmap/generate.py --check
```

Targeted TUI rendering tests: `cargo test --locked -p publicompute render`.
Engine changes: reconstruct outside this repo and run parity checks per [engine/README.md](engine/README.md).

## Hard Invariants and Footguns

- **`engine/BASE` includes comments**: editing any comment in the patched `llama.cpp` tree changes `HEAD^{tree}`. Regenerate patches with `git diff --full-index COMMIT^ COMMIT` and update `BASE`.
- **GGUF alignment (`4096` vs `32`)**: upstream inputs default to `32`; recomposed slices must preserve `RECOMPOSED_ALIGNMENT = 4096` (`agent/src/gguf_partial.rs`) for `O_DIRECT`/`io_uring`.
- **`ROOM_E2E_V1` fails closed**: never bypass coordinator key pinning or fall back to plaintext (`proto/rust/src/room.rs`). Keep errors free of peer/prompt text.
- **`/v1/models` vs `/ui/models`**: keep `/v1/models` OpenAI-pure. Browser metadata proxies through `/ui/models` (`client/src/serve/ui.rs`); preserve CSP and header sanitization.
- **`ReaderGate`**: pause/resume the TUI stdin reader via `ReaderGate` (`client/src/main.rs`) whenever chat or a child owns stdin.
- **Stage flag ownership**: `validate_extra_args` (`agent/src/stages.rs`) blocks `--stage-arg` overrides of coordinator/agent flags. Keep `stage/src/offload.rs` and `agent/src/stages.rs` in sync for MoE flags.
- **`stage/` omitted from default members**: bare `cargo test` skips `publicompute-stage`; pass `-p publicompute-stage --no-default-features`.
- **Public-repo hygiene**: no credentials, private IPs, local paths, real emails, invite codes, or internal task IDs. Use RFC 2606 (`example.com`) for placeholder emails.

## Code and Comment Style

- Direct, minimal code; avoid unrelated formatting changes.
- English identifiers, UI strings, docs, and comments.
- Comment *why* (invariants, alignment, timing, cancellation, security boundaries), not *what*.
- Add regression tests for bug fixes; report exact commands run.
