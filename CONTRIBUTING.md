# Contributing to PubliCompute

Pick an item from the [community TODO](README.md#community-todo) or a reproducible bug. Comment on an existing issue before starting, or open one first for new features. Keep PRs small and independently testable.

## Docs

- [AGENTS.md](AGENTS.md) — quick orientation, test commands, invariants.
- [docs/architecture.md](docs/architecture.md) — process map, data flow, `ROOM_E2E_V1`, 3-tier MoE cache, slice-first GGUF.
- `docs/codebase-map.html` — interactive parent-doc to child-file tree map.
- Guides: [Beta Tester](docs/beta-tester-guide.md), [Local API & Browser UI](docs/publicompute-serve.md), [Windows 11 WSL2](docs/windows-wsl2-guide.md).

## Codebase Map

| Area | Entry points |
| --- | --- |
| CLI / TUI | [client/src/main.rs](client/src/main.rs), [client/src/render.rs](client/src/render.rs), [client/src/tests.rs](client/src/tests.rs) |
| Chat / API / rooms | [client/src/chat.rs](client/src/chat.rs), [client/src/serve.rs](client/src/serve.rs), [client/src/custom.rs](client/src/custom.rs) |
| Local browser UI | [web/chat/](web/chat/), [client/src/serve/ui.rs](client/src/serve/ui.rs) |
| Agent / downloads / stages | [agent/src/control.rs](agent/src/control.rs), [agent/src/models.rs](agent/src/models.rs), [agent/src/stages.rs](agent/src/stages.rs) |
| Protocol / crypto | [proto/publicompute/](proto/publicompute/), [proto/rust/src/wire.rs](proto/rust/src/wire.rs), [proto/rust/src/room.rs](proto/rust/src/room.rs) |
| Inference / MoE offload | [stage/src/stage.rs](stage/src/stage.rs), [stage/src/offload.rs](stage/src/offload.rs), [stage/src/engine.rs](stage/src/engine.rs), [engine/README.md](engine/README.md) |
| Install / packaging / map | [install.sh](install.sh), [tools/install/publicompute-agent.service](tools/install/publicompute-agent.service), [tools/pacchetto/README.md](tools/pacchetto/README.md), `tools/docmap/` |

## Tests (Linux, No GPU or Weights)

Requires stable Rust, C/C++ toolchain, and loopback networking.

```sh
cargo test --locked -p publicompute-proto -p publicompute-agent -p publicompute
RUST_TEST_THREADS=2 cargo test --locked -p publicompute-stage --no-default-features
```

Targeted render tests: `cargo test --locked -p publicompute render`.

HTTP loopback test (Python 3.11+):

```sh
cargo build --locked -p publicompute
python3 -B client/tests/serve_loopback.py
```

Engine changes: follow the reconstruction and parity checks in [engine/README.md](engine/README.md). Include distro, GPU, VRAM, driver, command, and version for hardware reports.

## Pull Requests

- Target `dev`. Link the issue, summarize user-visible behavior, include a minimal repro and regression test for bugs.
- List exact commands run and results. Strip credentials, invite codes, addresses, and private paths from logs.
- Keep code direct; English names, UI text, and comments. Comment *why* (memory, timing, cancellation, invariants), not *what*. Omit history and internal task IDs from source comments.
- Separate unrelated formatting changes.

License: workspace is [Apache-2.0](LICENSE); [engine patches](engine/README.md) are MIT.
