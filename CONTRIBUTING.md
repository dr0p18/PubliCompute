# Contributing to PubliCompute

Start with the [community TODO](README.md#community-todo) or a bug you can
reproduce. Check existing issues and comment on one before starting work.
For a new feature, open an issue first and describe what a user would do
differently. One small, independently testable change is easier to review.

## Find your way around

Follow a request from the terminal to the GPU. The client talks to the
local agent over a Unix socket. The agent connects to the coordinator and
starts a stage when the node is assigned work. A stage runs its share of
the model and exchanges data with the other nodes in the Chain.

| I want to work on… | Start here |
| --- | --- |
| Terminal commands and display | [Command dispatch](client/src/main.rs), [rendering](client/src/render.rs), [tests](client/src/tests.rs) |
| Chat, coding tools and rooms | [Chat](client/src/chat.rs), [HTTP API](client/src/serve.rs), [custom rooms](client/src/custom.rs) |
| Node lifecycle and downloads | [Local control](agent/src/control.rs), [model files](agent/src/models.rs), [stage management](agent/src/stages.rs) |
| Messages between processes | [Protocol definitions](proto/publicompute/), [Rust framing](proto/rust/src/wire.rs) |
| Inference | [Stage](stage/src/stage.rs), [native engine interface](stage/src/engine.rs), [engine patches](engine/README.md) |
| Installation and packaging | [Installer](install.sh), [service](tools/install/publicompute-agent.service), [Linux build](tools/pacchetto/README.md) |

## Run the tests on Linux

From the repository root, use a current stable Rust toolchain, a C/C++ build
toolchain and a working loopback interface. These tests run without an account,
GPU or model weights. The second command leaves out the native engine.

```sh
cargo test --locked -p publicompute-proto -p publicompute-agent -p publicompute
RUST_TEST_THREADS=2 cargo test --locked -p publicompute-stage --no-default-features
```

For a quick first change, run just the terminal rendering tests with
`cargo test --locked -p publicompute render`. To test the HTTP API against
a local fake server, use Python 3.11 or newer and the debug client.

```sh
cargo build --locked -p publicompute
python3 -B client/tests/serve_loopback.py
```

For engine changes, reconstruct the pinned tree and run the parity checks in
the [engine guide](engine/README.md). For hardware results, include your Linux
distribution, GPU, VRAM, driver, command and version. State which parts you
could reproduce and which you could not test.

## Send a pull request

Target `dev`. Link the issue, describe the user-visible result, and include
the smallest example that shows the problem. Add a regression test when
fixing a bug. List the commands you ran and their results. Use synthetic
prompts and strip credentials, invite codes, addresses and private paths
from logs and screenshots.

Keep the code direct. Use English names, UI text and comments. Explain
why a constraint exists, especially around memory, timing and cancellation.
Let names and control flow describe the steps. Leave project history and
internal task numbers out of source comments. Keep unrelated formatting
changes in a separate pull request.

Contributions use the license of the files they change. The workspace uses
[Apache-2.0](LICENSE), and the [engine patches](engine/README.md) use MIT.
