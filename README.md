<p align="center">
  <img src="logo.svg" alt="PubliCompute logo" width="160">
</p>

<h1 align="center">PubliCompute</h1>

**Run giant open-weight LLMs by pooling RAM**

PubliCompute is a free network for distributed AI inference.
In simpler terms: if your PC doesn't have enough memory (RAM + VRAM, or unified memory) to run your favourite model, you can pool your resources with other PubliCompute nodes and run it.
It will not be as fast as the same model running locally, but it enables people who have modest PCs to run big models, completely for free.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue.svg)](LICENSE)
[![Platform: Linux x86_64 + WSL2](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Windows%20WSL2-informational.svg)](docs/beta-tester-guide.md)

[Website](https://publicompute.com) · [Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md) · [Local API & Web UI](docs/publicompute-serve.md) · [Beta Guide](docs/beta-tester-guide.md) · [Windows WSL2](docs/windows-wsl2-guide.md) · [Codebase Map](https://publicompute.com/codebase-map) · [r/PubliCompute](https://www.reddit.com/r/PubliCompute/) · [Contributing](CONTRIBUTING.md)

---

## The Idea

Modern open-weight models are extraordinarily capable, but rarely fit on a typical home PC.

PubliCompute aims at connecting these smaller rigs together to pool resources — think of it like **BitTorrent for AI inference**:

- **Chains:** Pool 2–4 gaming PCs into a **Chain**. Every contributor gets a guaranteed **100k-context seat** (plus extra borrowed seats when spare capacity is available) on a model none of those PCs could run alone.
- **End-to-end encrypted:** Every Chain — public lobby or private invite room — encrypts prompts, tool calls, reasoning, and replies directly between your client and the Chain head.
- **Built for real hardware (`VRAM → RAM → NVMe`):** A three-tier MoE memory hierarchy is on by default (`allow_ram_offload`), letting ordinary `16 GB VRAM + 32 GB RAM + NVMe` gaming PCs run frontier-scale MoE models like **Mistral 5 Flash (`422B`)**.
- **Works with your existing tools:** Run `publicompute serve` to expose a local browser UI (`127.0.0.1:8421/ui/`), an **Anthropic Messages API** (Claude Code), and an **OpenAI Chat Completions API** (Codex CLI, OpenCode, Cursor).

---

## Motivations

There are many perfectly capable gaming GPUs held back by their memory when running local LLMs. We aim at enabling these users to enter the realm of local(-ish) inference.

Before some other genius decides we shouldn't have any computing power of our own, we should get organized.

Running open models should not require a datacenter, or a subscription.
AI is getting too powerful to be a closed product.
Demand democratization and free access to AI.
Treat AI access on par with your education access, because it's as important.

---

## Quick Start

### Requirements

- **OS:** Linux `x86_64` (CPU with AVX2 / `x86-64-v3`) or Windows 11 via WSL2 ([Windows WSL2 guide](docs/windows-wsl2-guide.md))
- **GPU:** NVIDIA RTX / Ada / Ampere / Turing (`>= 8 GiB` VRAM; driver `>= 535`, or `>= 570` for RTX 50-series)
- **Network:** `>= 100 Mbit/s` up/down, `<= 60 ms` RTT to peers in your region

> Chains are latency-sensitive. Keep latency `< 30 ms` between nodes and chains `<= 4` nodes for optimal results.

### 1. Install

```sh
curl -fsSL https://publicompute.com/install.sh | sh
```

The installer verifies your hardware and network, checks the Ed25519 release signature (`SHA256SUMS.sig`), generates a local node identity, and starts `publicompute-agent`.

### 2. Join or create a Chain

```sh
publicompute
```

The interactive TUI opens directly into five main choices (in clean **Simple** mode by default; toggle **Expert** mode anytime under `[X] Settings`):

```text
  [1] Browse lobby            4 official launch rooms + open community rooms
  [2] Join with invite code   Private E2E room (PC-XXXXX-XXXX)
  [3] Create a new chain      From any Hugging Face GGUF URL
  [4] I feel lucky            Auto-join any open lobby room missing a GPU
  [5] Downloaded models       Inspect [FULL] / [SLICE] cache, complete, or delete
```

Before downloading a single byte, PubliCompute shows the model license, your estimated layer slice, measured RTT/bandwidth, and a personalized `tok/s` estimate — and lets you pick:

- **`[S]` Only my slice:** Downloads only the layers assigned to your GPU (via Hugging Face HTTP Range or P2P from peers).
- **`[F]` Full model (`slice-first`):** Downloads your assigned slice first so the Chain starts immediately, then completes the rest in the background and seeds verified chunks to other peers.

### 3. Chat or plug in your coding agent

Press **`[C]`** for terminal chat, or press **`[W]`** (or run `publicompute serve`) to start the local gateway on `http://127.0.0.1:8421`:

- **Browser Web UI:** open `http://127.0.0.1:8421/ui/` (embedded in the binary, zero login, strict CSP)
- **Claude Code:**
  ```sh
  export ANTHROPIC_BASE_URL=http://127.0.0.1:8421
  export ANTHROPIC_AUTH_TOKEN=local
  claude
  ```
- **Codex CLI / OpenCode / OpenAI-compatible clients:** point `base_url` to `http://127.0.0.1:8421/v1` (see [docs/publicompute-serve.md](docs/publicompute-serve.md) for exact configs and optional `PUBLICOMPUTE_SERVE_KEY`).

---

## Launch Lobby & Custom GGUFs

Four official rooms (`[OFFICIAL]`) are pinned at the top of the lobby at launch.

| Room / Model | Scale | Memory Tier | Typical Footprint |
| --- | --- | --- | --- |
| **Mistral 5 Flash** | `422B-A24B` (`MXFP4`) | `VRAM → RAM → NVMe` (`O_DIRECT` + `io_uring`) | 4 gaming PCs (`16 GB` VRAM + `32 GB` RAM + NVMe) |
| **Mistral 5 Nano** | `95B-A7B` (`Q4`) | `VRAM + RAM` offload (`moe_cache`) | 2 gaming PCs (`16 GB` VRAM + `32 GB` RAM) |
| **Qwen4-35B-A3B** | `35B-A3B` (`Q4_K`) | Pure `VRAM` (or `VRAM + RAM`) | 2 gaming PCs (`12–16 GB` VRAM) |
| **Qwen4-35B-A3B Uncensored** | `35B-A3B` (`Uncensored`) | Pure `VRAM` (or `VRAM + RAM`) | 2 gaming PCs (`12–16 GB` VRAM) |

If these are not to your liking, you can create your own **custom room** (public in the lobby or private via invite code) from any supported **Hugging Face GGUF** — with `allow_ram_offload` ON by default (`--no-ram-offload` for pure VRAM) and `32k` / `64k` / `100k` context per seat.

---

## How It Works

```mermaid
flowchart LR
    DEV["Browser UI / Claude Code / CLI\n127.0.0.1:8421"] -->|HTTP loopback| CLI["publicompute"]
    CLI -->|Unix socket| AG["publicompute-agent"]
    AG <-->|QUIC / mTLS\nmetadata only| CO["Coordinator"]
    AG -->|supervises| ST["publicompute-stage\nHead [0..k)"]
    ST <-->|QUIC / mTLS\nactivations + tokens| P2["Peer Stage\nMiddle / Tail [k..N)"]
    CLI -.->|ROOM_E2E_V1 ciphertext| ST
```

1. **Pipeline-parallel stages (`publicompute-stage`):** Transformer layers are split into half-open ranges `[layer_start, layer_end)` across 2 or more nodes using a minimal, pinned patch series (`engine/patches/0001`–`0022`) on top of `llama.cpp`. Stages exchange activations and tokens directly over QUIC/mTLS (with `iroh` NAT traversal when needed).
2. **Three-tier MoE memory hierarchy:**
   - **Tier 1 (VRAM):** Resident layers, KV cache, and a dynamic MoE expert cache (`--moe-cache-mib`) shared across context groups via `ctx_other`.
   - **Tier 2 (Host RAM):** Offloaded routed experts managed by a bounded `ClassLRU` cache (`--ram-expert-cache-mib`).
   - **Tier 3 (NVMe / SSD):** `O_DIRECT` expert streaming into pinned host buffers via raw Linux `io_uring` syscalls (with automatic `pread` pool fallback) and 4096-byte aligned recomposed GGUF slices.
3. **Verifiable P2P weight distribution (`pc-gguf-merkle-v1`):** Slice downloads resume per-tensor with SHA-256 verification and can be seeded directly to peers over QUIC. Every chunk is verified against the Merkle manifest in RAM before touching disk.
4. **Fail-closed E2E encryption (`ROOM_E2E_V1`):** Clients verify the coordinator's signing key against a local pin (`proto/rust/src/room.rs`) before encrypting turns to the Chain head. There is no plaintext fallback.

### Privacy & Trust Model

- **Coordinator is blind to content:** It sees scheduling metadata (room, model, node assignment, seat class, timings, aggregate token counts) and relays opaque ciphertext — never prompts, code, tool results, reasoning, or answers.
- **Head and tail peers execute inference in plaintext:** Just like any distributed inference network without GPU enclaves, the machines running the first and last stage process your decrypted turn during generation. For confidential code or sensitive prompts, create a private invite-code room with people you trust.

---

## Repository Structure

Everything that runs on a contributor's machine is open source in this repository. The central coordinator and scheduler are kept private during early beta while scheduling and anti-abuse verification stabilize (self-hosted/federated coordinators are on the post-beta roadmap).

| Path | Output | Role |
| --- | --- | --- |
| `client/` | `publicompute` | Interactive TUI (`Simple`/`Expert`), CLI, encrypted chat, `serve` HTTP gateway (OpenAI + Anthropic + `/ui/`). |
| `agent/` | `publicompute-agent` | Ed25519 identity, hardware & `O_DIRECT` probes, slice-first resumable downloads, P2P QUIC seeding, stage supervision. |
| `stage/` | `publicompute-stage` | Layer-range inference worker (`stage/llama-sys`), peer transport, MoE offload/cache, MTP speculative drafting. |
| `proto/` | `publicompute-proto` | Protobuf schemas, wire framing, `ROOM_E2E_V1` crypto, `pc-gguf-merkle-v1` Merkle verification. |
| `engine/` | `patches/0001`–`0022` | Pinned `llama.cpp` base + deterministic reconstruction script (`engine/source.sh` verifies `HEAD^{tree}`). |
| `web/chat/` | Embedded UI | Zero-login local browser chat UI served at `http://127.0.0.1:8421/ui/`. |
| `tools/` | Install & packaging | Linux `systemd` unit, Windows 11 WSL2 installer, release packager, `tools/docmap/` HTML tree generator. |
| `docs/` | Guides & maps | [Architecture](docs/architecture.md), [Roadmap](docs/roadmap.md), [Local API](docs/publicompute-serve.md), [Beta Guide](docs/beta-tester-guide.md), [Codebase Map](https://publicompute.com/codebase-map) (local copy: `docs/codebase-map.html`). |

For contributors and coding agents exploring the codebase, start with [AGENTS.md](AGENTS.md) and [docs/architecture.md](docs/architecture.md).

---

## Build & Test From Source

On Linux without a GPU or model weights (requires stable Rust, C/C++ toolchain, Python 3.11+):

```sh
# Unit & integration tests (proto, agent, client)
cargo test --locked -p publicompute-proto -p publicompute-agent -p publicompute

# Stage tests without CUDA/llama backend
RUST_TEST_THREADS=2 cargo test --locked -p publicompute-stage --no-default-features

# End-to-end HTTP loopback suite (OpenAI, Anthropic, /ui/)
cargo build --locked -p publicompute
python3 -B client/tests/serve_loopback.py
```

To reconstruct and build the patched CUDA `llama.cpp` engine (`sm_75`, `sm_86`, `sm_89`, `sm_120`), see [engine/README.md](engine/README.md) and [tools/pacchetto/README.md](tools/pacchetto/README.md).

---

## Community TODO

Post-beta priorities we want to build together — see the **[Full Contributor Roadmap](docs/roadmap.md)** for detailed specs, entry points, and "Where to start" hints for every item:

- [ ] **Native Windows client (`x86_64-pc-windows-msvc`) & Gaming-Aware mode** — remove the WSL2 RAM ceiling and `.vhdx` NVMe overhead; auto-drain and pause smoothly when a game or 3D render launches, plus quiet "Silent Night" power/thermal profiles.
- [ ] **Apple Silicon (Metal Unified Memory), AMD (ROCm / Vulkan) & Intel Arc** — treat high-RAM Macs (`64–192 GB`) as zero-PCIe-penalty anchors, and support multi-GPU single-stage (`--tensor-split`) on multi-card PCs.
- [ ] **Coding-agent optimizations** — persistent prefix/KV cache on the head stage (`< 1 s` TTFT on large repos), parallel sub-agents over borrowed seats in `publicompute serve`, and distributed vision/audio input.
- [ ] **Advanced speculative decoding (`DFlash2` / tree speculation)** — generate multiple tokens per WAN round-trip to hide `30–60 ms` cross-region latency.
- [ ] **Full P2P "Torrent" UX** — clickable `publicompute://` magnet links, full P2P GGUF swarm independent of Hugging Face CDN, and *seed-only* mode for high-bandwidth fiber peers.
- [ ] **Verifiability & decentralization** — lightweight commit-first Proof-of-Inference block challenges, `/24` anti-colocation & hot-standby rewire, and self-hosted / federated coordinators.
- [ ] **Cooperative extensions** — asynchronous GPU time-bank ("lend at night, use by day"), overnight batch jobs, and distributed multimodal/LoRA workloads.

---

## AI Full Disclosure

This software is developed with strong assistance from AI coding agents, with humans leading the ideas, the design, the testing and the debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. The acknowledgement below is equally important: this would not exist without `llama.cpp` and GGML, largely written by hand.

## Acknowledgements

### `llama.cpp` and GGML

The engine is a small fork of `llama.cpp`: a set of patches in `engine/patches` that let a process load and run only a range of layers of a GGUF model, and pass the hidden state to the next stage. Everything else — the kernels, the quantization formats, the GGUF ecosystem — is the work of Georgi Gerganov and the `llama.cpp` contributors. We are grateful, and the patches keep their MIT license.

### antirez and DwarfStar

The idea for PubliCompute came from studying DwarfStar, the inference engine by antirez. I'd like to thank him for his indirect contribution to the project.

---

## Contributing & Support

Contributions are welcome, especially bug reports from real hardware and lines.

- Please open an issue before a pull request that adds a feature, so we can discuss it first.
- Send pull requests to the `dev` branch, not `main`.
- Follow the existing style: simple code, comments that explain why, no abstractions without a reason.
- By contributing you agree that your work is released under the license of the files you change.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and test commands. For a list of features to develop see [Community TODO](#community-todo); if you have an idea or implementation of a feature that isn't listed there, open a dedicated issue or join the discussion on [r/PubliCompute](https://www.reddit.com/r/PubliCompute/).

We put great effort into code readability and repo navigation (see [AGENTS.md](AGENTS.md), [docs/architecture.md](docs/architecture.md), and the interactive [Codebase Map](https://publicompute.com/codebase-map)) to ensure everybody can contribute to PubliCompute.

If you'd like to help cover the cooperative's seed infrastructure and testing costs, you can support the project on [Ko-fi](https://ko-fi.com/jacopoleonardi).

## License

The app, the agent, the Chain stage and the installer are released under the [Apache License 2.0](LICENSE). The engine patches in `engine/patches` are released under the MIT license, like `llama.cpp`. "PubliCompute" and the logo are not covered by these licenses.
