# PubliCompute Roadmap

Engineering work that an open-source contributor can pick up. Updated 2027-01-02.

PubliCompute is a free, access-based cooperative of gaming GPUs: you lend your card, you get access to models no single card can run. Four principles do not change, and every item below must respect them:

- **Cooperative, not a marketplace.** No cash-out, no API resale, no speculation.
- **Zero accounts.** Identity is a local Ed25519 keypair. No login, no cookies, no tokens handed out.
- **`ROOM_E2E_V1` fails closed.** Prompts and replies are encrypted from the client to the head stage. No plaintext fallback, ever. The coordinator relays ciphertext and sees scheduling metadata only.
- **Simple, readable code.** Short functions, few abstractions, comments that say why. A feature that needs a framework to explain is the wrong feature.

Read [docs/architecture.md](architecture.md) first (10 minutes). It defines the process map (`client` → `agent` → `stage`), the control and data flow, and the invariants referenced below.

## How to read an entry

```
### Title (`slug-id`)
**Status:** Open · **Scope:** <crates/areas> · **Difficulty:** Starter / Medium / Hard
```

- **Status** is `Open` (nobody is working on it; claim it by commenting on, or opening, an issue) or `Currently WIP` (someone is on it; talk to them before starting a parallel implementation).
- **`slug-id`** is stable. It never changes after publication, even if the title does. The public page `publicompute.com/roadmap` uses it as the key for the `Currently WIP` badge and for per-item community votes, so votes show which items people actually need. Do not rename slugs in a PR.
- **Difficulty:** `Starter` is a few hundred lines with an obvious test. `Medium` touches two or three crates and needs a short design note in the issue. `Hard` needs a design discussion before code.
- **What to build** is the behavior we want and the edge cases that usually bite. **Where to start** names real files in this repository.

Conventions you will meet in the code:

- Some older identifiers are Italian (`Lettura`, `Telemetria`, `esito`, `Stages::attivita`). Match the naming of the file you are editing; do not mass-rename in a feature PR.
- The coordinator is not part of this repository. Items that also need coordinator changes are scoped here to the public side: `proto/publicompute/...` contracts, agent, stage, client.
- Proto changes must be additive and keep `proto/testdata/` fixtures and the golden tests in `proto/rust/tests/golden.rs` passing.
- Tests run without a GPU or weights. See [CONTRIBUTING.md](../CONTRIBUTING.md): `agent/src/bin/fake_stage.rs` and `stage/src/simulator.rs` are the mocks to extend.

Sections:

1. [Native clients and host experience](#1-native-clients-and-host-experience)
2. [Heterogeneous hardware](#2-heterogeneous-hardware)
3. [Coding agents](#3-coding-agents)
4. [Decoding and model tooling](#4-decoding-and-model-tooling)
5. [Distribution: the AI torrent](#5-distribution-the-ai-torrent)
6. [Verifiability and decentralization](#6-verifiability-and-decentralization)
7. [Beyond interactive chat](#7-beyond-interactive-chat)
8. [Starter tasks](#8-starter-tasks)

---

## 1. Native clients and host experience

### Native Windows client (`windows-native-client`)

**Status:** Open · **Scope:** `client`, `agent`, `stage`, `engine`, `tools/install`, `tools/pacchetto` · **Difficulty:** Hard

**What to build:** `x86_64-pc-windows-msvc` builds of `publicompute`, `publicompute-agent` and `publicompute-stage` that run without WSL2. Today Windows runs the Linux stack inside WSL2, which caps RAM at 50% of the host by default (it starves the VRAM → RAM → NVMe expert tiers) and puts model files behind an ext4 `.vhdx`, adding overhead to NVMe reads. Native removes both. The pieces:

- **Local IPC.** Replace the Unix socket with a Named Pipe (`\\.\pipe\publicompute-agent`) or an authenticated loopback listener. Keep the existing JSON-lines request model so there is still one protocol. The pipe ACL must admit only the installing user (and a local group that plays the role of `publicompute-agent`) and must reject remote clients (`PIPE_REJECT_REMOTE_CLIENTS`). The socket is the only local gate: there is no token.
- **Supervision.** Put each stage in a Job Object with kill-on-close. That is the Windows equivalent of `PR_SET_PDEATHSIG`: an orphan must not keep the GPU locked. Windows has no SIGTERM; use the stage's existing `--stop-on-stdin-eof` flag for graceful stop.
- **Service and tray.** A Windows service for the agent (starts at boot, runs without a login session) and an optional tray icon showing the same state as `publicompute status`.
- **Build.** MSVC + CUDA build of the pinned engine and the Rust binaries, zip archive with `SHA256SUMS`, the existing offline Ed25519 manifest signature, plus Authenticode signing of every `.exe`/`.dll`.
- **Platform probes.** `O_DIRECT` becomes `FILE_FLAG_NO_BUFFERING`. RAM availability has no `/proc/meminfo` or cgroup. The Tier-3 `io_uring` reader is Linux-only; use its `pread`-pool fallback or overlapped I/O.

**Where to start:**

1. Run `cargo check --target x86_64-pc-windows-msvc -p publicompute-agent` and fix what fails first. The agent is already partly portable: `agent/src/identity.rs` has a `cfg(windows)` ACL path (`acl::riserva_all_utente`, built on `icacls`), and `agent/src/control.rs` has `cfg(not(unix))` stubs.
2. Implement the missing control listener. Today the non-Unix `Listener` at the bottom of `agent/src/control.rs` only logs "local control socket is unavailable on this platform". The `Control::handle(Request)` path above it is transport-independent; bind a pipe to it.
3. Port the client transport. `client/src/sock.rs` uses `std::os::unix::net::UnixStream` and `rustix` directly. Put connect/read/write behind a small trait, keep the deadline-bounded I/O semantics, and add the Windows implementation. `client/src/main.rs` uses `signal-hook` and `crossterm`; both need a Windows check.
4. **Trap:** `DiskSpace::available_bytes` in `agent/src/gguf_partial.rs` returns `u64::MAX` on non-Unix. Left alone, the free-disk guard silently turns off. Implement it with `GetDiskFreeSpaceExW`.
5. `agent/src/hardware.rs` derives RAM availability from `/proc/meminfo` and cgroup v2 (`probe_ram_availability`); add a Windows branch. `stage/src/pcie.rs` returns `0` off Linux; load `nvcuda.dll` the same way it loads `libcuda.so.1`.
6. Engine and packaging: `engine/source.sh` and `tools/pacchetto/build-linux.sh` are POSIX shell for Ubuntu 22.04. Add a Windows build script beside them rather than generalizing them. Keep `engine/BASE` as the single source of the pinned commit.
7. Reuse `tools/install/install-windows-wsl2.ps1` and `tools/install/test_windows_wsl2.py` as the model for installer tests. Keep the WSL2 path working until native reaches parity; `OsInfo.is_wsl2` in `proto/publicompute/node/v1/hardware.proto` already tells the scheduler which one it is talking to.

### Gaming-Aware mode (`gaming-aware-mode`)

**Status:** Open · **Scope:** `agent`, `client`, `proto` · **Difficulty:** Medium

**What to build:** the card leaves the network when you start a game, and comes back when you stop. Detect games, Blender, and any heavy 3D or compute load that is not ours. Then:

1. Stop accepting new chats on the node's chain.
2. Let in-flight turns finish, bounded by a short grace period. Do not cut a reply mid-stream.
3. Release the stage and free the VRAM. The game must never see a half-loaded engine.
4. After the GPU has been idle for a configurable time, rejoin the lobby by itself.

Edge cases that decide whether people keep this on:

- **False positives.** A browser uses the GPU. Our own stage uses the GPU. Detection needs a denylist/allowlist of process names (user-editable), a VRAM/utilization threshold, and it must exclude the stage's own PID.
- **Flapping.** Alt-tabbing out of a game must not bounce the node in and out of a chain. Use hysteresis on both edges (enter fast, leave slow).
- **Manual override wins.** `publicompute pause` / `start` are explicit and persisted. Automatic drain is transient and must not be written to the pause file, or it will fight the user.
- **Hard deadline.** If the chain cannot drain inside the grace period (a long generation), release anyway. The gamer comes first; the chain recovers through its normal fault path.
- **Multiple GPUs.** Only the GPU the game uses should be released when the node owns several.

**Where to start:**

- The protocol already has the states. `Availability` in `proto/publicompute/node/v1/session.proto` defines `AVAILABILITY_USER_ACTIVE`, but the agent only ever sends `Idle` and `PausedByHost`: see `availability_now` and `send_availability` in `agent/src/session.rs`. Emitting `UserActive` is the smallest correct first step.
- **Key gap:** pausing is not graceful today. The session loop calls `Stages::release_current("agent paused by host")` (`agent/src/session.rs`, `agent/src/stages.rs`) immediately. You need a drain path that waits on active leases and conversations first. Hooks: `Stages::inference_active_rx`, `begin_activity`, the lease table in the session loop, and `Request::Drain` handling in `agent/src/control.rs`.
- The sampler is `agent/src/gpu.rs` (`avvia_campionatore`, every `PERIODO` = 10 s, via `nvidia-smi`). `process_vram_bytes` and `interpreta_processi` already parse per-process VRAM; extend the query to see other processes' graphics usage.
- Surface the state in `client/src/status.rs` and `client/src/render.rs`, so the TUI says "paused: game detected", not just "not contributing".
- Tests: `agent/src/session/tests/`, `agent/src/control.rs` tests, and `agent/src/bin/fake_stage.rs` as the stage.

### Silent Night thermal and acoustic profiles (`silent-night-profiles`)

**Status:** Open · **Scope:** `agent`, `client`, `proto` · **Difficulty:** Medium

**What to build:** named profiles (for example `night`, `day`, `performance`) that cap the noise and heat of a contributing card, applied and restored by the agent:

- **Power limit** through NVML (`nvmlDeviceSetPowerManagementLimit`, equivalent to `nvidia-smi -pl`) as a percentage of rated power.
- **Temperature ceiling.** When the card exceeds it, back off: stop taking new chats, drain, resume below a lower threshold.
- **Fan curve.** Only where the platform exposes fan control. Do not promise it; the power limit is the reliable lever.
- **Schedule.** A quiet-hours window that selects the profile.
- **Dormant auto-start.** The agent stays enrolled and connected with no engine loaded and no CUDA context (card at idle clocks, fans off). It loads a stage only when the network assigns one.

Things that make this harder than it looks:

- **Privileges.** The agent runs as an unprivileged user with `NoNewPrivileges=true` and `ProtectSystem=strict` (see `tools/install/publicompute-agent.service`). Setting a power limit normally needs root. Decide and document the mechanism (a tiny privileged helper, or `ExecStartPre=+`/`ExecStopPost=+` lines in the unit) and keep the agent itself unprivileged.
- **Always restore.** On exit, crash, or `SIGKILL`, the card must return to its original limit. A node that leaves a GPU throttled forever will be uninstalled.
- **Scheduler honesty.** The scheduler estimates throughput and energy from the declared power limit. Changing the profile must be reported, not hidden.

**Where to start:**

- The knob exists but nothing applies it. `--power-limit-percent` (30–100, default 70) in `agent/src/main.rs` only flows into `HostPolicy.power_limit_percent` via `hardware::profile` in `agent/src/hardware.rs`; `temperature_limit_celsius` is hardcoded to `83` there. `proto/publicompute/node/v1/hardware.proto` documents the semantics of both fields.
- `AVAILABILITY_THERMAL_LIMIT` and `AVAILABILITY_OUTSIDE_SCHEDULE` are defined in `proto/publicompute/node/v1/session.proto` and never emitted. Wire them next to `availability_now` in `agent/src/session.rs`.
- Temperature and power draw are already sampled in `agent/src/gpu.rs` (`Lettura.temperature`, `potenza_w`) and reported as `GpuTelemetry`.
- To re-advertise a changed profile, use the reconnect generation (`Live::reconnect_rx` in `agent/src/control.rs`): `Hello` carries the hardware profile.
- Profile selection belongs on the control socket next to `Request::Preference`/`Request::Pause` (`agent/src/control.rs`), with a `publicompute` subcommand in `client/src/main.rs`.

---

## 2. Heterogeneous hardware

### Multi-GPU single stage (`multi-gpu-single-stage`)

**Status:** Open · **Scope:** `agent`, `stage`, `stage/llama-sys`, `proto` · **Difficulty:** Hard

**What to build:** a PC with two or more GPUs (for example `2 × 3090`, or `16 GB + 12 GB`) runs **one** `publicompute-stage` process spanning all of them, instead of several stages on one host. Benefits: no TCP/TLS hop between stages of the same machine (zero intra-host RTT), the fixed per-stage memory overhead is paid once, and the node advertises one large stage to the scheduler.

Required behavior:

- The agent selects a **set** of GPUs, not one. The node is lost if any selected card is lost.
- The stage splits layers across the cards proportionally to usable VRAM by default, overridable.
- Admission and memory estimates use the sum of per-card budgets, and an OOM on either card is reported against that stage.
- The PCIe bandwidth figure reported to the scheduler is the minimum across the cards (the slow link is what bounds expert uploads).

**Where to start:**

- Today it is strictly single-card. `agent/src/main.rs` resolves one selector (`--gpu`, `--gpu-uuid`, `PUBLICOMPUTE_GPU_UUID`, or `CUDA_VISIBLE_DEVICES`) into one UUID; `agent/src/gpu.rs` `Monitor` tracks one `uuid: Option<String>`; `agent/src/stages.rs` sets `CUDA_VISIBLE_DEVICES` to that one UUID when it spawns the stage.
- `HardwareProfile.gpus` in `proto/publicompute/node/v1/hardware.proto` is already `repeated`, and `EngineSettings.device` is the free-form selector. Define what a multi-entry `gpus` list means to the scheduler (one stage spanning them) and document it there.
- In the stage, `stage/src/engine.rs` fills `llama_model_params` with `n_gpu_layers`, `layer_start`, `layer_end` and the expert overrides, and nothing else. Add `--tensor-split` (and a main-GPU choice) to the argument parser in `stage/src/main.rs`, plumb them into the params there (the fields are in the bindgen output of `stage/llama-sys/wrapper.h`, which includes `llama.h`), and add `--tensor-split` to the coordinator-owned list in `validate_extra_args` (`agent/src/stages.rs`) so `--stage-arg` cannot override it.
- Budgeting: `stage/src/admission.rs`, `stage/src/offload.rs` (MoE cache sizes), `agent/src/gpu.rs` (`select_stage_vram`, `stable_vram_baseline`, `is_oom_stderr_line`). `probe_pcie_h2d_bandwidth` only measures device 0.
- **Pitfalls:** splitting layers across cards keeps results identical to one card, but splitting rows inside a layer changes floating-point reduction order; keep layer split as the default and measure before enabling anything else. Without NVLink, cross-card traffic goes over PCIe every token.

### Apple Silicon: Metal unified memory (`apple-silicon-metal`)

**Status:** Open · **Scope:** `agent`, `stage`, `stage/llama-sys`, `engine`, `tools/install`, `tools/pacchetto` · **Difficulty:** Hard

**What to build:** Macs with `64–192 GB` of unified memory as first-class nodes. One pool of 150–800 GB/s memory with no PCIe copy is an ideal anchor for big MoE models that cannot fit in gaming VRAM. Required:

- A real Metal inventory: usable GPU working-set size (not total RAM; macOS caps it unless the wired limit is raised), memory bandwidth per chip, thermal state.
- Correct accounting. On unified memory, VRAM and RAM are the **same** bytes. Admission must not count them twice, and RAM-tier expert offload (`--offload-experts-cpu`) makes no sense on such a node.
- A macOS build of the stage with the Metal backend, a `launchd` unit, and notarized packaging.
- Numerics checked against the CUDA path (see `amd-intel-mixed-backends`: same issue, same tolerance tooling).

**Where to start:**

- The protocol is ready: `GpuInfo.unified_memory`, `GpuVendor.GPU_VENDOR_APPLE`, `OS_FAMILY_MACOS` and `memory_bandwidth_bytes_per_sec` are in `proto/publicompute/node/v1/hardware.proto`. Populate them truthfully; document in that file that `vram_bytes` on Apple is the Metal working set and `pcie_h2d_bytes_per_sec` is `0`.
- **The gap:** `agent/src/hardware.rs` already maps `macos` to vendor Apple, `unified_memory: true`, and backend `"metal"`, but the GPU list comes only from `nvidia-smi` (`agent/src/gpu.rs`). On a Mac `agent/src/main.rs` logs "no NVIDIA GPU detected; reporting a CPU-only node". Add a Metal probe and put the GPU source behind a small trait (shared with `amd-intel-mixed-backends`).
- `hardware.rs` reads `/proc/meminfo` and cgroups for RAM availability; add a macOS branch.
- Engine: `stage/llama-sys/build.rs` and `stage/build.rs` link the native engine; add the Metal frameworks. Patch `0018-cuda-long-cache-fast-lane.patch` in `engine/patches/` is CUDA-only; confirm the stage patches build with the Metal backend and run the CPU tool from `engine/README.md` for parity.
- `client/src/main.rs` already has a `cfg(target_os = "macos")` branch for opening URLs. The control socket works on macOS as is.
- Packaging: `tools/pacchetto/` assumes an Ubuntu container. Write a separate macOS script and `launchd` plist beside `tools/install/publicompute-agent.service`.

### AMD (ROCm, Vulkan), Intel Arc, and mixed-backend chains (`amd-intel-mixed-backends`)

**Status:** Open · **Scope:** `engine`, `agent`, `stage`, `proto` · **Difficulty:** Hard

**What to build:** nodes on non-NVIDIA GPUs, and chains where stages run on different backends (for example CUDA head, ROCm middle, Vulkan tail). Three separable jobs:

1. **Probing.** Detect AMD (ROCm/`amd-smi`, or sysfs), Intel Arc (Level Zero/`xpu-smi`, or Vulkan) and report vendor, VRAM, bandwidth and backend truthfully.
2. **Engine.** Build and run the stage on ROCm and/or Vulkan; verify each patch in `engine/patches/` on each backend.
3. **Numerical tolerance.** FP16 and quantized arithmetic is not bit-identical across backends. Greedy decoding can diverge on near-tied logits, and any integrity check that compares hidden states will see noise. Measure, per backend pair, the deviation of hidden states at stage boundaries and of the final logits/logprobs, then set tolerances from the data. A public mixed chain is allowed only for pairs with measured numbers committed to the repository.

**Where to start:**

- `GpuVendor` already has `AMD` and `INTEL`, and `EngineInfo.backends` documents `"rocm"` and `"cpu"` (`proto/publicompute/node/v1/hardware.proto`). `agent/src/hardware.rs` hardcodes `Nvidia`/`"cuda"` for anything that is not macOS, and `agent/src/gpu.rs` only speaks `nvidia-smi`. Split it into a probe trait with one implementation per vendor.
- `engine/README.md` shows the CMake flags (the CPU test build passes `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF`; flip them). Patch `0018-cuda-long-cache-fast-lane.patch` is CUDA-specific and gated by `PUBLICOMPUTE_FA_FAST`, which the agent sets in `agent/src/stages.rs` only for `q4_0` caches; decide how it degrades on other backends. `0019-shared-moe-cache.patch` and `0022-moe-cache-ssd-tier.patch` mention no CUDA symbols, but verify them on a real device.
- Boundary activations travel as `StateFormat` (`FP32`, `FP16`, `INT8_ROW`, `INT8_STREAM`) defined in `proto/publicompute/stage/v1/stage.proto`. Quantized formats add their own error; measure each combination, not just FP16.
- Existing numeric tooling to extend: `stage/src/seed_check.rs` (replays seeded samples against a verifier's logits, counts mismatches above configurable margins), `stage/tests/parked_parity.rs`, `stage/tests/draft_engine.rs`, and the CPU tool `llama-publicompute-stage-test` built by `engine/README.md`.
- `stage/src/pcie.rs` probes CUDA only; it must return "unmeasured" (`0`) on other backends rather than a wrong number.

---

## 3. Coding agents

### Persistent prefix / KV cache (`persistent-prefix-cache`)

**Status:** Open · **Scope:** `stage`, `agent`, `proto`, `client` · **Difficulty:** Hard

**What to build:** coding agents (Claude Code, Codex, OpenCode) resend 30–80k tokens of almost identical context every turn. Keeping the KV state of a conversation's prefix warm, in RAM and on NVMe rather than only in a VRAM slot, turns a 30–60 s time-to-first-token into `< 1 s` on repeat turns.

Design constraints:

- **Every stage holds the KV of its own layers.** "On the head" is not enough: to skip prefill, the head picks the reuse position and every stage must be able to restore its slice, or answer with a cache miss so the head falls back to a full prefill. A head-only cache saves tokenization, not compute.
- **Reuse must be exact.** Match on token IDs and owner, never on text similarity.
- **Privacy.** KV state is derived from end-to-end encrypted user turns. A disk tier needs encryption at rest with a per-process ephemeral key that is never written down, must be deleted when the stage exits, and must be dropped on a chain epoch change (the `Reset` message already means "discard all retained state"). Keep reuse scoped to the owner: no sharing across users, even for identical prefixes.
- **Bounded.** RAM and NVMe budgets are explicit, with eviction priority and a hard cap per owner.
- **Stable prefixes.** If the client re-renders the prompt differently each turn (different template whitespace, trimmed history), the prefix stops matching and all of this is wasted.

**Where to start:**

- The head already parks conversations: `stage/src/parking.rs` keeps `Parked { owner, tokens, checkpoint, since }` per slot, reuses only on an exact owner and token-ID prefix (`matched_position`), and ranks eviction in `choose` (reuse > virgin slot > public LRU > member LRU after grace). The TTLs are `--park-ttl-s` and `--park-grace-s` (and `park_ttl_s`/`park_grace_s` in `StageAssign`, `proto/publicompute/node/v1/chain.proto`). Your tier goes behind this, not beside it.
- Reuse handshake: `Open.start_position`, `Open.restore_checkpoint` and `ACK_KIND_CACHE_MISS` in `proto/publicompute/stage/v1/stage.proto`; `stage/src/conversation.rs`, `stage/src/kv_cache.rs` (allocation, rollback, eviction) and `stage/src/slot.rs` (slot ownership, generations).
- Ownership tags come from `owner_key`/`member_key` in `proto/publicompute/stage/service/v1/service.proto`.
- Parity tests to extend: `stage/tests/parked_parity.rs`, `stage/tests/attention_cache.rs`. Everything can be tested against `stage/src/simulator.rs` without a GPU.
- Client side, keep the rendered prompt byte-stable: `client/src/serve/prompt.rs` (templates, history trim) and the transcript cache in `client/src/serve/cache.rs`, which replays exact bytes and is scoped by room and model.
- `Usage.cached_prompt_tokens` in `proto/publicompute/node/v1/work.proto` already reports hits. Use it to show the gain.

### Parallel sub-agents over borrowed seats (`parallel-sub-agents`)

**Status:** Open · **Scope:** `client`, `proto` · **Difficulty:** Medium

**What to build:** coding agents spawn sub-agents that work on the same project at the same time. `publicompute serve` should run those concurrent requests across the chain's free (borrowed) seats cleanly: one member's main thread keeps its assured seat, extra concurrent requests use borrowed seats when there are any, and get a clear, retryable answer when there are none.

Behaviors to get right:

- **Fair degradation.** No free seat must not stall the main agent thread. Return a fast, explicit busy response that agent tools retry (HTTP `429`/`529` with `Retry-After`), not a hung socket.
- **Isolation.** A sub-agent's cancel or failure must not cancel its siblings.
- **Shared prefix.** Sub-agents of one project share a long common prefix. This pairs with `persistent-prefix-cache`; at minimum do not make it impossible.
- **Observability.** `-v` should say which seat class each request got.

**Where to start:**

- Seat classes already exist in the protocol: `Class { Seat, Quota, Borrowed }` in `proto/rust/src/room.rs`, carried in the signed grant; the agent maps them in `agent/src/session/room.rs` (`member_seat`), and the wire field is `member_seat` in `proto/publicompute/stage/service/v1/service.proto`. `docs/publicompute-serve.md` documents the rule ("assured seat for the first active request; additional concurrent requests share borrowed seats when available").
- `client/src/serve.rs` accepts up to `MAX_CONNECTIONS = 32` and serves each on its own thread; the turn itself runs in `client/src/serve/completion.rs` and `client/src/room_chat.rs` (reservation, deadlines, cancellation).
- Map "no borrowed seat" to a proper API error in `client/src/serve/openai.rs` and `client/src/serve/anthropic.rs`, and add a loopback test next to the existing ones in `client/tests/serve_loopback.py`.
- **Invariant:** do not add a plaintext side channel to coordinate sub-agents. Everything goes through `ROOM_E2E_V1` turns.

### Distributed multimodal input: vision and audio (`distributed-multimodal-input`)

**Status:** Open · **Scope:** `stage`, `proto`, `client`, `web/chat`, `engine` · **Difficulty:** Hard

**What to build:** let agents read screenshots, PDFs and UIs, and later accept audio, **without breaking `ROOM_E2E_V1`**. The head stage is the natural place for a lightweight encoder: it owns the token embedding, so an encoder on the head turns an image into embeddings at the positions where tokens would be, and every downstream stage sees ordinary hidden states. No other stage needs to know images exist.

Requirements:

- A versioned attachment format **inside** the encrypted request. The coordinator must never see an attachment, its size class aside.
- Fail closed. A head that does not support attachments must reject the request, not silently drop the image. A client must never send one to a chain that did not advertise support.
- Bounded sizes. Downscale on the client, cap pixels and total bytes, and raise limits deliberately.
- Prefix caching keeps working: image content needs a stable hash and placeholder tokens, or the token-ID prefix match in `stage/src/parking.rs` breaks.

**Where to start:**

- Today everything is text. `client/src/serve/openai.rs` rejects non-text content parts; `client/src/serve/anthropic.rs` rejects `image` and `document` blocks with a 400. The head request in `proto/publicompute/stage/service/v1/service.proto` carries `prompt_token`, `text`, `messages` only.
- **Size limit to plan around:** `MAX_REQUEST_LEN` is `2 << 20` (2 MiB) in `proto/rust/src/room.rs`, and `RoomInput` in `proto/publicompute/node/v1/work.proto` carries `offset`/`total` fragments so the head can bound its buffer. Any attachment work starts by deciding the new cap and its failure mode.
- The record format has three implementations that must stay in lockstep: `proto/rust/src/room.rs`, `web/chat/room.js` (zero-DOM state machine) and the test fixture `client/tests/room_fixture.py`. Update the vectors in `proto/testdata/room.json` and `proto/testdata/room_frames.hex`, and the tests `proto/rust/tests/room.rs` and `proto/rust/src/room/tests.rs`.
- Head side: `stage/src/head.rs` (tokenization, prompt ingest), `stage/src/service.rs` (request dispatch), `stage/src/engine.rs` (facade over `stage/llama-sys`). The pinned engine in `engine/BASE` has to provide an encoder path (upstream `llama.cpp` ships a multimodal library; check whether the pinned revision has it) and a new patch goes in `engine/patches/` following `engine/README.md` "Maintain the patch series".

---

## 4. Decoding and model tooling

### Advanced speculative decoding (`advanced-speculative-decoding`)

**Status:** Open · **Scope:** `stage`, `proto`, `engine` · **Difficulty:** Hard

**What to build:** on a WAN chain every generated token costs at least one round trip around the ring (30–60 ms between homes). Verifying several tokens per round trip multiplies effective tok/s. Candidates, in rough order of difficulty:

1. **Dynamic draft depth.** Adapt how many tokens to propose from measured acceptance *and* measured link RTT. A 2-stage chain on a 40 ms link wants deeper drafts than a chain on a LAN.
2. **Tree speculation.** Verify several candidate continuations in one pass using a tree attention mask, and accept the longest valid branch.
3. **`DFlash2`** (upstream `llama.cpp` PR `#33695`; features taken from layers `[19, 23, 27, 31, 35]`): support on 2-stage chains with VRAM headroom, or transport a compressed boundary vector. Evaluate against real `MTP K=1..3` numbers first; do not build it on a guess.

Hard invariant: **speculation must not change the output distribution.** The tail uses the same per-step seed for draft verification and for ordinary generation, so speculative and non-speculative decoding of the same request produce the same tokens.

**Where to start:**

- `stage/src/draft.rs` is the whole model of today's drafting: `DraftSource::{Ngram, Mtp}`, exact prompt lookup (`hybrid_prompt_lookup`, cap `HYBRID_LOOKUP_MAX_DRAFT = 8`), adaptive depth with pause (`DraftState::k_da_proporre` / `esito`, `SOGLIA_MEDIA`, `PASSI_PAUSA`), MTP planning (`piano_mtp`, `bozza_mtp`) and rollback (`effective_rewind_cap`, `rewind_boundary`). Drafted rows of one conversation are consecutive positions in one group step; a tree needs a parent index per row.
- Wire: `StepRow`, `Step`, `TokenRow` in `proto/publicompute/stage/v1/stage.proto`; the `Hello.mtp` capability bit is how a head learns the tail can draft. Extend additively and gate with a new capability.
- Flags: `--draft-max-tokens`, `--draft-source`, `--mtp`, `--mtp-model`, `--draft-max-rows` in `stage/src/main.rs`. `validate_extra_args` in `agent/src/stages.rs` keeps them coordinator-owned; keep it that way.
- RTT input: per-stage timings travel as `Confirmation.timings_json` (`ACK_KIND_TIMINGS`), produced in `stage/src/timings.rs`; `stage/src/calibration.rs` already models fixed plus per-row cost and link delay.
- Tree attention and DFlash2 need engine changes: add numbered patches to `engine/patches/`, as `0006-qwen35moe-mtp.patch` and `0011-qwen4-fused-mtp.patch` did for MTP.
- Tests without a GPU: `stage/tests/draft_engine.rs`, `draft_mtp.rs`, `draft_deepseek.rs`, `lookup_parity.rs`, driven by `stage/src/simulator.rs` and the test-only flags `--test-draft-oracle` / `--test-draft-corrupt-every`.

### `publicompute model prepare` and GGUF optimization tooling (`model-prepare-cli`)

**Status:** Open · **Scope:** `client`, `agent`, `proto`, `tools` · **Difficulty:** Medium

**What to build:** a command that takes a local GGUF (anything, not only Hugging Face downloads) and gets it ready to run on a chain: inspect it, check it is supported, compute the layer layout, and write what the network needs. Proposed shape:

```sh
publicompute model prepare ./my-model-Q4_K_M.gguf [--slices N] [--out DIR]
```

- **Inspect:** architecture, layer count, per-layer bytes, quantization mix, presence of MTP/draft tensors, tokenizer and template. Refuse clearly on unsupported architectures (the supported set is the stage patches in `engine/patches/`).
- **Layout:** suggested cut points and per-stage sizes for N stages, including the split/MTP layout a tail needs. Publish the layout spec in the docs so other tools can produce it.
- **Manifest:** per-tensor Merkle manifest and root (`pc-gguf-merkle-v1`), so the file can be served peer to peer (see `p2p-custom-gguf-swarm`).
- **Mixed-precision calibration:** tooling that drives an external quantizer (per-tensor quantization chosen from measured error) and reports quality against a reference. The quantizer stays out of tree; this repository owns the harness and the report format.

**Where to start:**

- All the hard logic exists in `agent/src/gguf_partial.rs`: `inspect_model`, `ParsedModel`, `StageSliceSpec`, `recomposed_size`, `recompose`, `verify_recomposed_gguf`, and the MTP helpers (`verify_fused_mtp_tail_file`, the `QWEN4_MTP_TENSORS` tables). `RECOMPOSED_ALIGNMENT = 4096` is an invariant for `O_DIRECT`/`io_uring`; never emit slices with other alignment.
- `agent/src/bin/gguf_slice.rs` is a working CLI with `inspect` and `slice` subcommands. It reaches the library with `#[path = "../gguf_partial.rs"]` includes. Decide first where shared code lives: either keep `model prepare` as a thin wrapper over `gguf_slice`, or move the GGUF code into a crate both `agent` and `client` depend on. The second is cleaner, and a separate PR.
- The client entry is `command()` in `client/src/main.rs`, which dispatches subcommands (`custom`, `lucky`, `pause`, `update`, ...). Add `model` there; test in `client/src/tests.rs`.
- Merkle code: `proto/rust/src/gguf_merkle.rs` (`TensorMerkleTree`, `MerkleManifest`, `MANIFEST_DOMAIN`) and fixtures in `proto/testdata/gguf_merkle.json`. Reuse them; do not invent a second hash format.

---

## 5. Distribution: the AI torrent

### Clickable `publicompute://` links (`magnet-links`)

**Status:** Open · **Scope:** `client`, `tools/install` · **Difficulty:** Medium

**What to build:** a link like `publicompute://room/<room_id>` that you can paste in X, Reddit, Discord or a Hugging Face model card. Clicking it opens the TUI directly on that room, with an immediate preview: model, your slice size, whether your VRAM fits, measured RTT to the room, seats free, and whether a chain forms now. Joining always requires an explicit confirmation.

Security is the design, because any web page can trigger a registered URL handler:

- The URL is **untrusted input.** Strict parser, length cap, no shell interpolation, no path handling.
- **Never auto-join.** Show the preview, then ask.
- **Invite codes are credentials.** The `PC-XXXXX-XXXX` code for a private room is single-use and already redacted in error text. Do not make it part of a link that is meant to be shared publicly. Public lobby rooms join by room ID.
- Unknown hosts, unknown versions and malformed input all produce a plain error, never a partial action.

Per-OS registration: Linux `.desktop` file with `x-scheme-handler/publicompute` (installed by `install.sh`); macOS bundle URL type (needs a minimal app bundle; see `apple-silicon-metal`); Windows `HKCU\Software\Classes\publicompute` (see `windows-native-client`); under WSL2 the Windows wrapper created by the installer must forward to `wsl.exe`. The handler must also open a terminal, because the TUI needs one.

**Where to start:**

- The preview already exists as an API call: `preview_join` returns `Preview` in `client/src/custom.rs` (`estimated_stage_bytes`, `your_vram_gib`, `vram_ok`, `rtt_ms`, `forms_chain_now`, `missing_gpus`, ...) and `execute_join` joins by `room_id` or code. `join()` there already has the flow: preview, confirm (`confirm`, `--yes`), then join.
- Add the URI parser as a pure function in a new module and test it exhaustively (`client/src/tests.rs`, `client/tests/custom.rs`). Dispatch from `command()` in `client/src/main.rs`; the TUI is `interactive()` in the same file with drawing in `client/src/render.rs`. Remember `ReaderGate` (see `docs/architecture.md`): only one owner of stdin at a time.
- Installer: `install.sh` and `tools/install/` (unit, uninstaller; the uninstaller must remove the handler too). `tools/install/prova-install.sh` is the smoke test to extend.

### Full P2P GGUF swarm for custom and community models (`p2p-custom-gguf-swarm`)

**Status:** Open · **Scope:** `agent`, `proto` · **Difficulty:** Hard

**What to build:** when a model goes viral or is private, nodes must fetch it from each other, not from one CDN. A node that holds a verified copy serves chunks over `iroh`/QUIC to nodes that need the same layers. Every chunk is verified against a Merkle proof in RAM before it touches the disk, and the root comes from a trusted source (the room's signed stage assignment), never from a peer.

Pieces:

1. **Fetch path.** A range source that satisfies the downloader's slice reads from seed peers (chunks keyed by tensor name and chunk index), verifies each, and falls back to HTTP when no peer has the data.
2. **Publish path.** Tooling to compute the manifest and root from a local GGUF, for whoever has the model on day 0 (shares the manifest code with `model-prepare-cli`).
3. **Swarm hygiene.** Peers that only send bad chunks are dropped; seeding never interferes with chain traffic.

Why the Merkle trees are per tensor: a peer seeds the *recomposed slice* for its own layers, and a different node needs a different layer range. Tensor-relative chunks are reusable across slices; whole-file hashes would not be.

**Where to start:**

- The wire protocol is written: `agent/src/gguf_seed.rs` (`ALPN = "publicompute/gguf-seed/1"`, `GgufSeedHandler` with a per-`(peer, model_fp, expiry)` allowlist, `serve_request`, `fetch_chunk`, `ChunkAssembler::verify_and_write`, `SeedLimits`, `UploadBucket`). Its header still says `#![allow(dead_code)]` (primitives ready for integration): **wiring these into the download path is the work.**
- Downloader abstraction: the `RangeSource` trait in `agent/src/gguf_partial.rs`, with `HttpRangeSource` and `LocalFileSource` today. A `PeerRangeSource` (peer first, HTTP fallback) is the natural seam.
- Contract fields already exist in `proto/publicompute/node/v1/chain.proto`: `CustomStageSource.merkle_root`, `CustomStageSource.seed_peers` (`SeedPeer` with layer range, head/tail and MTP flags), and `CustomStageFile{url, sha256, size}`. `AGENT_FEATURE_GGUF_PEER_SEED` and `CachedCustomStage.seedable` in `proto/publicompute/node/v1/session.proto` advertise capability and inventory.
- Hash code and vectors: `proto/rust/src/gguf_merkle.rs`, `proto/testdata/gguf_merkle.json`, `proto/rust/tests/golden.rs`.
- Where downloads plug in: `agent/src/stages/custom.rs`, `agent/src/custom_cache.rs`, `agent/src/models.rs`.
- **Invariants** (they are in the module header; keep them): bulk seeding uses direct paths only (`require_direct`, never the relay), it yields on active inference (`SeedStatus::Busy`), it has its own concurrency limits, and every chunk is verified before `write_all_at`.

### Seed-only mode (`seed-only-mode`)

**Status:** Open · **Scope:** `agent`, `client`, `proto` · **Difficulty:** Medium

**What to build:** a peer with symmetric fiber and a large NVMe but no free GPU at the moment can still help: it keeps verified copies of official and community model slices and serves them to nodes that are joining, cutting their wait from hours to minutes. It joins no chain and takes no seat.

Requirements: an explicit opt-in (`publicompute seed`), a disk budget, an upload cap and a schedule (nobody wants their uplink eaten at 8 pm), a status line in the TUI (bytes served, peers, models held), and clean exit. Model data must be exactly what was verified; the node never seeds anything it has not checked against the Merkle root.

**Where to start:**

- Mode selection: `ContributionMode` and `ContributionPreference` in `proto/publicompute/node/v1/session.proto` (`CUSTOM`, `LUCKY`). Add an additive `SEED_ONLY` value. The agent receives preferences through `Request::Preference` in `agent/src/control.rs`; download policy (`slice`/`full`) already lives in `agent/src/contribution.rs` and `Stages::set_download_policy`.
- A CPU-only start already works: `agent/src/main.rs` logs "reporting a CPU-only node" when it finds no GPU. Check that nothing else (initial enrollment, `gpu_profile_missing`, `FREE_SEAT_REASON_VRAM_TOO_SMALL`) treats the missing GPU as a fault in this mode.
- Seeding machinery is `agent/src/gguf_seed.rs` (`register_tensor`, `SeedLimits::max_upload_bps`, default 50 MB/s) and the advertised inventory is `ModelInventory` with `CachedCustomStage.seedable`. NAT reachability matters because bulk seeding is direct-only: `agent/src/nat.rs` classes a node; refuse to offer seeding when unreachable.
- Client: `client/src/main.rs` (subcommand), `client/src/status.rs` and `client/src/render.rs` (display).
- Depends on, and pairs with, `p2p-custom-gguf-swarm` for the fetch side.

---

## 6. Verifiability and decentralization

### Lightweight commit-first Proof-of-Inference challenges (`proof-of-inference-challenges`)

**Status:** Open · **Scope:** `stage`, `proto`, `client` · **Difficulty:** Hard

**What to build:** a cheap way to catch a stage that is lazy (skips layers), tampered (runs a different or smaller model), or returns noise, **without** exposing any user data and without touching `ROOM_E2E_V1`. Sketch, in the style of random-projection block checks:

1. A challenger picks a block (a stage's layer range) and an input.
2. The stage computes the block and sends a **commitment** to its output (a hash of a projection of the output). It commits *before* it learns which random projection will be checked.
3. The challenger reveals the projection seed. The stage sends the projected values.
4. A verifier holding the same weights recomputes that one block and compares by cosine similarity (the target is `>= 0.99`, to be set from data) and checks the commitment.

The constraint that shapes the design: activations derived from a user's encrypted turn must never be shown to a verifier, since they can be inverted back to text. So challenges run on **challenger-generated canary inputs** injected into the normal stream, indistinguishable from real traffic, never on user turns.

Decisions to settle in the issue before code: who initiates (head stage, or the client as a room participant); who verifies and how they hold the weights for the block; how INT8/FP16 transport formats and heterogeneous backends widen the tolerance (see `amd-intel-mixed-backends`); what the chain does on a failed challenge (reported blame versus chain rebuild).

**Where to start:**

- The existing building block is `stage/src/seed_check.rs`: replays the tail's seeded samples against a verifier's logits and counts mismatches above tolerance (`TOLLERANZE_RIEPILOGO`), treating near-ties as rounding, not fraud. Study it first; it is the only check in the tree that handles numeric noise honestly.
- Messages would ride `STREAM_CONTROL` in `proto/publicompute/stage/v1/stage.proto` next to `Confirmation`. Add new message types additively; frame bounds are enforced in `proto/rust/src/wire.rs` and tensor/batch bounds in `stage/src/safeguards.rs`.
- The stage loop: `stage/src/stage.rs` (compute thread and stream loops) and `stage/src/network.rs` (inter-stage streams). `stage/src/tls.rs` holds the peer mTLS; challenge traffic stays inside it.
- Commitment test vectors live in `proto/testdata/logic/vectors.json` (shared wire/commitment vectors) and `proto/testdata/logic/ours.json`; add yours there and check them from `proto/rust/tests/golden.rs`.
- Client-initiated variant: `client/src/room_chat.rs` is where turns are sent and the pin is verified.

### Self-hosted and federated coordinator (`self-hosted-federated-coordinator`)

**Status:** Open · **Scope:** `proto`, `agent`, `client`, `docs` · **Difficulty:** Hard

**What to build:** universities, labs and communities should be able to run their own coordinator with zero cloud, and later federate lobbies. The production coordinator is not in this repository, so the open work here is the **contract**: a written protocol specification, a conformance test suite, configuration for non-default coordinators, and a minimal reference implementation (which may live in a separate repository).

1. **Specification.** Enrollment, the control stream (`Hello`/`Welcome`, heartbeat, availability), leases and room turns, stage assignment and release with epochs, signed capabilities, and the versioning rules (`ProtocolVersion`, `min_agent_version`). Written from the `.proto` files and from what the agent actually does, with the invariants that are easy to get wrong (an assignment epoch must fence stale releases; a node must not serve a room chain without `AGENT_FEATURE_ROOM_E2E_V1`).
2. **Conformance suite.** Golden traces that any coordinator implementation can be replayed against, alongside the existing fixtures.
3. **Client and agent configuration.** Pointing at a private coordinator, with the trust anchor stated explicitly (see below).
4. **Reference coordinator.** Single room, static placement, enough to run a lab.
5. **Federation (design only at first).** How lobbies are advertised between coordinators, what metadata crosses, and what never does.

**Trust is the hard part.** The client pins the coordinator's signing key before it encrypts anything; without a pin, rooms stay disabled. The production key is compiled in (`PRODUCTION_KEY`), and `PUBLICOMPUTE_ROOM_DEV_PIN` exists for development. A private-coordinator flow must be an explicit, visible user decision to trust a new key; no silent trust-on-first-use.

**Where to start:**

- Contracts: `proto/publicompute/node/v1/{enrollment,session,chain,work}.proto` and `proto/publicompute/common/v1/common.proto`. Read `Welcome`, `Drain`, `StageAssign`, `SignedCapability` and `RoomTurn` first.
- The pin logic is `Pin::for_origin` and `Pin::for_coordinator` in `proto/rust/src/room.rs`, used from `client/src/room_chat.rs`. The agent already takes `--coordinator`, `--server-name` and `--ca` (`agent/src/main.rs`); the client takes `--api URL` (see `docs/publicompute-serve.md`).
- Fixtures to extend: `proto/testdata/control_stream.bin`, `proto/rust/tests/golden.rs`, `proto/rust/tests/room.rs`.
- Framing limits: `proto/rust/src/wire.rs`. The agent's side of the stream: `agent/src/session.rs`, `agent/src/framed.rs`, `agent/src/enroll.rs`.

### Confidential computing with GPU TEEs (`confidential-computing-gpu-tee`)

**Status:** Open · **Scope:** `proto`, `agent`, `stage` · **Difficulty:** Hard

**What to build:** hardware enclaves that keep intermediate activations (and weights) opaque even to the machine owner, once TEEs reach consumer GPUs. Today head and tail hosts see plaintext while they run a request (this is stated in `docs/publicompute-serve.md`), which limits what rooms can be trusted with. GPU confidential-computing modes currently exist on data-center parts only, so this is a research item with a concrete preparation path:

- A **protocol slot** for GPU attestation evidence next to the existing TPM evidence: a fresh nonce from the challenger, the device report, and a policy decision that maps to a trust tier.
- A **key-release rule:** secrets needed to run a stage (stage link keys, the room head key) are released only to a stage whose evidence was verified, and only for the lifetime of that stage.
- A **threat model document** saying exactly which observers each layer of the stack defends against (coordinator, other chain members, the host owner) and which it does not.
- A prototype against a data-center GPU in confidential mode, behind a feature flag, so the design is tested before consumer hardware appears.

**Where to start:**

- The TPM path is defined but has no agent implementation: `proto/publicompute/node/v1/attestation.proto` (`AttestationChallenge`, `AttestationQuote`, `AttestationResult`) and `TrustTier` in `proto/publicompute/common/v1/common.proto`. `OS_FAMILY_LINUX_IMAGE` in `hardware.proto` marks environments eligible for the attested tier. Extend these additively rather than creating a parallel mechanism.
- Where keys are consumed: `agent/src/identity.rs` (`room_signer`, the node key), `agent/src/stages.rs` (`set_identity`, `set_capability_key`, TLS files), `stage/src/tls.rs`, and `proto/rust/src/room.rs` (`HeadIdentity`, `HeadHello`: the head's one-time key and signature).
- Keep `ROOM_E2E_V1` intact. Enclaves add a protection layer; they do not replace client-to-head encryption.

---

## 7. Beyond interactive chat

### Overnight low-priority batch jobs (`overnight-batch-jobs`)

**Status:** Open · **Scope:** `client`, `stage`, `proto` · **Difficulty:** Medium

**What to build:** asynchronous jobs that fill the network's idle hours without ever taking a seat from a live chat: indexing a huge codebase, translation, open evals, dataset summarization.

```sh
publicompute batch submit jobs.jsonl --room ROOM_ID --out results.jsonl
```

Requirements: durable queue on the client with resume after a crash or reboot, idempotent retries, per-request results written as they complete, a rate that backs off when the room is busy, and full `ROOM_E2E_V1` on every request. A batch request that is in flight when an interactive one arrives must yield (be suspended and resumed later), never the other way round.

**Where to start:**

- The stage already has the mechanism: `Class { Interactive, Batch }` in `stage/src/admission.rs` with a separate batch queue, a reserve for interactive work, and suspended batches that "return to the front of the batch queue" when preempted. The head's request carries `Class { CLASS_INTERACTIVE, CLASS_BATCH }` in `proto/publicompute/stage/service/v1/service.proto`. What is missing is any client that sends `CLASS_BATCH` end to end.
- Seat class (`Seat`/`Quota`/`Borrowed` in `proto/rust/src/room.rs`) decides *who may* send; batch class decides *what yields*. Keep them separate.
- Client: reuse `client/src/serve/completion.rs` and `client/src/room_chat.rs` for the turn itself; add a `batch` subcommand in `client/src/main.rs`.
- Parking (`stage/src/parking.rs`) is what makes suspend/resume cheap; test preemption in `stage/src/admission.rs` unit tests and against `stage/src/simulator.rs`.

### Distributed multimodal generation: image, video, audio (`distributed-multimodal-generation`)

**Status:** Open · **Scope:** `stage`, `proto`, `agent`, `engine` · **Difficulty:** Hard

**What to build:** run open-weight image, video, music and speech models of 100+ GB on the same stage pipeline and the same P2P distribution. These are not autoregressive LLMs: diffusion and DiT models repeat the same stack of blocks for many denoising steps, so a pipeline split sends a latent across every hop for every step. The network cost is `steps × hops × RTT`, and that is the central question. Expect the first deliverable to be a measured design note: which model families are practical over WAN, how many steps are tolerable, and how to batch or overlap steps across requests.

Second-order problems: results are large binary objects (the room response cap is 16 MiB total), so results need chunking and a size policy; layer naming in GGUF differs by model family; the engine facade is LLM-shaped.

**Where to start:**

- Engine seam: `stage/src/engine.rs` is a facade over `stage/llama-sys`, and `stage/src/simulator.rs` is a second implementation of it. A new engine is a third implementation; `EngineKind` in `proto/publicompute/common/v1/common.proto` is where it is named.
- Boundary transport: `StateFormat`, `PrefillBlock`, `Step` in `proto/publicompute/stage/v1/stage.proto`. Diffusion needs a repeating "step" with a latent that is not tied to a token position.
- Weights: `agent/src/gguf_partial.rs` assumes LLM-style `blk.N.` layer naming when it computes layer slices; generalize the slicer behind a small trait before adding a model family.
- Response limits: `MAX_RESPONSE_TOTAL`, `MAX_RESPONSE_RECORDS` in `proto/rust/src/room.rs`.

### Cooperative distributed LoRA (`cooperative-distributed-lora`)

**Status:** Open · **Scope:** `stage`, `proto`, `engine`, `client` · **Difficulty:** Hard

**What to build:** small LoRA adapters trained by the community for the community, using the same chain of GPUs that serves inference. Long horizon. Break it into steps that are each useful alone:

1. **Serve adapters.** Each stage loads only the adapter tensors for its layer range, and the adapter is part of the verified model identity. This is inference-only and valuable by itself.
2. **Forward/backward over a chain.** A backward pass reverses the data flow: gradients travel stage to stage in the opposite direction, and activations must be kept (or recomputed) per microbatch. The current protocol has no gradient messages.
3. **Coordination.** Who holds the optimizer state, how updates are merged, how a node dropping mid-step is handled, and how to detect poisoned updates.
4. **Data.** Training data passes through the head as plaintext, so private-room training and public-dataset training are different products. Decide which comes first.

**Where to start:**

- First check the pinned engine: does the revision in `engine/BASE` include LoRA adapter loading and training support? (`engine/README.md` describes the patch workflow.) Anything missing becomes a numbered patch in `engine/patches/`.
- Adapter identity must extend `ModelRef` (`proto/publicompute/common/v1/common.proto`) and the slice manifest (`proto/rust/src/gguf_merkle.rs`), so peers can verify it.
- Prototype the training protocol on `stage/src/simulator.rs` and `stage/src/stage.rs` before any GPU work. Gradient messages belong in `proto/publicompute/stage/v1/stage.proto`, and their bounds in `stage/src/safeguards.rs`.

---

## 8. Starter tasks

Small, well-defined, good first issues. Each has an obvious test.

### Controlled downgrade (`controlled-downgrade`)

**Status:** Open · **Scope:** `client`, `tools/install` · **Difficulty:** Starter

**What to build:** `publicompute update --version X.Y.Z` (or a `downgrade` subcommand) that moves a node to an older release safely: drain first, verify the target, install, restart, and roll back if the service does not come up.

Rules: refuse a target below the coordinator's minimum agent version with a message that says so (installing it would only produce a node that cannot connect); keep the release verification the installer already does; say plainly that local state is not migrated backwards (pause file, model cache, partial-download resume files have version fields) and check that the older release can read it, or stop.

**Where to start:**

- `install.sh` already refuses downgrades unless you pass `--allow-downgrade`: see the version comparison that reads `$prefix/VERSION`. That is the mechanism; you are building a guided front end.
- `client/src/update.rs` is the model: `update()` drains the agent (`DRAIN_TIMEOUT`), waits until it stops, runs the installer, and restarts, behind a `Machine` trait so it is unit-tested with fakes (see the tests near `drains_waits_for_the_agent_to_exit_then_installs_the_new_release`). The current CLI accepts only `--yes`.
- The update-required signal comes from `check_stage_release` and `Control::require_update` in `agent/src/main.rs` and `agent/src/control.rs`; `min_agent_version` and `latest_agent_version` are in `Welcome` (`proto/publicompute/node/v1/session.proto`).
- Extend `tools/install/prova-update.sh` (loopback upgrade test) with a downgrade case.

### Corrupted GGUF on a nearly full disk (`corrupted-gguf-full-disk`)

**Status:** Open · **Scope:** `agent`, `client` · **Difficulty:** Starter

**What to build:** mid-download `ENOSPC` cleanup and truncated partial-file recovery are already handled in `agent/src/gguf_partial.rs`. The remaining gap is **already-cached** model files that turn out to be corrupt when the disk is nearly full: re-downloading needs room for a second copy while the bad file still occupies space. The correct order is: prove the cached file is unusable, remove (or quarantine) it before checking space and re-fetching, and if space is still short, report exactly which model and how many GiB to free in the status the user sees — never loop or fail silently.

**Where to start (write the failing test first; confirm what happens today):**

- `agent/src/gguf_partial.rs` already has the building blocks: `verify_recomposed_gguf` (detects corruption and truncation), `RecomposeError::InsufficientSpace`, `check_space` with `DISK_RESERVE_BYTES` (512 MiB), `SpaceChecker` (`DiskSpace` and a fake in the tests), and the `ENOSPC` / partial-cleanup path. Relevant existing tests: `verifies_report_and_detects_one_byte_corruption_and_truncation`, `sibling_reuse_and_corruption_fallback`, and the `StorageFull` cases. Model your test on them.
- Cache management: `agent/src/custom_cache.rs` and the `custom_clean` control operation (`agent/src/control.rs`), exposed as `publicompute custom clean` in `client/src/custom.rs`.
- Surfacing it: `HardwareProfile.models_free_disk_bytes` and `FREE_SEAT_REASON_DISK_TOO_SMALL` (`proto/publicompute/node/v1/`), `ContributionStatus.detail`, and `client/src/status.rs`. Keep the detail text fixed or rounded: the field is resent whenever it changes (see the comment in `session.proto`).
- **Trap:** `DiskSpace` reports infinite space off Unix (see `windows-native-client`). Do not design around that answer.

### Guided backup and restore of node identity (`identity-backup-restore`)

**Status:** Open · **Scope:** `agent`, `client`, `tools/install` · **Difficulty:** Starter

**What to build:** `publicompute identity export FILE` and `publicompute identity import FILE`, so a node keeps its identity across a reinstall or a disk swap. The node's identity is two files in the agent's data directory: `key.pem` (private key) and `identity.bin` (the enrollment result). Losing them means enrolling from scratch.

Requirements:

- The export is encrypted with a passphrase. A plain copy of a private key is a footgun; refuse to write one.
- Import refuses to run while the agent is running (the data directory is locked exclusively), validates both files before replacing anything, writes atomically, keeps owner-only permissions, and explains that an identity restored onto different hardware may be rejected by the network.
- Clear output: what was written, where, and that the backup file is the secret.

**Where to start:**

- `agent/src/identity.rs`: `load`, `save`, `forget`, `key_path`, `identity_path`, `hardware_fingerprint` (documented as a hint, easy to reproduce), and the Windows ACL helper. **Fix on the way:** `save` writes `key.pem` with mode `0600` but writes `identity.bin` with plain `std::fs::write`, non-atomically; a crash in between leaves half an identity (`load` returns `None` unless both files exist). Make both writes atomic and private; `write_atomic` in the same module family (`agent/src/stages.rs` has an example) shows the pattern.
- The files belong to the service user under `/var/lib/publicompute-agent` with `UMask=0077` (`tools/install/publicompute-agent.service`), so the client cannot read them as an ordinary user. `uninstall` in `client/src/main.rs` already shows how the client escalates with `sudo` for a privileged action; follow it, or add a control-socket operation in `agent/src/control.rs`.
- Data-dir lock: the exclusive `flock` in `agent/src/control.rs`, which is also what keeps the import safe against a running agent.
- Tests: `agent/tests/startup.rs` for agent startup behavior and the `identity.rs` unit tests for round trips.
