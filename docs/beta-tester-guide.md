# Beta Tester Guide

No account required. `publicompute-agent` generates a local Ed25519 node identity on install; every Chain uses `ROOM_E2E_V1` end-to-end encryption.

## Requirements

- **OS / CPU**: Linux `x86-64-v3` (AVX2) with `systemd`. Windows 11 supported via WSL2 — see [windows-wsl2-guide.md](windows-wsl2-guide.md) (set `%USERPROFILE%\.wslconfig` to `memory=12GB` on 16 GiB or `memory=24GB` on 32 GiB hosts, then `wsl --shutdown`).
- **GPU**: NVIDIA, `>= 8 GiB` VRAM, compute capability `7.5`, `8.6`, `8.7`, `8.9`, or `12.x`.
- **Driver**: `>= 535` (`>= 570` on Blackwell / `12.x`).
- **RAM**: `>= 16 GiB` recommended (for hybrid VRAM + RAM MoE expert offload).
- **Network**: `>= 100 Mbit/s` symmetric, `RTT <= 60 ms`.

## Install and Launch

```sh
curl -fsSL https://publicompute.com/install.sh | sh
publicompute
```

Log out and back in if added to the `publicompute-agent` group. Check status anytime with `publicompute status`.

## TUI Modes and Controls

Two modes, toggled via `[V]` or `[X] Settings` (saved in `~/.config/publicompute/tui.json` or `$XDG_CONFIG_HOME/publicompute/tui.json`):

- **Simple** (default): compact status view (`[C] Chat`, `[W] Web UI`, `[H] Home`, `[X] Settings`, `[Q] Quit`).
- **Expert**: live GPU/VRAM bar, temperature, active chats, chain ID, 30-day summary, and `[R] Room`, `[D] Models`, `[P] Pause`.

The **Home** screen opens on first idle launch and is always reachable via `[H]` or `[M]`. It shows hardware summary, automatic network/hardware warnings if below spec, and 6 options:

| Key | Action |
| --- | --- |
| `[1]` | Browse lobby (pinned `[OFFICIAL]` rooms: Mistral 5 Nano, Mistral 5 Flash, abliterated model, Qwen4-35B-A3B, plus community rooms) |
| `[2]` | Join with invite code (`PC-XXXXX-XXXX`) |
| `[3]` | Create a new chain (6-step Hugging Face GGUF wizard) |
| `[4]` | I feel lucky (auto-join an open room missing a GPU) |
| `[5]` | Downloaded models (`[FULL]`/`[SLICE]`; `[C]` complete in background, `[X]` delete, `[K]` keep) |
| `[6]` | Support / Donate (opens browser) |

Global shortcuts:
- **`[W]`** (or **`[S]`** on dashboard): toggle `publicompute serve` live in background (`http://127.0.0.1:8421/ui`).
- **`[Q]`** then **`Enter`**: quit TUI (any other key cancels). **`Ctrl+C`**: exit immediately.

## Download Policy (Slice-First)

- **`--slice`**: downloads only your assigned layer slice (fastest startup, lowest disk use, cleanup prompt on leave).
- **`--full`**: downloads your slice first to start the Chain, then fetches the rest in the background (pauses during inference) and seeds peers.

## Lobby and Rooms CLI

Hybrid VRAM + RAM expert offload (`allow_ram_offload`) is **on by default**; pass `--no-ram-offload` for pure VRAM.

```sh
# Browse lobby
publicompute custom lobby [--region R] [--model M]

# Create room
publicompute custom create <qwen4|URL> \
  [--ctx 32k|64k|100k] [--head-shard URL] [--mtp-url URL] \
  [--ram-offload|--no-ram-offload] [--listed] [--lobby-note TEXT] \
  [--locality NAME] [--max-rtt MS] [--min-vram GIB] [--slice|--full]

# Join room (shows pre-join slice/VRAM/RAM/RTT/tok/s preview first)
publicompute custom join [CODE|--code-stdin|--room-id CR_...] [--slice|--full]

# Manage room
publicompute custom
publicompute custom limits [--locality NAME] [--max-rtt MS] [--min-vram GIB] \
  [--ram-offload|--no-ram-offload] [--listed|--unlisted] [--lobby-note TEXT]
publicompute custom rotate-code
publicompute custom kick <member>
publicompute custom leave
publicompute custom delete
publicompute custom clean
```

`--mtp-url` registers an MTP sidecar source for custom Qwen4 models (not yet activated by custom rooms).

## Chat, Web UI, and API

- **CLI chat** (`[C]` in TUI): `publicompute chat` (`ROOM_E2E_V1`).
- **Local API & Browser UI** (`[W]` in TUI / `[S]` on dashboard): `publicompute serve` — serves `http://127.0.0.1:8421` (OpenAI/Anthropic APIs) and `http://127.0.0.1:8421/ui/` (browser UI). See [publicompute-serve.md](publicompute-serve.md).

## Maintenance

```sh
publicompute lucky [--slice|--full]
publicompute pause
publicompute start
publicompute update
```

## Reporting Issues

Share error text, command output, timings, or `publicompute status`. **Never share** invite codes or node identity files (`/var/lib/publicompute-agent/identity.bin`, `/var/lib/publicompute-agent/key.pem`).
