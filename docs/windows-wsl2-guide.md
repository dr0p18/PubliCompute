# PubliCompute on Windows (via WSL2)

Run the PubliCompute node agent, CLI/TUI, private encrypted rooms, and `publicompute serve` on Windows 10/11 using **WSL2 + NVIDIA CUDA-on-WSL2**.

## Prerequisites

- **Windows:** Windows 10 (version 21H2 or newer) or Windows 11 (`x86_64`, AVX2 CPU).
- **GPU:** NVIDIA GPU with `>= 8 GiB` VRAM (RTX 20-series / Turing and newer).
- **Driver:** Windows NVIDIA Game Ready or Studio driver `>= 535` (`>= 570` on RTX 50-series / Blackwell).  
  **Important:** Install the driver on **Windows only** — never install a separate Linux NVIDIA driver inside WSL2.
- **Network:** `>= 100 Mbit/s` symmetric bandwidth and `RTT <= 60 ms`.

## Automatic Setup (PowerShell)

1. Open **PowerShell** and run the WSL2 installer script from the repository (or preview first with `-DryRun`):
   ```powershell
   .\tools\install\install-windows-wsl2.ps1 -DryRun
   .\tools\install\install-windows-wsl2.ps1
   ```
   The script:
   - checks WSL2 and Windows NVIDIA driver visibility;
   - checks `%USERPROFILE%\.wslconfig` RAM tuning (and configures it when passed `-ConfigureWslMemory`);
   - ensures `Ubuntu-24.04` has `systemd=true` in `/etc/wsl.conf`;
   - runs the official Linux installer (`https://publicompute.com/install.sh`) inside WSL2;
   - adds a `publicompute.cmd` shim in `%LOCALAPPDATA%\PubliCompute` to your user `PATH`;
   - optionally registers a lightweight logon keep-alive task so WSL2 does not shut down after 30 seconds of idle time while your GPU is serving a Chain.

2. Open a **new** PowerShell window and start PubliCompute (no account or sign-in required — each node uses a local Ed25519 identity):
   ```powershell
   publicompute
   publicompute status
   ```

## Recommended `.wslconfig` RAM Tuning (16 GB & 32 GB PCs)

By default, WSL2 caps Linux RAM at **50% of Windows host RAM**. On an `8 GB VRAM + 16 GB RAM` PC, that leaves only `8 GB` of RAM inside WSL2 — starving VRAM+RAM tiering and forcing heavier disk streaming or extra nodes.

To configure the recommended limit automatically (`12GB` on 16 GB PCs, `24GB` on 32 GB PCs, `75%` of host RAM above 36 GiB):

```powershell
.\tools\install\install-windows-wsl2.ps1 -ConfigureWslMemory
```

Or add it manually to `%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
memory=12GB
```

Use `memory=24GB` on a 32 GB PC. After editing `.wslconfig`, restart WSL2 so the new limit takes effect:

```powershell
wsl --shutdown
```

## Using Coding Agents from Windows

`publicompute serve` listens on `127.0.0.1:8421` inside WSL2, and WSL2 automatically forwards `127.0.0.1` ports to Windows:

```powershell
publicompute serve
```

Then open the local browser UI or point Claude Code, Codex, or OpenCode on Windows directly to:
- Browser UI: `http://127.0.0.1:8421/ui`
- OpenAI-compatible: `http://127.0.0.1:8421/v1`
- Anthropic-compatible: `http://127.0.0.1:8421`

## Pausing for Gaming & Troubleshooting

- **Before gaming:** run `publicompute pause` (or stop WSL2 with `wsl --shutdown` when you want zero background usage).
- **GPU not visible inside WSL2:** run `wsl -d Ubuntu-24.04 -- nvidia-smi`. If it fails after waking from sleep/hibernate, update the Windows NVIDIA driver or restart WSL2 (`wsl --shutdown`).
- **Disk space for models:** WSL2 virtual disks live on your Windows drive. Make sure you have at least `40–60 GiB` free for Qwen4 or custom rooms, and clean unused room caches with `publicompute custom clean`.
