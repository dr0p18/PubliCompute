<#
.SYNOPSIS
    Install PubliCompute on Windows via WSL2 (Ubuntu 24.04 + NVIDIA CUDA-on-WSL2).

.DESCRIPTION
    Checks Windows and NVIDIA GPU prerequisites, ensures WSL2 and Ubuntu-24.04 are
    configured with systemd enabled, runs the official Linux installer inside WSL2,
    creates a Windows command wrapper (`publicompute.cmd`) in `%LOCALAPPDATA%\PubliCompute`,
    and optionally registers a lightweight logon keep-alive task so WSL2 stays running
    while your GPU contributes to a Chain.

.PARAMETER Distro
    Target WSL2 distribution name (default: Ubuntu-24.04).

.PARAMETER InstallUrl
    Official Linux installer URL (default: https://publicompute.com/install.sh).

.PARAMETER NoKeepAlive
    Skip creating the Windows logon keep-alive scheduled task for WSL2.

.PARAMETER ConfigureWslMemory
    Automatically create or update [wsl2] memory=<N>GB in %USERPROFILE%\.wslconfig
    (12GB for 16 GB PCs, 24GB for 32 GB PCs, or 75% of host RAM above 36 GiB) so
    VRAM+RAM tiering is not starved by WSL2's default 50% RAM cap.

.PARAMETER DryRun
    Print the actions that would be performed without changing the system.
#>
[CmdletBinding()]
param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$InstallUrl = "https://publicompute.com/install.sh",
    [switch]$NoKeepAlive,
    [switch]$ConfigureWslMemory,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if ($Distro -notmatch '^[A-Za-z0-9._-]+$') {
    throw "Invalid Distro name (expected alphanumeric, dot, underscore, or hyphen): $Distro"
}
if ($InstallUrl -notmatch '^https://[^''"\s]+$') {
    throw "InstallUrl must be a valid https:// URL without quotes or whitespace (got: $InstallUrl)"
}

function Write-Step {
    param([string]$Message)
    Write-Host "[publicompute] $Message" -ForegroundColor Green
}

function Write-Warn {
    param([string]$Message)
    Write-Host "[publicompute] WARNING: $Message" -ForegroundColor Yellow
}

function Invoke-Checked {
    param([string]$File, [string[]]$Arguments)
    if ($DryRun) {
        Write-Host "[dry-run] $File $($Arguments -join ' ')"
        return
    }
    # Windows PowerShell 5.1 turns native stderr into terminating errors under
    # $ErrorActionPreference = "Stop"; check $LASTEXITCODE explicitly instead.
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $File @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        throw "Command failed with exit code ${exitCode}: $File $($Arguments -join ' ')"
    }
}

# 1. Verify Windows environment and WSL availability.
Write-Step "Checking Windows + WSL2 prerequisites..."
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw "wsl.exe was not found. Enable Windows Subsystem for Linux (Windows 10 21H2+ or Windows 11) and run 'wsl --install -d $Distro' as Administrator."
}

$nvidiaSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    Write-Warn "nvidia-smi.exe was not found on Windows PATH. Install an NVIDIA Game Ready or Studio driver (>= 535, >= 570 on RTX 50-series) with WSL2 CUDA support before enrolling a GPU."
} else {
    Write-Step "NVIDIA Windows driver detected."
}

# 2. Ensure WSL2 itself and the target distro exist.
$wslInstalled = $false
$installedDistros = @()
if (-not $DryRun) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & wsl.exe --version >$null 2>&1
        $wslInstalled = ($LASTEXITCODE -eq 0)
        if ($wslInstalled) {
            $rawList = & wsl.exe --list --quiet 2>$null
            $wslListExit = $LASTEXITCODE
        } else {
            $rawList = $null
            $wslListExit = 1
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($wslListExit -eq 0 -and $rawList) {
        $installedDistros = $rawList | ForEach-Object { ($_ -replace "`0", "").Trim() } | Where-Object { $_ -ne "" }
    }
}

if (-not $DryRun -and -not $wslInstalled) {
    Write-Step "WSL2 is not installed yet on this PC. Running 'wsl.exe --install'..."
    Invoke-Checked -File "wsl.exe" -Arguments @("--install")
    Write-Host ""
    Write-Host "Reboot Windows to finish enabling WSL2, then re-run this script."
    exit 0
}

if (-not $DryRun -and ($installedDistros -notcontains $Distro)) {
    Write-Step "Distribution '$Distro' is not installed yet. Installing via WSL2..."
    Invoke-Checked -File "wsl.exe" -Arguments @("--install", "-d", $Distro)
    Write-Host ""
    Write-Host "If Windows asked to restart to finish enabling WSL2, reboot your PC first."
    Write-Host "Then complete the first-time Ubuntu user setup and re-run this script."
    exit 0
}

# 3. Check .wslconfig RAM tuning (and optionally configure with -ConfigureWslMemory).
Write-Step "Checking WSL2 memory configuration (.wslconfig)..."
$wslConfigPath = Join-Path $env:USERPROFILE ".wslconfig"
$hostRamGiB = $null
$recommendedGb = $null
try {
    $computerSystem = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
    if ($null -ne $computerSystem -and $null -ne $computerSystem.TotalPhysicalMemory -and [double]$computerSystem.TotalPhysicalMemory -gt 0) {
        $hostRamGiB = [math]::Round(([double]$computerSystem.TotalPhysicalMemory / 1GB), 1)
    }
} catch {
    Write-Warn "Could not detect Windows physical RAM via Win32_ComputerSystem: $($_.Exception.Message)"
}

if ($null -ne $hostRamGiB) {
    if ($hostRamGiB -lt 14) {
        $recommendedGb = [math]::Max(4, [int][math]::Floor($hostRamGiB * 0.75))
    } elseif ($hostRamGiB -le 18) {
        $recommendedGb = 12
    } elseif ($hostRamGiB -le 36) {
        $recommendedGb = 24
    } else {
        $recommendedGb = [int][math]::Floor($hostRamGiB * 0.75)
    }
}

$existingWslConfig = ""
$currentMemoryGb = $null
$currentMemoryDisplay = $null
if (Test-Path -LiteralPath $wslConfigPath) {
    $rawWslConfig = Get-Content -LiteralPath $wslConfigPath -Raw -Encoding UTF8
    if ($null -ne $rawWslConfig) {
        $existingWslConfig = [string]$rawWslConfig
    }
    $inWsl2Section = $false
    foreach ($cfgLine in ($existingWslConfig -split "\r?\n")) {
        if ($cfgLine -match '^\s*\[([^\]]+)\]\s*(?:[#;].*)?$') {
            $inWsl2Section = ($Matches[1].Trim() -ieq "wsl2")
            continue
        }
        if ($inWsl2Section -and $cfgLine -match '^\s*memory\s*=\s*(\d+(?:\.\d+)?)\s*(GB|GiB|G|MB|MiB|M)\s*(?:[#;].*)?$') {
            $memNum = [double]::Parse($Matches[1], [System.Globalization.CultureInfo]::InvariantCulture)
            $memUnit = $Matches[2].ToUpperInvariant()
            if ($memUnit -eq "MB" -or $memUnit -eq "MIB" -or $memUnit -eq "M") {
                $currentMemoryGb = $memNum / 1024.0
            } else {
                $currentMemoryGb = $memNum
            }
            $currentMemoryDisplay = "$($Matches[1])$($Matches[2])"
        }
    }
}

if ($DryRun) {
    if ($null -ne $recommendedGb) {
        Write-Host "[dry-run] Check $wslConfigPath for [wsl2] memory>=${recommendedGb}GB (detected host RAM: ${hostRamGiB} GiB)"
        if ($ConfigureWslMemory) {
            Write-Host "[dry-run] Would write/update [wsl2] memory=${recommendedGb}GB in $wslConfigPath and run 'wsl.exe --shutdown'"
        }
    } else {
        Write-Host "[dry-run] Check $wslConfigPath for [wsl2] memory=<N>GB (host RAM detection unavailable)"
        if ($ConfigureWslMemory) {
            Write-Host "[dry-run] Would update [wsl2] memory=<N>GB in $wslConfigPath if host RAM were detected"
        }
    }
} elseif ($null -eq $recommendedGb) {
    Write-Warn "Skipping automatic .wslconfig memory tuning because host RAM could not be detected. WSL2 defaults to 50% of host RAM; consider adding [wsl2] memory=12GB (16 GB PC) or memory=24GB (32 GB PC) to $wslConfigPath and running 'wsl --shutdown'."
} elseif ($null -ne $currentMemoryGb -and $currentMemoryGb -ge $recommendedGb) {
    Write-Step ".wslconfig memory limit ($currentMemoryDisplay) meets recommendation (${recommendedGb}GB for ${hostRamGiB} GiB host RAM)."
} elseif ($ConfigureWslMemory) {
    $newline = if ($existingWslConfig -match "\r\n" -or $existingWslConfig -eq "") { "`r`n" } else { "`n" }
    $lines = New-Object System.Collections.Generic.List[string]
    if ($existingWslConfig -ne "") {
        $rawLines = $existingWslConfig -split "\r?\n"
        $lineCount = $rawLines.Count
        if ($lineCount -gt 0 -and $rawLines[$lineCount - 1] -eq "" -and $existingWslConfig -match "\r?\n$") {
            $lineCount = $lineCount - 1
        }
        for ($i = 0; $i -lt $lineCount; $i++) {
            $lines.Add($rawLines[$i])
        }
    }

    $wsl2HeaderIdx = -1
    $memoryLineIdx = -1
    $inWsl2Section = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($line -match '^\s*\[([^\]]+)\]\s*(?:[#;].*)?$') {
            if ($Matches[1].Trim() -ieq "wsl2") {
                $wsl2HeaderIdx = $i
                $inWsl2Section = $true
            } else {
                $inWsl2Section = $false
            }
            continue
        }
        if ($inWsl2Section -and $line -match '^\s*memory\s*=\s*(.+?)\s*(?:[#;].*)?$') {
            $memoryLineIdx = $i
        }
    }

    $targetMemLine = "memory=${recommendedGb}GB"
    if ($memoryLineIdx -ge 0) {
        $lines[$memoryLineIdx] = $targetMemLine
    } elseif ($wsl2HeaderIdx -ge 0) {
        $lines.Insert($wsl2HeaderIdx + 1, $targetMemLine)
    } else {
        if ($lines.Count -gt 0 -and $lines[$lines.Count - 1] -ne "") {
            $lines.Add("")
        }
        $lines.Add("[wsl2]")
        $lines.Add($targetMemLine)
    }

    $updatedWslConfig = ($lines -join $newline) + $newline
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($wslConfigPath, $updatedWslConfig, $utf8NoBom)
    Write-Step "Updated $wslConfigPath with [wsl2] $targetMemLine (host RAM: ${hostRamGiB} GiB)."
    Write-Step "Restarting WSL2 so the new memory limit takes effect..."
    Invoke-Checked -File "wsl.exe" -Arguments @("--shutdown")
    Start-Sleep -Seconds 2
} else {
    $defaultCapGiB = [math]::Round(($hostRamGiB * 0.5), 1)
    if ($null -ne $currentMemoryDisplay) {
        Write-Warn "Current .wslconfig memory limit ($currentMemoryDisplay) is below the recommended ${recommendedGb}GB for ${hostRamGiB} GiB host RAM, which can limit VRAM+RAM tiering."
    } else {
        Write-Warn "WSL2 defaults to 50% of Windows host RAM (~${defaultCapGiB} GiB on this PC, e.g. 8 GB on a 16 GB PC), which can starve VRAM+RAM tiering on 8 GB VRAM + 16 GB RAM PCs."
    }
    Write-Warn "Re-run with -ConfigureWslMemory, or add the following to $wslConfigPath and run 'wsl --shutdown':"
    Write-Host "  [wsl2]"
    Write-Host "  memory=${recommendedGb}GB"
}

# 4. Enable systemd inside /etc/wsl.conf if not already enabled.
Write-Step "Ensuring systemd is enabled in WSL2 ($Distro)..."
$wslConfScript = @'
set -eu
if [ ! -f /etc/wsl.conf ] || ! grep -Eq '^[[:space:]]*systemd[[:space:]]*=[[:space:]]*true' /etc/wsl.conf; then
    printf '\n[boot]\nsystemd=true\n' >> /etc/wsl.conf
    echo "NEEDS_RESTART"
else
    echo "OK"
fi
'@

if ($DryRun) {
    Write-Host "[dry-run] wsl.exe -d $Distro -u root -- sh -c '<enable systemd=true in /etc/wsl.conf>'"
} else {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $confStatus = (& wsl.exe -d $Distro -u root -- sh -c ($wslConfScript -replace "`r", "") 2>$null) | Out-String
        $confExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($confExit -ne 0) {
        throw "Failed to configure /etc/wsl.conf in '$Distro' (exit code $confExit)."
    }
    if ($confStatus -match "NEEDS_RESTART") {
        Write-Step "Restarting WSL2 distro '$Distro' so systemd becomes PID 1..."
        Invoke-Checked -File "wsl.exe" -Arguments @("--terminate", $Distro)
        Start-Sleep -Seconds 2
    }
}

# 5. Verify CUDA visibility inside WSL2.
Write-Step "Verifying NVIDIA GPU inside WSL2..."
if (-not $DryRun) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & wsl.exe -d $Distro -- nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
        $smiExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($smiExit -ne 0) {
        Write-Warn "nvidia-smi inside WSL2 failed. Update your Windows NVIDIA driver (never install a separate Linux NVIDIA driver inside WSL2)."
    }
}

# 6. Ensure minimal installer prerequisites (zstd, curl) and run the official Linux installer inside WSL2.
Write-Step "Ensuring zstd and curl are installed inside WSL2 ($Distro)..."
$prereqCmd = 'command -v zstd >/dev/null 2>&1 && command -v curl >/dev/null 2>&1 || (DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends zstd curl ca-certificates)'
Invoke-Checked -File "wsl.exe" -Arguments @("-d", $Distro, "-u", "root", "--", "sh", "-c", $prereqCmd)

Write-Step "Running official PubliCompute installer inside WSL2 ($Distro)..."
$installCmd = "curl -fsSL '$InstallUrl' -o /tmp/publicompute-install.sh && sh /tmp/publicompute-install.sh && rm -f /tmp/publicompute-install.sh"
Invoke-Checked -File "wsl.exe" -Arguments @("-d", $Distro, "--", "bash", "-lc", $installCmd)

# 7. Install a Windows PATH wrapper (%LOCALAPPDATA%\PubliCompute\publicompute.cmd).
$shimDir = Join-Path $env:LOCALAPPDATA "PubliCompute"
$shimPath = Join-Path $shimDir "publicompute.cmd"
$shimBody = "@echo off`r`nwsl.exe -d $Distro -- publicompute %*`r`n"

Write-Step "Creating Windows CLI wrapper at $shimPath..."
if ($DryRun) {
    Write-Host "[dry-run] Write $shimPath"
} else {
    New-Item -ItemType Directory -Path $shimDir -Force | Out-Null
    Set-Content -Path $shimPath -Value $shimBody -Encoding Ascii -NoNewline
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $entries = $userPath.Split(";") | Where-Object { $_ -ne "" }
    if ($entries -notcontains $shimDir) {
        $newPath = if ($userPath) { "$userPath;$shimDir" } else { $shimDir }
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Step "Added $shimDir to your user PATH (open a new terminal to use 'publicompute' directly)."
    }
}

# 8. Optional WSL2 keep-alive logon task (prevents WSL2 idle auto-shutdown while node is online).
if (-not $NoKeepAlive) {
    $taskName = "PubliCompute-WSL-KeepAlive"
    Write-Step "Registering optional logon keep-alive task '$taskName'..."
    if ($DryRun) {
        Write-Host "[dry-run] Register scheduled task $taskName (wsl.exe -d $Distro -- sh -c 'while true; do sleep 3600; done')"
    } else {
        try {
            $action = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d $Distro -- sh -c `"while true; do sleep 3600; done`""
            $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
            $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden
            Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
        } catch {
            Write-Warn "Could not register scheduled task '$taskName': $($_.Exception.Message). You can keep WSL2 open manually in a terminal window."
        }
    }
}

Write-Host ""
Write-Step "Done! Open a new PowerShell window and run publicompute to start."
Write-Host "  publicompute         # interactive setup and live status"
Write-Host "  publicompute status"
Write-Host "  publicompute serve   # http://127.0.0.1:8421/ui is forwarded automatically to Windows"
