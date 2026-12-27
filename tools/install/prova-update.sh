#!/bin/sh
# Exercise `publicompute update` end to end with Podman. The container runs systemd as PID 1.
# The real client binary drives the update; only the agent and the engine are stand-ins.
# Usage: prova-update.sh [PUBLICOMPUTE_CLIENT]   (default: target/debug/publicompute)
set -eu

if [ "${1:-}" != --inside ]; then
    repo=$(cd "$(dirname "$0")/../.." && pwd)
    client=${1:-$repo/target/debug/publicompute}
    [ -f "$client" ] && [ -x "$client" ] || {
        printf 'Missing client binary: %s. Build it with cargo build -p publicompute or pass its path.\n' "$client" >&2
        exit 1
    }
    client=$(cd "$(dirname "$client")" && pwd)/$(basename "$client")
    build=$(mktemp -d)
    container=
    cleanup() {
        if [ -n "$container" ]; then podman rm -f "$container" >/dev/null 2>&1 || :; fi
        rm -rf -- "$build"
    }
    trap cleanup 0
    trap 'exit 130' HUP INT TERM
    cat > "$build/Containerfile" <<'IMAGE'
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl openssh-client procps python3 sudo systemd util-linux zstd && rm -rf /var/lib/apt/lists/*
CMD ["/lib/systemd/systemd"]
IMAGE
    podman build --tag publicompute-update-test "$build"
    container=$(podman run --detach --systemd=always --cap-add SYS_ADMIN --security-opt label=disable \
        --volume "$repo:/src:ro" --volume "$client:/client/publicompute:ro" publicompute-update-test)
    podman exec "$container" timeout 60 systemctl is-system-running --wait || :
    if ! podman exec "$container" sh /src/tools/install/prova-update.sh --inside; then
        # Capture the service journal before the container is removed so failures remain diagnosable.
        podman exec "$container" journalctl -u publicompute-agent.service --no-pager -n 60 || :
        exit 1
    fi
    exit
fi

[ "$(cat /proc/1/comm)" = systemd ]
work=$(mktemp -d)
http_pid=
cleanup() {
    if [ -n "$http_pid" ]; then kill "$http_pid" 2>/dev/null || :; fi
    rm -rf -- "$work"
}
trap cleanup 0
trap 'exit 130' HUP INT TERM
fail() { printf '%s\n' "$*" >&2; exit 1; }

# Probe credential delivery in the container. If the unit cannot read its
# credential, install a fixture-only override that uses the runtime directory.
if ! systemd-run --wait --collect -q -p LoadCredential=probe:/etc/hostname \
        /bin/sh -c 'test -s "$CREDENTIALS_DIRECTORY/probe"' 2>/dev/null; then
    echo "LoadCredential unavailable in this container: using the fixture drop-in"
    mkdir -p /etc/systemd/system/publicompute-agent.service.d
    cat > /etc/systemd/system/publicompute-agent.service.d/fixture-credential.conf <<'UNIT'
[Service]
LoadCredential=
Environment=CREDENTIALS_DIRECTORY=/run/publicompute-agent/credential
ExecStartPre=+/bin/sh -c 'install -d -m 0700 -o publicompute-agent -g publicompute-agent /run/publicompute-agent/credential && install -m 0400 -o publicompute-agent -g publicompute-agent /etc/publicompute-agent/owner-token /run/publicompute-agent/credential/owner-token'
UNIT
fi

prefix=/opt/publicompute-agent
state=/var/lib/publicompute-agent
conf=/etc/publicompute-agent
unit=publicompute-agent.service
control=$conf/fixture-control.json
drain_calls=$state/fixture-drain-calls
url=http://127.0.0.1:18774

# `publicompute update` runs the installed share/install.sh through `sudo env PUBLICOMPUTE_VERSION=...`,
# and sudo drops every other variable. A real release carries the production installer, which then
# downloads from GitHub. The fixture installer is the production one with only these five defaults
# changed: the signing key, the download address and the three test overrides. The signature check,
# the SHA-256 check, the atomic swap and the service handling stay untouched.
signing_key=$work/signer/.config/publicompute/firma/publicompute-release
mkdir -p "$(dirname "$signing_key")" "$work/http" "$work/pkg"
ssh-keygen -q -t ed25519 -N '' -f "$signing_key"
public_key=$(awk '{ print $1, $2 }' "$signing_key.pub")
printf 'processor\t: 0\nflags\t\t: ssse3 sse4_1 sse4_2 popcnt cx16 avx avx2 fma f16c bmi1 bmi2 abm movbe\n' > "$work/cpuinfo"
printf 'fixture CA\n' > "$work/ca.pem"
installer=$work/install.sh
sed -e "s|^release_pubkey=.*|release_pubkey='$public_key'|" \
    -e "s|^release_url=.*|release_url=$url|" \
    -e 's|^insecure=.*|insecure=${PUBLICOMPUTE_TEST_INSECURE:-1}|' \
    -e 's|^skip_gpu=.*|skip_gpu=${PUBLICOMPUTE_SKIP_GPU_CHECK:-1}|' \
    -e "s|^cpuinfo=.*|cpuinfo=\${PUBLICOMPUTE_TEST_CPUINFO:-$work/cpuinfo}|" \
    /src/install.sh > "$installer"
[ "$(diff /src/install.sh "$installer" | grep -c '^<')" -eq 5 ] || fail 'The fixture installer must differ from install.sh in exactly five lines.'
grep -Fxq "release_pubkey='$public_key'" "$installer"
grep -Fxq "release_url=$url" "$installer"

# The stand-in agent speaks the real control protocol. What it reports comes from a file the test
# edits, so the same program plays every release: it reports an update only while it is older
# than the release named there. A drain empties the chats one every two seconds, then exits with
# status 0 so the unit stays stopped, as the real agent does when it has left the network.
cat > "$work/agent.py" <<'PY'
#!/usr/bin/python3
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

if sys.argv[1] == "nat-check":
    print("blocked")
    sys.exit(0)
if sys.argv[1] == "coordinator-check":
    assert Path(sys.argv[sys.argv.index("--ca") + 1]).is_file()
    print("Coordinator fixture reachable")
    sys.exit(0)
if sys.argv[1] == "swap-install":
    staging, installed = map(Path, sys.argv[2:])
    if installed.exists():
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.renameat2(-100, os.fsencode(staging), -100, os.fsencode(installed), 2)
        if rc:
            raise OSError(ctypes.get_errno(), "renameat2")
    else:
        staging.rename(installed)
    sys.exit(0)

if sys.argv[1] == "--data-dir":
    _, _, data_dir, command, choice = sys.argv
    if command == "backup-preference":
        assert choice in ("contributo.json", "active-model.json")
        try:
            fd = os.open(Path(data_dir, choice), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            sys.exit(3)
        with os.fdopen(fd, "rb") as source:
            sys.stdout.buffer.write(source.read())
        sys.exit(0)
    assert command == "install-preference"
    path = Path(data_dir, "contributo.json")
    revision = json.loads(path.read_text())["revisione"] + 1 if path.exists() else 1
    id_quant = {"qwen4": ("qwen4-35b-a3b", "Q4_K"), "free": None}[choice]
    model = dict(zip(("id", "quant"), id_quant)) if id_quant else None
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"modo": "uso" if model else "libera", "modello": model, "revisione": revision}))
    tmp.replace(path)
    sys.exit(0)

parser = argparse.ArgumentParser()
for arg in ("engine", "stage-bin", "coordinator", "server-name", "ca", "data-dir", "control-socket", "owner-token-file"):
    parser.add_argument("--" + arg, required=True)
args = parser.parse_args()
package = Path(__file__).resolve().parent.parent
version = (package / "VERSION").read_text().strip()
# A release that cannot start, for the rollback test.
if (package / "FIXTURE_BROKEN").exists():
    print("fixture release cannot start", flush=True)
    sys.exit(1)

token = Path(args.owner_token_file).read_text().strip()
assert token and token not in sys.argv and token not in os.environ.values()
data = Path(args.data_dir)
if not (data / "identity.bin").exists():
    (data / "identity.bin").write_text("fixture identity " + str(os.getpid()))
    (data / "key.pem").write_text("fixture key " + str(os.getpid()))


def numbers(text):
    return tuple(int(part) for part in text.split("."))


def stop(_signum, _frame):
    print("fixture received SIGTERM", flush=True)
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
drain_started = None
drain_leases = 0


def read_control():
    # The file appears once the test has written it; the first installation runs without one.
    try:
        return json.loads(Path("/etc/publicompute-agent/fixture-control.json").read_text())
    except FileNotFoundError:
        return {}


def leases(control):
    if drain_started is None:
        return control.get("leases", 0)
    return max(0, drain_leases - int((time.monotonic() - drain_started) / 2))


def status():
    control = read_control()
    required, available = control.get("required"), control.get("available")
    blocked = required is not None and numbers(version) < numbers(required)
    newer = available is not None and numbers(version) < numbers(available)
    return {
        "version": version,
        "connected": not blocked,
        "paused": False,
        "engine": "blocked" if blocked else "parked",
        "gpu_lost": False,
        "active_leases": leases(control),
        "chain_id": control.get("chain_id"),
        "update_required": f"the coordinator requires agent version {required}" if blocked else None,
        "update_available": available if newer else None,
    }


with socket.socket(socket.AF_UNIX) as listener:
    mask = os.umask(0o117)
    listener.bind(args.control_socket)
    os.umask(mask)
    listener.listen()
    listener.settimeout(0.2)
    while True:
        # Leave one second after the chats are gone, so the client can report it.
        if drain_started is not None and time.monotonic() - drain_started >= drain_leases * 2 + 1.5:
            print("fixture drain complete", flush=True)
            sys.exit(0)
        try:
            stream, _ = listener.accept()
        except socket.timeout:
            continue
        with stream, stream.makefile("rwb") as io:
            try:
                request = json.loads(io.readline())
            except ValueError:
                continue
            if request == {"op": "status"}:
                reply = {"ok": True, "status": status()}
            elif request == {"op": "drain"}:
                if drain_started is None:
                    drain_started = time.monotonic()
                    drain_leases = read_control().get("leases", 0)
                with open(data / "fixture-drain-calls", "a") as calls:
                    calls.write("drain\n")
                reply = {"ok": True}
            else:
                reply = {"ok": False, "error": "unavailable"}
            io.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")
            io.flush()
PY

# One release: the real client, the stand-in agent and the production unit and uninstaller.
# The archive and its signed manifest go where the installer looks for release VERSION.
publish() {
    version=$1
    name=publicompute-linux-x86_64-$version
    package=$work/pkg/$name
    release=$work/http/v$version
    rm -rf -- "$package"
    mkdir -p "$package/bin" "$package/share" "$release"
    install -m 0755 /client/publicompute "$package/bin/publicompute"
    install -m 0755 "$work/agent.py" "$package/bin/publicompute-agent"
    printf '#!/bin/sh\nexit 1\n' > "$package/bin/llama-server"
    printf '#!/bin/sh\nexit 1\n' > "$package/bin/publicompute-stage"
    chmod 0755 "$package/bin/llama-server" "$package/bin/publicompute-stage"
    cp /src/tools/install/publicompute-agent.service /src/tools/install/uninstall.sh "$package/share/"
    install -m 0755 "$installer" "$package/share/install.sh"
    printf '%s\n' "$version" > "$package/VERSION"
    [ "${2:-}" != broken ] || : > "$package/FIXTURE_BROKEN"
    tar --zstd -cf "$release/$name.tar.zst" -C "$work/pkg" "$name"
    (cd "$release" && sha256sum "$name.tar.zst" > SHA256SUMS)
    HOME=$work/signer /src/tools/pacchetto/firma.sh "$release/SHA256SUMS" > /dev/null
}
publish 0.4.0
publish 0.5.0
publish 0.6.0
# A signed manifest whose archive was altered afterwards: the installer must refuse it.
printf 'tampered' >> "$work/http/v0.6.0/publicompute-linux-x86_64-0.6.0.tar.zst"
publish 0.7.0 broken

python3 -m http.server 18774 --bind 127.0.0.1 --directory "$work/http" > "$work/http.log" 2>&1 &
http_pid=$!
timeout 10 sh -c 'until curl -fsS "$1/v0.4.0/SHA256SUMS" >/dev/null 2>&1; do sleep 1; done' sh "$url"

useradd --create-home fixture
printf 'fixture ALL=(root) NOPASSWD: ALL\n' > /etc/sudoers.d/publicompute-fixture
chmod 0440 /etc/sudoers.d/publicompute-fixture

# Helpers. The member's commands run as the unprivileged user, like on a real machine.
as_member() { runuser -u fixture -- "$@"; }
set_control() { printf '%s\n' "$1" > "$control"; }
# Name the field to read from the node status that the real client prints.
node_status() {
    as_member publicompute status --json | python3 -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"
}
wait_for_agent() {
    timeout 30 sh -c 'until runuser -u fixture -- publicompute status --json >/dev/null 2>&1; do sleep 1; done' ||
        fail 'The agent does not answer on its control socket.'
}
# The release on disk, the release the running agent reports and an active unit must agree.
expect_running() {
    [ "$(cat "$prefix/VERSION")" = "$1" ] || fail "Installed release is $(cat "$prefix/VERSION"), expected $1."
    systemctl is-active --quiet "$unit" || fail "$unit is not active."
    wait_for_agent
    [ "$(node_status version)" = "$1" ] || fail "The running agent reports $(node_status version), expected $1."
    [ ! -e "$prefix.staging" ] || fail 'Installer staging directory left behind.'
}
count_journal() { journalctl -u "$unit" --no-pager | grep -cF "$1" || :; }
expect_log() { grep -Fx -- "$1" "$work/update.log" > /dev/null || { cat "$work/update.log" >&2; fail "Missing line in the update output: $1"; }; }
expect_no_log() { ! grep -F -- "$1" "$work/update.log" > /dev/null || { cat "$work/update.log" >&2; fail "Unexpected text in the update output: $1"; }; }
# The progress lines the client printed while the node emptied, one per change.
expect_progress() {
    grep -E '^(Waiting for [0-9]+ chats? to finish|Leaving the )' "$work/update.log" > "$work/progress" || :
    printf '%s\n' "$@" | cmp -s - "$work/progress" || { cat "$work/update.log" >&2; fail 'The drain progress is not the expected sequence.'; }
}
run_update() {
    rc=0
    timeout 240 runuser -u fixture -- publicompute update --yes > "$work/update.log" 2>&1 || rc=$?
}

# Release 0.4.0 as a first installation. No variable is exported: the installer must work with its own defaults,
# like the copy that sudo starts later.
env PUBLICOMPUTE_VERSION=0.4.0 PUBLICOMPUTE_LINK_CODE=fixture-code PUBLICOMPUTE_MODEL=qwen4 \
    PUBLICOMPUTE_COORDINATOR=localhost:7777 PUBLICOMPUTE_CA_FILE="$work/ca.pem" sh "$installer"
# The group of the service gives the member access to the control socket.
usermod -aG publicompute-agent fixture
set_control '{}'
expect_running 0.4.0
# The member's own data, kept through every update.
model=$state/models/retained-weights.gguf
printf 'retained weights\n' > "$model"
chown publicompute-agent:publicompute-agent "$model"
model_inode=$(stat -c %i "$model")
identity=$(cat "$state/identity.bin")
key=$(cat "$state/key.pem")
sha256sum "$state/contributo.json" "$conf/agent.conf" "$conf/ca.pem" "$conf/owner-token" > "$work/member-state"
expect_member_state() {
    sha256sum -c --quiet "$work/member-state"
    [ "$(cat "$state/identity.bin")" = "$identity" ] || fail 'identity.bin changed.'
    [ "$(cat "$state/key.pem")" = "$key" ] || fail 'key.pem changed.'
    [ "$(stat -c %i "$model")" = "$model_inode" ] || fail 'The model file was replaced.'
}

# A. Nothing newer: the node is not touched.
pid=$(systemctl show -p MainPID --value "$unit")
run_update
[ "$rc" -eq 0 ] || { cat "$work/update.log" >&2; fail "Up to date node: update exited $rc."; }
[ "$(cat "$work/update.log")" = 'Up to date: publicompute 0.4.0' ] || { cat "$work/update.log" >&2; fail 'Unexpected output on an up to date node.'; }
[ "$(systemctl show -p MainPID --value "$unit")" = "$pid" ] || fail 'The service restarted on an up to date node.'
[ ! -e "$drain_calls" ] || fail 'An up to date node was drained.'
expect_running 0.4.0
echo 'A: up to date node left alone'

# B. Newer release, two chats in progress: drain, wait for the agent to leave, install, restart.
set_control '{"available":"0.5.0","chain_id":"chain-1","leases":2}'
[ "$(node_status update_available)" = 0.5.0 ] || fail 'The agent does not report the update.'
exits=$(count_journal 'fixture drain complete')
terms=$(count_journal 'fixture received SIGTERM')
run_update
[ "$rc" -eq 0 ] || { cat "$work/update.log" >&2; journalctl -u "$unit" --no-pager -n 30 >&2; fail "Update exited $rc."; }
expect_log 'Update: 0.4.0 -> 0.5.0'
expect_progress 'Waiting for 2 chats to finish' 'Waiting for 1 chat to finish' 'Leaving the chain'
expect_log 'Preparing the Linux package.'
[ "$(wc -l < "$drain_calls")" -eq 1 ] || fail 'The agent should be drained exactly once.'
# The agent left by itself: the installer had nothing to stop.
[ "$(count_journal 'fixture drain complete')" -eq $((exits + 1)) ] || fail 'The agent did not finish its drain.'
[ "$(count_journal 'fixture received SIGTERM')" -eq "$terms" ] || fail 'The installer had to stop a running agent.'
expect_running 0.5.0
expect_member_state
[ "$(readlink /usr/local/bin/publicompute)" = "$prefix/bin/publicompute" ]
[ "$(node_status update_available)" = None ] || fail 'The updated agent still reports an update.'
echo 'B: update with chats in progress'

# C. The new release is refused: the previous one stays and the service comes back on its own.
# The first candidate has an archive that does not match its signed manifest.
set_control '{"available":"0.6.0","chain_id":"chain-1","leases":1}'
exits=$(count_journal 'fixture drain complete')
run_update
[ "$rc" -ne 0 ] || { cat "$work/update.log" >&2; fail 'An altered archive was installed.'; }
expect_log 'Update: 0.5.0 -> 0.6.0'
expect_progress 'Waiting for 1 chat to finish' 'Leaving the chain'
expect_log 'Package SHA-256 mismatch.'
expect_log "! The installer failed (exit $rc); the previous release stays installed."
expect_log 'The node is running again.'
[ "$(wc -l < "$drain_calls")" -eq 2 ] || fail 'The agent should have been drained once more.'
[ "$(count_journal 'fixture drain complete')" -eq $((exits + 1)) ] || fail 'The agent did not finish its drain.'
expect_running 0.5.0
expect_member_state
echo 'C1: altered archive refused, service restarted'

# The second candidate is genuine but its agent cannot start: the installer swaps, fails, rolls back
# and leaves the stopped service to the client.
exits=$(count_journal 'fixture drain complete')
set_control '{"available":"0.7.0","chain_id":"chain-1","leases":1}'
run_update
[ "$rc" -ne 0 ] || { cat "$work/update.log" >&2; fail 'A release whose agent fails was kept.'; }
expect_log 'Update: 0.5.0 -> 0.7.0'
expect_log 'The new service failed to start. See journalctl -u publicompute-agent.service.'
expect_log 'Restoring the previous PubliCompute installation.'
expect_log 'The node is running again.'
[ "$(count_journal 'fixture drain complete')" -eq $((exits + 1)) ] || fail 'The agent did not finish its drain.'
[ ! -e "$prefix/FIXTURE_BROKEN" ] || fail 'The broken release is still installed.'
expect_running 0.5.0
expect_member_state
echo 'C2: release that cannot start rolled back, service restarted'

# D. A blocked node has nothing to drain: the installer runs straight away and restarts the service.
# Go back to 0.4.0 first, which the coordinator now refuses.
set_control '{}'
env PUBLICOMPUTE_VERSION=0.4.0 sh "$installer" --allow-downgrade > "$work/downgrade.log" 2>&1 ||
    { cat "$work/downgrade.log" >&2; fail 'Cannot go back to 0.4.0.'; }
expect_running 0.4.0
set_control '{"required":"0.5.0"}'
[ "$(node_status engine)" = blocked ] || fail 'The agent is not blocked.'
drains=$(wc -l < "$drain_calls")
terms=$(count_journal 'fixture received SIGTERM')
run_update
[ "$rc" -eq 0 ] || { cat "$work/update.log" >&2; journalctl -u "$unit" --no-pager -n 30 >&2; fail "Blocked node: update exited $rc."; }
expect_log 'Update: 0.4.0 -> 0.5.0'
expect_no_log ' to finish'
expect_no_log 'Leaving the'
[ "$(wc -l < "$drain_calls")" -eq "$drains" ] || fail 'A blocked node must not be drained.'
# Nobody stopped the agent before the installer, so the installer did.
[ "$(count_journal 'fixture received SIGTERM')" -eq $((terms + 1)) ] || fail 'The installer should have stopped the blocked agent.'
expect_running 0.5.0
[ "$(node_status update_required)" = None ] || fail 'The updated agent is still blocked.'
expect_member_state
echo 'D: blocked node updated without a drain'

printf '%s\n' 'Update fixture passed.'
