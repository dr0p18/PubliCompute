//! E2E room HTTP operations (lobby, create, preview, join, limits, leave/delete,
//! kick, rotate-code), lucky mode, and local cache cleanup via the agent socket.

use std::{
    io::{self, IsTerminal, Write},
    time::Duration,
};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    chat::{terminal, Account, HttpError, UNAUTHORIZED},
    sock::{self, RequestError, Socket},
    status::{gib, CacheEntry, RoomLimits},
};

const LEAVE_FIRST: &str = "already in a custom room; run publicompute custom leave first";
const CLEAN_REMINDER: &str = "Run publicompute custom clean to review downloaded files.";
const ROTATE_REMINDER: &str = "Run publicompute custom rotate-code to get a new invite code.";
const DEFAULT_MAX_RTT_MS: u32 = 60;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct Model {
    pub id: String,
    kind: String,
    pub(crate) display_name: String,
    pub(crate) architecture: String,
    repo: Option<String>,
    pub(crate) quantization: String,
    pub(crate) license: String,
    pub(crate) total_bytes: u64,
}

fn contains_token_icase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let mut from = 0;
    while let Some(rel) = h[from..].find(&n) {
        let start = from + rel;
        let end = start + n.len();
        let left_ok = h[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = h[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        let step = h[start..].chars().next().map_or(1, char::len_utf8);
        from = start + step;
    }
    false
}

pub(crate) fn model_name(model: &Model) -> String {
    let base = if !model.display_name.is_empty() {
        model.display_name.as_str()
    } else {
        model.id.as_str()
    };
    let quant = model.quantization.trim();
    if !quant.is_empty() && !base.is_empty() && !contains_token_icase(base, quant) {
        format!("{base} {quant}")
    } else {
        base.to_owned()
    }
}

pub(crate) fn format_layer_range(start: u32, end: u32, sep: &str) -> String {
    if end > start {
        format!("{start}{sep}{end}")
    } else {
        format!("{start}{sep}end")
    }
}

impl Model {
    fn label(&self, account: &Account) -> String {
        if self.display_name.is_empty() || self.display_name == self.id {
            account.text(&self.id)
        } else {
            format!(
                "{} ({})",
                account.text(&self.display_name),
                account.text(&self.id)
            )
        }
    }

    fn repo(&self, account: &Account) -> String {
        self.repo
            .as_deref()
            .filter(|s| !s.is_empty())
            .map_or_else(|| "-".into(), |repo| account.text(repo))
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct Estimate {
    #[serde(default)]
    pub tok_s_one_user: f32,
    #[serde(default)]
    pub tok_s_full: f32,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct LobbyRoom {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub model: Model,
    #[serde(default)]
    pub ctx_per_slot: u32,
    #[serde(default)]
    pub locality: String,
    #[serde(default)]
    pub max_rtt_ms: u32,
    #[serde(default)]
    pub min_vram_gib: u32,
    #[serde(default)]
    pub allow_ram_offload: bool,
    #[serde(default)]
    pub listed: bool,
    #[serde(default)]
    pub lobby_note: String,
    #[serde(default)]
    pub recommended_min_vram_gib: Option<u32>,
    #[serde(default)]
    pub estimate: Option<Estimate>,
    #[serde(default)]
    pub active_chains: usize,
    #[serde(default)]
    pub regions: Vec<String>,
    #[serde(default)]
    pub queue_len: usize,
    #[serde(default)]
    pub missing_gpus: usize,
    #[serde(default)]
    pub forms_chain_now: bool,
    #[serde(default)]
    pub official: bool,
    #[serde(default)]
    pub pin_order: i32,
    #[serde(default)]
    pub created_at: Value,
}

impl LobbyRoom {
    pub(crate) fn status_label(&self) -> String {
        if self.forms_chain_now {
            "chain -1 (ready!)".into()
        } else if self.active_chains > 0 && self.queue_len > 0 {
            format!("{} active, {} queued", self.active_chains, self.queue_len)
        } else if self.active_chains > 0 {
            format!("{} active", self.active_chains)
        } else if self.queue_len > 0 {
            format!("{} queued", self.queue_len)
        } else {
            "waiting".into()
        }
    }

    pub(crate) fn missing_label(&self) -> String {
        if self.missing_gpus > 0 {
            let unit = if self.missing_gpus == 1 { "GPU" } else { "GPUs" };
            format!("{} {unit}", self.missing_gpus)
        } else {
            "open queue".into()
        }
    }

    pub(crate) fn region_label(&self) -> String {
        if !self.locality.is_empty() {
            self.locality.clone()
        } else if !self.regions.is_empty() {
            self.regions.join(",")
        } else {
            "-".into()
        }
    }

    pub(crate) fn vram_ram_label(&self) -> String {
        let vram = if self.min_vram_gib > 0 {
            format!("{} GiB", self.min_vram_gib)
        } else if let Some(rec) = self.recommended_min_vram_gib.filter(|&v| v > 0) {
            format!("~{rec} GiB")
        } else {
            "any".into()
        };
        if self.allow_ram_offload {
            format!("{vram} + RAM")
        } else {
            format!("{vram} VRAM")
        }
    }

    pub(crate) fn estimate_label(&self) -> String {
        match &self.estimate {
            Some(e) if e.tok_s_one_user > 0.0 => format!("~{:.1} tok/s", e.tok_s_one_user),
            _ => "-".into(),
        }
    }
}

/// The creator's limits as the API returns them, with the values computed from the room's model.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct Limits {
    pub locality: String,
    pub max_rtt_ms: u32,
    pub min_vram_gib: u32,
    pub allow_ram_offload: bool,
    pub listed: bool,
    pub lobby_note: String,
    pub recommended_min_vram_gib: Option<u32>,
    pub estimate: Option<Estimate>,
}

impl Limits {
    fn view(&self) -> RoomLimits {
        let estimate = self.estimate.as_ref();
        RoomLimits {
            locality: self.locality.clone(),
            max_rtt_ms: self.max_rtt_ms,
            min_vram_gib: self.min_vram_gib,
            recommended_min_vram_gib: self.recommended_min_vram_gib.unwrap_or(0),
            est_tok_s_one_user: estimate.map_or(0.0, |e| e.tok_s_one_user),
            est_tok_s_full: estimate.map_or(0.0, |e| e.tok_s_full),
        }
    }

    fn lines(&self, account: &Account) -> String {
        let view = self.view();
        format!(
            "Locality: {}\nRTT limit: {}\nMinimum VRAM: {}\nEstimate: {}",
            account.text(&view.locality_text()),
            view.rtt_text(),
            view.vram_text(),
            view.estimate_text()
        )
    }
}

#[derive(Deserialize)]
pub(crate) struct Member {
    pub owner_id: String,
    pub role: String,
    #[serde(default)]
    pub you: bool,
}

#[derive(Deserialize, Default)]
pub(crate) struct RoomChain {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub stages: usize,
    #[serde(default)]
    pub seats: usize,
    #[serde(default)]
    pub busy_seats: usize,
    #[serde(default)]
    pub in_chain: bool,
}

#[derive(Deserialize, Default)]
pub(crate) struct RoomQueueRegion {
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub queued_members: usize,
    #[serde(default)]
    pub queued_nodes: usize,
}

#[derive(Deserialize, Default)]
pub(crate) struct RoomQueue {
    #[serde(default)]
    pub total_members: usize,
    #[serde(default)]
    pub total_nodes: usize,
    #[serde(default)]
    pub regions: Vec<RoomQueueRegion>,
    #[serde(default)]
    pub your_position: usize,
    #[serde(default)]
    pub your_region: String,
    #[serde(default)]
    pub your_region_size: usize,
}

#[derive(Deserialize)]
pub(crate) struct Room {
    pub id: String,
    pub model: Model,
    pub role: String,
    pub ctx_per_slot: u32,
    pub members: Vec<Member>,
    #[serde(default)]
    pub chains: Vec<RoomChain>,
    #[serde(default)]
    pub queue: RoomQueue,
    pub code: Option<String>,
    #[serde(flatten)]
    pub limits: Limits,
}

impl Room {
    fn label(&self, account: &Account) -> String {
        format!(
            "room {} ({})",
            account.text(&self.id),
            self.model.label(account)
        )
    }

    fn creator(&self) -> bool {
        self.role == "creator"
    }
}

#[derive(Deserialize)]
pub(crate) struct Preview {
    pub room_id: Option<String>,
    pub model: Model,
    #[serde(default)]
    pub estimated_stage_bytes: Vec<u64>,
    pub ctx_per_slot: u32,
    pub member_count: usize,
    #[serde(default)]
    pub active_chains: usize,
    #[serde(default)]
    pub regions: Vec<String>,
    #[serde(default)]
    pub queue_len: usize,
    #[serde(default)]
    pub your_stage_role: String,
    #[serde(default)]
    pub your_layer_start: Option<u32>,
    #[serde(default)]
    pub your_layer_end: Option<u32>,
    #[serde(default)]
    pub your_slice_bytes: Option<u64>,
    #[serde(default)]
    pub full_model_bytes: Option<u64>,
    #[serde(default)]
    pub forms_chain_now: bool,
    #[serde(default)]
    pub missing_gpus: usize,
    #[serde(default)]
    pub personalized_estimate: Option<Estimate>,
    #[serde(default)]
    pub bandwidth_mbps: Option<f64>,
    #[serde(default)]
    pub bandwidth_ok: Option<bool>,
    #[serde(default)]
    pub your_vram_gib: Option<f64>,
    #[serde(default)]
    pub vram_ok: Option<bool>,
    #[serde(default)]
    pub vram_warning: String,
    pub responsibility: String,
    #[serde(flatten)]
    pub limits: Limits,
    /// Measured round trip from this node's card to the room; absent when it could not be measured.
    pub rtt_ms: Option<f64>,
    #[serde(default)]
    pub rtt_warning: String,
}

impl Preview {
    pub(crate) fn slice_description(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let (Some(start), Some(end)) = (self.your_layer_start, self.your_layer_end) {
            parts.push(format!("layers {start}-{end}"));
        }
        if !self.your_stage_role.is_empty() {
            parts.push(format!("({})", self.your_stage_role));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" "))
        }
    }

    pub(crate) fn effective_estimate(&self) -> Option<&Estimate> {
        self.personalized_estimate.as_ref().or(self.limits.estimate.as_ref())
    }
}

#[derive(Deserialize)]
struct Invite {
    code: String,
}

#[derive(Deserialize)]
struct Acknowledged {
    ok: bool,
}

pub(crate) fn room(account: &Account) -> Result<Option<Room>, HttpError> {
    #[derive(Deserialize)]
    struct Status {
        #[serde(deserialize_with = "Deserialize::deserialize")]
        room: Option<Room>,
    }

    account
        .request::<Status>("/v1/custom", None)
        .map(|status| status.room)
}

pub(crate) fn fetch_lobby(
    account: &Account,
    region: Option<&str>,
    model: Option<&str>,
) -> Result<Vec<LobbyRoom>, HttpError> {
    #[derive(Deserialize)]
    struct LobbyReply {
        #[serde(default)]
        rooms: Vec<LobbyRoom>,
    }

    let mut params = Vec::new();
    if let Some(r) = region.filter(|s| !s.is_empty()) {
        params.push(format!("region={}", url_encode(r)));
    }
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        params.push(format!("model={}", url_encode(m)));
    }
    let path = if params.is_empty() {
        "/v1/custom/lobby".to_owned()
    } else {
        format!("/v1/custom/lobby?{}", params.join("&"))
    };
    account.request::<LobbyReply>(&path, None).map(|r| r.rooms)
}

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn redact_code(code: Option<&str>, text: String) -> String {
    match code {
        Some(secret) if !secret.is_empty() => text.replace(secret, "[redacted]"),
        _ => text,
    }
}

fn apply_download_policy(socket: &Socket, policy: Option<&str>) -> Result<(), String> {
    let Some(policy) = policy else {
        return Ok(());
    };
    match sock::set_download_policy(socket, policy) {
        Ok(_) => Ok(()),
        // Allow room API calls to proceed when no local agent socket is running,
        // while still surfacing genuine validation or agent errors.
        Err(err) if sock::is_agent_unavailable(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

pub(crate) fn preview_join(
    account: &Account,
    code: Option<&str>,
    room_id: Option<&str>,
) -> Result<Preview, String> {
    let body = if let Some(id) = room_id {
        json!({"room_id": id})
    } else {
        json!({"code": code.unwrap_or_default()})
    };
    account
        .request("/v1/custom/join/preview", Some(body))
        .map_err(|error| redact_code(code, error_text(&error)))
}

pub(crate) fn execute_join(
    socket: &Socket,
    account: &Account,
    code: Option<&str>,
    room_id: Option<&str>,
    policy: Option<&str>,
) -> Result<Room, String> {
    apply_download_policy(socket, policy)?;
    let body = if let Some(id) = room_id {
        json!({"room_id": id})
    } else {
        json!({"code": code.unwrap_or_default()})
    };
    mutate(account, "/v1/custom/join", body, false, None)
        .map_err(|error| redact_code(code, error))
}

pub(crate) fn rotate_code_api(account: &Account) -> Result<String, String> {
    let invite: Invite = mutate(account, "/v1/custom/rotate-code", json!({}), true, None)?;
    Ok(invite.code)
}

pub(crate) fn leave_room_api(account: &Account, room: &Room, delete: bool) -> Result<(), String> {
    let path = if delete { "/v1/custom/delete" } else { "/v1/custom/leave" };
    remove_from_room(account, path, room)
}

pub(crate) fn create_room_api(
    socket: &Socket,
    account: &Account,
    body: Value,
    download_policy: Option<&str>,
) -> Result<Room, String> {
    apply_download_policy(socket, download_policy)?;
    mutate(account, "/v1/custom/rooms", body, true, None)
}

pub(crate) fn clean_inventory(socket: &Socket) -> Result<Vec<CacheEntry>, String> {
    inventory(socket)
}

pub(crate) fn clean_action(socket: &Socket, action: &str, fp: &str) -> Result<String, String> {
    clean_entry(socket, action, Some(fp))
}

pub(crate) fn error_text(error: &HttpError) -> String {
    let HttpError::Response {
        status,
        code,
        message,
    } = error
    else {
        return error.message();
    };
    match (*status, code.as_str()) {
        (409, "already_in_room") => LEAVE_FIRST.into(),
        (409, "room_changed") => {
            "your custom room changed; run publicompute custom to check the current room".into()
        }
        (404, "unknown_url" | "") => "this server does not support custom rooms".into(),
        (422, "missing_ple_shard") if message.is_empty() => "Add --head-shard <url>.".into(),
        (422, "missing_ple_shard") => format!("{message} Add --head-shard <url>."),
        (422, "invalid_mtp_sidecar") if message.is_empty() => {
            "The server rejected the MTP sidecar. Check --mtp-url.".into()
        }
        (422, "invalid_mtp_sidecar") => format!("{message} Check --mtp-url."),
        (422, "unsupported_architecture") if !message.is_empty() => message.clone(),
        _ => error.message(),
    }
}

fn current_room(account: &Account) -> Result<Room, String> {
    room(account)
        .map_err(|error| error_text(&error))?
        .ok_or_else(|| "not in a custom room".into())
}

fn check_outside_room(account: &Account) -> Result<(), String> {
    if room(account).map_err(|error| error_text(&error))?.is_some() {
        return Err(LEAVE_FIRST.into());
    }
    Ok(())
}

fn mutate<T: DeserializeOwned>(
    account: &Account,
    path: &str,
    body: Value,
    issues_code: bool,
    kicked_owner: Option<&str>,
) -> Result<T, String> {
    match account.request(path, Some(body)) {
        Ok(result) => Ok(result),
        // Re-check room state after lost/truncated replies so users see actual membership.
        Err(HttpError::Uncertain) => {
            let state = match room(account) {
                Ok(Some(room)) => {
                    if let Some(target) = kicked_owner {
                        let name = account.text(target);
                        if room.members.iter().any(|member| member.owner_id == target) {
                            format!("Member {name} is still in the room. Run publicompute custom kick again.")
                        } else {
                            format!("Member {name} was removed from the room. {ROTATE_REMINDER}")
                        }
                    } else {
                        let reminder = if issues_code && room.creator() { ROTATE_REMINDER } else { "" };
                        format!("Your account is currently in {}. {reminder}", room.label(account)).trim_end().to_owned()
                    }
                }
                Ok(None) => "Your account is currently outside a custom room.".into(),
                Err(error) => format!("Could not refresh room status. {}. Run publicompute custom to check membership.", error_text(&error)),
            };
            Err(format!("the API response was lost or incomplete. {state}"))
        }
        Err(error) => Err(error_text(&error)),
    }
}

fn remove_from_room(account: &Account, path: &str, room: &Room) -> Result<(), String> {
    let reply: Acknowledged = mutate(account, path, json!({"expected_room_id": room.id}), false, None)?;
    if !reply.ok {
        return Err("the API did not acknowledge the room change".into());
    }
    Ok(())
}

struct Options<'a> {
    api: Option<&'a str>,
    yes: bool,
    args: Vec<&'a str>,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut options = Self {
            api: None,
            yes: false,
            args: Vec::new(),
        };
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            match arg {
                "--api" if options.api.is_none() => {
                    options.api = Some(args.next().ok_or("--api needs a URL")?)
                }
                "--yes" if !options.yes => options.yes = true,
                "--api" | "--yes" => return Err("options must appear once".into()),
                // Keep the value next to its flag, so a global flag between them is not skipped over.
                "--head-shard" | "--mtp-url" => {
                    options.args.push(arg);
                    options.args.extend(args.next());
                }
                _ => options.args.push(arg),
            }
        }
        Ok(options)
    }
}

pub(crate) fn run(socket: &Socket, args: &[String]) -> Result<String, String> {
    let options = Options::parse(args)?;
    let args = options.args.as_slice();
    if let ["clean", rest @ ..] = args {
        if options.api.is_some() {
            return Err("custom clean uses the local agent socket".into());
        }
        return clean(socket, rest, options.yes);
    }
    if matches!(args, ["--help"] | ["-h"]) {
        return Ok(concat!(
            "usage: publicompute custom [--api URL]\n",
            "       publicompute custom lobby [--region R] [--model M] [--json]\n",
            "       publicompute custom create <URL> [--ctx 32k|64k|100k] [--head-shard URL]\n",
            "                                  [--mtp-url URL] [--ram-offload|--no-ram-offload] [--listed] [--lobby-note TEXT]\n",
            "                                  [--locality NAME] [--max-rtt MS] [--min-vram GIB]\n",
            "                                  [--slice|--full] [--yes]\n",
            "       publicompute custom limits [--locality NAME] [--max-rtt MS] [--min-vram GIB]\n",
            "                                  [--ram-offload|--no-ram-offload] [--listed|--unlisted] [--lobby-note TEXT]\n",
            "       publicompute custom join [CODE|--code-stdin|--room-id CR_...] [--slice|--full] [--yes]\n",
            "       publicompute custom leave|delete [--yes]\n",
            "       publicompute custom kick <member> [--yes]\n",
            "       publicompute custom rotate-code\n",
            "       publicompute custom clean [list|keep [fp]|delete [fp]] [--yes]\n",
            "\n",
            "--max-rtt sets the maximum RTT in ms (15-150; recommended: < 30 ms for best speed).\n",
            "--mtp-url registers an MTP sidecar source for a custom Qwen4 model, with or without\n",
            "--head-shard. Custom rooms do not currently activate it.",
        ).into());
    }
    let account = Account::open_with_socket(options.api, Some(socket))?;
    match args {
        [] if !options.yes => room_status(socket, &account),
        ["lobby", flags @ ..] => lobby(&account, flags),
        ["create", source, flags @ ..] => create(socket, &account, source, flags, options.yes),
        ["limits", flags @ ..] => limits(&account, flags, options.yes),
        ["join", code @ ..] => join(socket, &account, code, options.yes),
        ["leave"] | ["delete"] => leave_or_delete(&account, args[0], options.yes),
        ["kick", member] => kick(&account, member, options.yes),
        ["rotate-code"] if !options.yes => {
            let invite: Invite = mutate(&account, "/v1/custom/rotate-code", json!({}), true, None)?;
            invitation(&account, &invite.code)
        }
        _ => Err("invalid custom command; see publicompute custom --help".into()),
    }
}

fn lobby(account: &Account, flags: &[&str]) -> Result<String, String> {
    let mut region = None;
    let mut model = None;
    let mut as_json = false;
    let mut it = flags.iter().copied();
    while let Some(flag) = it.next() {
        match flag {
            "--region" if region.is_none() => region = Some(it.next().ok_or("--region needs a value")?),
            "--model" if model.is_none() => model = Some(it.next().ok_or("--model needs a value")?),
            "--json" if !as_json => as_json = true,
            _ => return Err("usage: publicompute custom lobby [--region R] [--model M] [--json]".into()),
        }
    }
    let rooms = fetch_lobby(account, region, model).map_err(|error| error_text(&error))?;
    if as_json {
        return Ok(json!({"rooms": rooms}).to_string());
    }
    if rooms.is_empty() {
        return Ok("no open rooms listed in the lobby".into());
    }
    let mut lines = vec![
        format!(
            "{:<26} {:<8} {:<18} {:<10} {:<14} {}",
            "Room / Model", "Region", "Status", "Missing", "Min VRAM / RAM", "Est. tok/s"
        ),
        "-".repeat(94),
    ];
    for r in &rooms {
        let badge = if r.official { "[OFFICIAL] " } else { "" };
        let room_model = format!("{badge}{} ({})", account.text(&r.id), account.text(&model_name(&r.model)));
        lines.push(format!(
            "{:<26} {:<8} {:<18} {:<10} {:<14} {}",
            room_model,
            account.text(&r.region_label()),
            r.status_label(),
            r.missing_label(),
            r.vram_ram_label(),
            r.estimate_label(),
        ));
        if !r.lobby_note.is_empty() {
            lines.push(format!("  note: {}", account.text(&r.lobby_note)));
        }
    }
    Ok(lines.join("\n"))
}

fn room_status(socket: &Socket, account: &Account) -> Result<String, String> {
    let Some(room) = room(account).map_err(|error| error_text(&error))? else {
        return Ok("not in a custom room\nUse publicompute custom lobby, publicompute custom create <URL>, or publicompute custom join.".into());
    };
    let chain = sock::get_status(socket)
        .ok()
        .and_then(|status| status.contribution)
        .filter(|contribution| {
            contribution.room_id.as_deref() == Some(&room.id)
                && !contribution.detail.trim().is_empty()
        })
        .map_or_else(
            || match account.models() {
                Ok(models) => models
                    .iter()
                    .find(|model| model.room_id.as_deref() == Some(&room.id))
                    .and_then(|model| model.availability.room.as_deref())
                    .map_or_else(
                        || "room model unavailable in the catalog".into(),
                        |availability| account.text(availability),
                    ),
                Err(error) => error,
            },
            |contribution| account.text(&contribution.detail),
        );
    let mut lines = vec![
        format!("Custom {}", room.label(account)),
        format!("Repository: {}", room.model.repo(account)),
        format!("Type: {}", account.text(&room.model.kind)),
        format!(
            "Quantization: {}",
            if room.model.quantization.trim().is_empty() {
                "-".into()
            } else {
                account.text(room.model.quantization.trim())
            }
        ),
        format!("License: {}", account.text(&room.model.license)),
        format!("Context per slot: {} tokens", room.ctx_per_slot),
        room.limits.lines(account),
        format!("Role: {}", account.text(&room.role)),
        format!("Chain: {chain}"),
    ];
    if !room.chains.is_empty() {
        lines.push(format!("Chains ({}):", room.chains.len()));
        for c in &room.chains {
            let region = if c.region.is_empty() {
                String::new()
            } else {
                format!(" [{}]", account.text(&c.region))
            };
            let yours = if c.in_chain { " (your stage)" } else { "" };
            lines.push(format!(
                "  {}{region}: {}, {} stages, {}/{} seats{yours}",
                account.text(&c.id),
                account.text(&c.state),
                c.stages,
                c.busy_seats,
                c.seats
            ));
        }
    }
    if room.queue.total_members > 0 {
        let plural = |n: usize, one: &str, many: &str| {
            format!("{n} {}", if n == 1 { one } else { many })
        };
        let mut summary = format!(
            "Queue: {} ({})",
            plural(room.queue.total_members, "member", "members"),
            plural(room.queue.total_nodes, "card", "cards")
        );
        if !room.queue.regions.is_empty() {
            let parts: Vec<String> = room
                .queue
                .regions
                .iter()
                .map(|r| {
                    let reg = if r.region.is_empty() {
                        "unknown".into()
                    } else {
                        account.text(&r.region)
                    };
                    format!("{reg}: {} ({})", r.queued_members, plural(r.queued_nodes, "card", "cards"))
                })
                .collect();
            summary.push_str(&format!(" — {}", parts.join(", ")));
        }
        lines.push(summary);
        if room.queue.your_position > 0 && room.queue.your_region_size > 0 {
            let region = if room.queue.your_region.is_empty() {
                String::new()
            } else {
                format!(" ({})", account.text(&room.queue.your_region))
            };
            lines.push(format!(
                "Your queue position: #{} of {}{region}",
                room.queue.your_position, room.queue.your_region_size
            ));
        }
    }
    lines.push("Members:".into());
    lines.extend(room.members.iter().map(|member| {
        format!(
            "  {} ({}){}",
            account.text(&member.owner_id),
            account.text(&member.role),
            if member.you { " (you)" } else { "" }
        )
    }));
    if room.creator() {
        lines.push(ROTATE_REMINDER.into());
    }
    Ok(lines.join("\n"))
}

/// Limit flags shared by `custom create` and `custom limits`; unset ones keep the room's value or the default.
#[derive(Default)]
struct LimitFlags {
    locality: Option<String>,
    max_rtt: Option<u32>,
    min_vram: Option<u32>,
    ram_offload: Option<bool>,
    listed: Option<bool>,
    lobby_note: Option<String>,
}

impl LimitFlags {
    fn is_empty(&self) -> bool {
        self.locality.is_none()
            && self.max_rtt.is_none()
            && self.min_vram.is_none()
            && self.ram_offload.is_none()
            && self.listed.is_none()
            && self.lobby_note.is_none()
    }

    /// Takes `flag` and its value if it is a limit flag; false if it is some other flag.
    fn take<'a>(&mut self, flag: &str, flags: &mut impl Iterator<Item = &'a str>) -> Result<bool, String> {
        match flag {
            "--locality" if self.locality.is_none() => {
                self.locality = Some(valid_locality(flags.next().ok_or("--locality needs a name")?)?)
            }
            "--max-rtt" if self.max_rtt.is_none() => {
                self.max_rtt = Some(number("--max-rtt", flags.next(), 15, 150)?)
            }
            "--min-vram" if self.min_vram.is_none() => {
                self.min_vram = Some(number("--min-vram", flags.next(), 0, 256)?)
            }
            "--ram-offload" if self.ram_offload.is_none() => self.ram_offload = Some(true),
            "--no-ram-offload" if self.ram_offload.is_none() => self.ram_offload = Some(false),
            "--listed" if self.listed.is_none() => self.listed = Some(true),
            "--unlisted" if self.listed.is_none() => self.listed = Some(false),
            "--lobby-note" if self.lobby_note.is_none() => {
                let note = flags.next().ok_or("--lobby-note needs text")?;
                if note.chars().count() > 80 {
                    return Err("--lobby-note must be at most 80 characters".into());
                }
                self.lobby_note = Some(note.to_owned());
            }
            "--locality" | "--max-rtt" | "--min-vram" | "--ram-offload" | "--no-ram-offload"
            | "--listed" | "--unlisted" | "--lobby-note" => {
                return Err(format!("{flag} must appear once"));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn put(&self, body: &mut Value) {
        if let Some(locality) = &self.locality {
            body["locality"] = json!(locality);
        }
        if let Some(rtt) = self.max_rtt {
            body["max_rtt_ms"] = json!(rtt);
        }
        if let Some(vram) = self.min_vram {
            body["min_vram_gib"] = json!(vram);
        }
        if let Some(ram_offload) = self.ram_offload {
            body["allow_ram_offload"] = json!(ram_offload);
        }
        if let Some(listed) = self.listed {
            body["listed"] = json!(listed);
        }
        if let Some(note) = &self.lobby_note {
            body["lobby_note"] = json!(note);
        }
    }

    /// Asks for each limit on a terminal. Enter keeps `current`; `recommended` is only shown.
    fn ask(current: &Limits) -> Result<Self, String> {
        let rtt = if current.max_rtt_ms == 0 { DEFAULT_MAX_RTT_MS } else { current.max_rtt_ms };
        let locality = choice(&format!(
            "Locality label, up to 16 letters, digits or dashes (optional) [{}]: ",
            if current.locality.is_empty() { "none" } else { &current.locality }
        ))?;
        let locality = if locality.is_empty() { None } else { Some(valid_locality(&locality)?) };
        let max_rtt = ask_number(
            &format!("Maximum RTT between cards, 15-150 ms (recommended: < 30 ms for best speed) [{rtt}]: "),
            rtt,
            15,
            150,
        )?;
        let hint = current
            .recommended_min_vram_gib
            .map_or(String::new(), |rec| format!(", recommended {rec}"));
        let min_vram = ask_number(
            &format!("Minimum total VRAM per member, 0-256 GiB [{}{hint}]: ", current.min_vram_gib),
            current.min_vram_gib,
            0,
            256,
        )?;
        Ok(Self {
            locality,
            max_rtt: Some(max_rtt),
            min_vram: Some(min_vram),
            ram_offload: None,
            listed: None,
            lobby_note: None,
        })
    }
}

fn number(flag: &str, value: Option<&str>, min: u32, max: u32) -> Result<u32, String> {
    value
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| (min..=max).contains(v))
        .ok_or_else(|| format!("{flag} must be a number from {min} to {max}"))
}

/// A blank or flag-like value means the URL was forgotten, so it is never sent to the server.
fn url_value<'a>(flag: &str, value: Option<&'a str>) -> Result<&'a str, String> {
    value
        .filter(|url| !url.trim().is_empty() && !url.trim_start().starts_with('-'))
        .ok_or_else(|| format!("{flag} needs a URL"))
}

fn ask_number(prompt: &str, default: u32, min: u32, max: u32) -> Result<u32, String> {
    match choice(prompt)?.as_str() {
        "" => Ok(default),
        answer => number("the answer", Some(answer), min, max),
    }
}

fn valid_locality(name: &str) -> Result<String, String> {
    let name = name.trim();
    if name.len() > 16 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return Err("the locality is at most 16 letters, digits or dashes".into());
    }
    Ok(name.to_ascii_uppercase())
}

fn create(
    socket: &Socket,
    account: &Account,
    source: &str,
    flags: &[&str],
    yes: bool,
) -> Result<String, String> {
    if source.starts_with('-') {
        return Err(
            "put the model URL right after create; see publicompute custom --help".into(),
        );
    }
    let mut context = None;
    let mut head_shard = None;
    let mut mtp_url = None;
    let mut download_policy: Option<&str> = None;
    let mut limit_flags = LimitFlags::default();
    let mut flags = flags.iter().copied();
    while let Some(flag) = flags.next() {
        if limit_flags.take(flag, &mut flags)? {
            continue;
        }
        match flag {
            "--ctx" if context.is_none() => {
                context = Some(match flags.next() {
                    Some("32k") => 32768,
                    Some("64k") => 65536,
                    Some("100k") => 102400,
                    _ => return Err("--ctx must be 32k, 64k, or 100k".into()),
                })
            }
            "--head-shard" if head_shard.is_none() => {
                head_shard = Some(url_value(flag, flags.next())?)
            }
            "--mtp-url" if mtp_url.is_none() => mtp_url = Some(url_value(flag, flags.next())?),
            "--slice" if download_policy.is_none() => download_policy = Some("slice"),
            "--full" if download_policy.is_none() => download_policy = Some("full"),
            "--slice" | "--full" => return Err("pass at most one of --slice or --full".into()),
            "--head-shard" | "--mtp-url" => return Err(format!("{flag} must appear once")),
            _ => return Err("invalid create option; see publicompute custom --help".into()),
        }
    }
    check_outside_room(account)?;
    let mut body = json!({"url": source});
    if let Some(context) = context {
        body["ctx_per_slot"] = json!(context);
    }
    if let Some(shard) = head_shard {
        body["head_shard_url"] = json!(shard);
    }
    if let Some(url) = mtp_url {
        body["mtp_shard_url"] = json!(url);
    }
    limit_flags.put(&mut body);
    let mut room: Room = create_room_api(socket, account, body, download_policy)?;
    let code = invitation(account, room.code.as_deref().unwrap_or_default())?;
    // The recommended value depends on the model, so the questions come after the room exists.
    let mut note = String::new();
    if limit_flags.is_empty() && !yes && io::stdin().is_terminal() {
        match LimitFlags::ask(&room.limits).and_then(|answers| {
            let mut body = json!({"expected_room_id": room.id});
            answers.put(&mut body);
            mutate::<Room>(account, "/v1/custom/limits", body, false, None)
        }) {
            Ok(updated) => room.limits = updated.limits,
            Err(error) => note = format!("\nLimits not changed: {error}\nRun publicompute custom limits to set them."),
        }
    }
    let sidecar = if mtp_url.is_some() {
        "\nMTP sidecar: source registered. Custom rooms do not currently activate it."
    } else {
        ""
    };
    Ok(format!(
        "Created {}\nArchitecture: {}\nLicense: {}\nSize: {}\n{}{sidecar}\n{code}{note}",
        room.label(account),
        account.text(&room.model.architecture),
        account.text(&room.model.license),
        size(room.model.total_bytes),
        room.limits.lines(account),
    ))
}

fn limits(account: &Account, flags: &[&str], yes: bool) -> Result<String, String> {
    let mut given = LimitFlags::default();
    let mut flags = flags.iter().copied();
    while let Some(flag) = flags.next() {
        if !given.take(flag, &mut flags)? {
            return Err("invalid limits option; see publicompute custom --help".into());
        }
    }
    let room = current_room(account)?;
    if !room.creator() {
        return Err("only the room creator can change its limits".into());
    }
    if given.is_empty() {
        if yes || !io::stdin().is_terminal() {
            return Err("pass --locality, --max-rtt or --min-vram".into());
        }
        crate::write_stdout_line(&room.limits.lines(account))?;
        given = LimitFlags::ask(&room.limits)?;
    }
    let mut body = json!({"expected_room_id": room.id});
    given.put(&mut body);
    let updated: Room = mutate(account, "/v1/custom/limits", body, false, None)?;
    Ok(format!("Updated limits of {}\n{}", updated.label(account), updated.limits.lines(account)))
}

// Validate PC-XXXXX-XXXX format before displaying a single-use invite code.
fn invitation(account: &Account, code: &str) -> Result<String, String> {
    if !code.starts_with("PC-")
        || code.len() != 12
        || code.as_bytes()[7] != b'-'
        || !code
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 2 || i == 7 || b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return Err(format!(
            "the API did not return a valid invite code. {ROTATE_REMINDER}"
        ));
    }
    Ok(format!(
        "Invite code (shown only once): {}",
        account.text(code)
    ))
}

fn size(bytes: u64) -> String {
    format!("{:.1} GiB ({bytes} bytes)", gib(bytes))
}

fn join(socket: &Socket, account: &Account, args: &[&str], yes: bool) -> Result<String, String> {
    check_outside_room(account)?;
    let mut code_stdin = false;
    let mut room_id: Option<&str> = None;
    let mut raw_code: Option<&str> = None;
    let mut download_policy: Option<&str> = None;
    let mut it = args.iter().copied();
    while let Some(arg) = it.next() {
        match arg {
            "--code-stdin" if !code_stdin => code_stdin = true,
            "--room-id" if room_id.is_none() => {
                let id = it.next().ok_or("--room-id needs a room ID")?;
                if id.is_empty() || id.starts_with('-') {
                    return Err("--room-id needs a room ID".into());
                }
                room_id = Some(id);
            }
            "--slice" if download_policy.is_none() => download_policy = Some("slice"),
            "--full" if download_policy.is_none() => download_policy = Some("full"),
            "--slice" | "--full" => return Err("pass at most one of --slice or --full".into()),
            flag if flag.starts_with("--") => {
                return Err("join takes one invite code, --code-stdin, or --room-id <ID>".into())
            }
            value if raw_code.is_none() => raw_code = Some(value),
            _ => return Err("join takes one invite code, --code-stdin, or --room-id <ID>".into()),
        }
    }
    if room_id.is_some() && (code_stdin || raw_code.is_some()) {
        return Err("pass either an invite code or --room-id, not both".into());
    }
    let owned_code = if room_id.is_some() {
        None
    } else if let Some(code) = raw_code {
        eprintln!("A code passed as an argument may appear in shell history. Use the prompt or --code-stdin to keep it private.");
        Some(code.to_owned())
    } else if code_stdin && !io::stdin().is_terminal() {
        let mut line = String::new();
        io::stdin()
            .read_line(&mut line)
            .map_err(|_| "cannot read the invite code from stdin")?;
        Some(line)
    } else if io::stdin().is_terminal() {
        Some(terminal::secret("Invite code: ")?)
    } else {
        return Err("pass the invite code with --code-stdin, as an argument, or use --room-id".into());
    };
    let code = owned_code.as_deref().map(str::trim);
    if room_id.is_none() && code.is_none_or(str::is_empty) {
        return Err("an invite code is required".into());
    }
    let preview = preview_join(account, code, room_id)?;
    let label = preview.model.label(account);
    let room = preview.room_id.as_deref().or(room_id).map_or_else(
        || format!("room for {label}"),
        |id| format!("room {} ({label})", account.text(id)),
    );
    let mem_mode = if preview.limits.allow_ram_offload {
        "VRAM + RAM offload"
    } else {
        "pure VRAM"
    };
    crate::write_stdout_line(&format!(
        "Join {room}\nRepository: {}\nArchitecture: {}\nLicense: {}\nContext per slot: {} tokens\nMemory mode: {mem_mode}\nMembers: {}\n{}",
        preview.model.repo(account),
        account.text(&preview.model.architecture),
        account.text(&preview.model.license),
        preview.ctx_per_slot,
        preview.member_count,
        account.text(&preview.responsibility)
    ))?;
    crate::write_stdout_line(&preview.limits.lines(account))?;
    if preview.limits.listed && !preview.limits.lobby_note.is_empty() {
        crate::write_stdout_line(&format!("Lobby note: {}", account.text(&preview.limits.lobby_note)))?;
    }
    if preview.forms_chain_now {
        crate::write_stdout_line("Room status: joining now forms a chain!")?;
    } else if preview.missing_gpus > 0 {
        let unit = if preview.missing_gpus == 1 { "GPU" } else { "GPUs" };
        crate::write_stdout_line(&format!("Room status: missing {} {unit} to form a chain", preview.missing_gpus))?;
    }
    if preview.active_chains > 0 || preview.queue_len > 0 || !preview.regions.is_empty() {
        let regions = if preview.regions.is_empty() {
            String::new()
        } else {
            let names: Vec<String> = preview.regions.iter().map(|r| account.text(r)).collect();
            format!(" ({})", names.join(", "))
        };
        crate::write_stdout_line(&format!("Active chains: {}{regions}", preview.active_chains))?;
        crate::write_stdout_line(&format!("Queued members: {}", preview.queue_len))?;
    }
    if let Some(est) = &preview.personalized_estimate {
        if est.tok_s_one_user > 0.0 {
            crate::write_stdout_line(&format!(
                "Personalized estimate: ~{}",
                crate::status::format_estimate(est.tok_s_one_user, est.tok_s_full)
            ))?;
        }
    }
    if let Some(vram) = preview.your_vram_gib {
        let note = if preview.vram_ok == Some(true) && preview.limits.min_vram_gib > 0 {
            " (meets minimum)"
        } else {
            ""
        };
        crate::write_stdout_line(&format!("Your GPU memory: {vram:.0} GiB{note}"))?;
    }
    if !preview.vram_warning.is_empty() {
        crate::write_stdout_line(&format!("VRAM warning: {}", account.text(&preview.vram_warning)))?;
    }
    match preview.rtt_ms {
        Some(ms) => crate::write_stdout_line(&format!("RTT to room: {ms:.0} ms (limit {} ms)", preview.limits.max_rtt_ms))?,
        None if !preview.rtt_warning.is_empty() => {
            crate::write_stdout_line(&format!("RTT to room: not measured. {}", account.text(&preview.rtt_warning)))?
        }
        None => crate::write_stdout_line("RTT to room: not measured")?,
    }
    if let Some(mbps) = preview.bandwidth_mbps {
        let status = match preview.bandwidth_ok {
            Some(true) => " (ok)",
            Some(false) => " (below 100 Mbit/s standard)",
            None => "",
        };
        crate::write_stdout_line(&format!("Bandwidth: {mbps:.1} Mbit/s{status}"))?;
    }
    if let Some(slice_desc) = preview.slice_description() {
        crate::write_stdout_line(&format!("Your estimated slice: {}", account.text(&slice_desc)))?;
    }
    if let (Some(slice_b), Some(full_b)) = (preview.your_slice_bytes, preview.full_model_bytes) {
        crate::write_stdout_line(&format!("Download size: ~{} slice vs ~{} full model", size(slice_b), size(full_b)))?;
    } else {
        let stages: Vec<_> = preview
            .estimated_stage_bytes
            .iter()
            .map(|&bytes| size(bytes))
            .collect();
        crate::write_stdout_line(&format!(
            "Estimated stage sizes for one possible split of the Hugging Face model: {}",
            stages.join(", ")
        ))?;
    }
    if download_policy.is_none() && !yes && io::stdin().is_terminal() {
        let answer = choice("Download policy: [S] Only my slice / [F] Full model (slice-first + background) [S]: ")?;
        download_policy = match answer.as_str() {
            "f" | "full" => Some("full"),
            "" | "s" | "slice" => Some("slice"),
            _ => return Err("cancelled".into()),
        };
    }
    confirm_account(account, &format!("Join {room}"), yes)?;
    let joined = execute_join(socket, account, code, room_id, download_policy)?;
    Ok(format!("Joined {}", joined.label(account)))
}

fn leave_or_delete(account: &Account, action: &str, yes: bool) -> Result<String, String> {
    let room = current_room(account)?;
    let label = room.label(account);
    let deletes = action == "delete" || room.creator();
    if action == "delete" && !room.creator() {
        return Err("only the room creator can delete the room".into());
    }
    let description = if deletes {
        format!("Permanently delete {label} for all members")
    } else {
        format!("Leave {label}")
    };
    confirm_account(account, &description, yes)?;
    let path = if action == "delete" {
        "/v1/custom/delete"
    } else {
        "/v1/custom/leave"
    };
    remove_from_room(account, path, &room)?;
    let verb = if deletes { "Deleted" } else { "Left" };
    Ok(format!("{verb} {label}. {CLEAN_REMINDER}"))
}

fn kick(account: &Account, name: &str, yes: bool) -> Result<String, String> {
    let room = current_room(account)?;
    if !room.creator() {
        return Err("only the room creator can remove a member".into());
    }
    let member = if let Some(member) = room.members.iter().find(|member| member.owner_id == name) {
        member
    } else {
        let mut matches = room
            .members
            .iter()
            .filter(|member| !name.is_empty() && member.owner_id.starts_with(name));
        let member = matches.next().ok_or("room member not found")?;
        if matches.next().is_some() {
            return Err("member prefix is ambiguous; use the full member ID".into());
        }
        member
    };
    if member.role == "creator" {
        return Err("the room creator cannot be kicked".into());
    }
    let target = account.text(&member.owner_id);
    confirm_account(
        account,
        &format!(
            "Remove {target} from {} and replace its invite code",
            room.label(account)
        ),
        yes,
    )?;
    let invite: Invite = mutate(
        account,
        "/v1/custom/kick",
        json!({"owner_id": member.owner_id}),
        true,
        Some(&member.owner_id),
    )?;
    Ok(format!(
        "Removed {target}\n{}",
        invitation(account, &invite.code)?
    ))
}

fn confirm_account(account: &Account, action: &str, yes: bool) -> Result<(), String> {
    if yes {
        eprintln!("{action}.");
        return Ok(());
    }
    require_terminal()?;
    confirm(&format!("{action} as {}", account.account_label()?))
}

fn require_terminal() -> Result<(), String> {
    if io::stdin().is_terminal() {
        Ok(())
    } else {
        Err("confirmation requires a terminal, pass --yes to confirm".into())
    }
}

fn confirm(action: &str) -> Result<(), String> {
    if matches!(choice(&format!("{action}? [y/N] "))?.as_str(), "y" | "yes") {
        Ok(())
    } else {
        Err("cancelled".into())
    }
}

fn choice(prompt: &str) -> Result<String, String> {
    require_terminal()?;
    eprint!("{prompt}");
    io::stderr()
        .flush()
        .map_err(|_| "cannot write confirmation prompt")?;
    let mut answer = String::new();
    io::stdin()
        .read_line(&mut answer)
        .map_err(|_| "cannot read confirmation")?;
    Ok(answer.trim().to_ascii_lowercase())
}

pub(crate) fn lucky(socket: &Socket, args: &[String]) -> Result<String, String> {
    let options = Options::parse(args)?;
    let mut args = options.args.iter().copied();
    let mut download_policy: Option<&str> = None;
    while let Some(arg) = args.next() {
        match arg {
            "--slice" if download_policy.is_none() => download_policy = Some("slice"),
            "--full" if download_policy.is_none() => download_policy = Some("full"),
            "--slice" | "--full" => return Err("pass at most one of --slice or --full".into()),
            _ => return Err("lucky accepts --slice, --full, --yes and --api <URL>".into()),
        }
    }
    let status = sock::get_status(socket)?;
    let local_room = status.contribution.as_ref().and_then(|c| c.room_id.as_deref());
    let account = if local_room.is_some() {
        Account::optional_with_socket(options.api, Some(socket))?
    } else {
        None
    };
    let current = match &account {
        Some(account) => match room(account) {
            Ok(room) => room,
            Err(error) if error.unauthorized() => return Err(UNAUTHORIZED.into()),
            Err(error) => return Err(error_text(&error)),
        },
        None if local_room.is_some() => return Err(UNAUTHORIZED.into()),
        None => None,
    };
    // Abort if local agent and coordinator disagree on room membership.
    if local_room != current.as_ref().map(|room| room.id.as_str()) {
        return Err("the agent and node report different room membership. Run publicompute custom to check.".into());
    }
    if let Some((account, room)) = account.as_ref().zip(current.as_ref()) {
        if let Some(message) = status.update_message() {
            return Err(message);
        }
        let departure = if room.creator() { "permanently delete" } else { "leave" };
        let consequences = if room.creator() { " for all members" } else { "" };
        confirm_account(
            account,
            &format!(
                "Set the agent to I feel lucky mode and {departure} {}{consequences}",
                room.label(account)
            ),
            options.yes,
        )?;
        remove_from_room(account, "/v1/custom/leave", room)?;
        let verb = if room.creator() { "Deleted" } else { "Left" };
        let label = room.label(account);
        let reply = sock::set_lucky(socket, download_policy).map_err(|error| {
            let retry = match download_policy {
                Some(policy) => format!("publicompute lucky --{policy}"),
                None => "publicompute lucky".into(),
            };
            format!(
                "{verb} {label}, but could not update the agent preference: {}. Run {retry} to retry.",
                account.text(&error),
            )
        })?;
        let text = match reply["revision"].as_u64() {
            Some(revision) => format!("I feel lucky: set (preference revision {revision})"),
            None => "I feel lucky: set".into(),
        };
        return Ok(format!("{text}\n{verb} {label}. {CLEAN_REMINDER}"));
    }
    let _ = sock::set_lucky(socket, download_policy)?;
    Ok("I feel lucky: set".into())
}

fn inventory(socket: &Socket) -> Result<Vec<CacheEntry>, String> {
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "list"}),
        sock::REQUEST_TIMEOUT,
    )
    .map_err(|error| error.to_string())?;
    serde_json::from_value(reply["entries"].clone())
        .map_err(|_| "invalid inventory from the agent".into())
}

fn cache_line(entry: &CacheEntry, full: bool) -> String {
    let fp = if full {
        &entry.model_fp
    } else {
        entry.model_fp.get(..16).unwrap_or(&entry.model_fp)
    };
    let name = if entry.repo.is_empty() {
        &entry.model_id
    } else {
        &entry.repo
    };
    let state = if entry.active {
        "in use"
    } else if entry.recorded && entry.status == "kept" {
        "kept"
    } else {
        "pending"
    };
    format!(
        "{}  {}  layers {}  {:.1} GiB  {state}  room {}",
        terminal::single_line(fp),
        terminal::single_line(name),
        format_layer_range(entry.layer_start, entry.layer_end, "–"),
        gib(entry.bytes),
        terminal::single_line(&entry.room_id)
    )
}

fn warn_redownload(entry: &CacheEntry, room_id: Option<&str>) {
    if room_id == Some(entry.room_id.as_str()) {
        eprintln!(
            "Files for current room {} will be downloaded again if the room needs this stage.",
            terminal::single_line(&entry.room_id)
        );
    }
}

fn clean(socket: &Socket, args: &[&str], yes: bool) -> Result<String, String> {
    let local_account = format!("local account UID {}", rustix::process::geteuid().as_raw());
    match args {
        ["list"] => list_cache(socket),
        [] if !io::stdin().is_terminal() => list_cache(socket),
        [] => {
            let status = sock::get_status(socket)?;
            let current = status
                .contribution
                .as_ref()
                .and_then(|c| c.room_id.as_deref());
            for entry in &status.pending_custom_cleanup {
                validate_fingerprint(&entry.model_fp, true)?;
                crate::write_stdout_line(&cache_line(entry, true))?;
                warn_redownload(entry, current);
                let action = choice(&format!(
                    "Files for room {} on {local_account}: [d]elete / [k]eep / [s]kip ",
                    terminal::single_line(&entry.room_id)
                ))?;
                match action.as_str() {
                    "d" | "delete" => {
                        crate::write_stdout_line(&clean_entry(socket, "delete", Some(&entry.model_fp))?)?
                    }
                    "k" | "keep" => {
                        crate::write_stdout_line(&clean_entry(socket, "keep", Some(&entry.model_fp))?)?
                    }
                    _ => {}
                }
            }
            if status.pending_custom_cleanup.is_empty() {
                return Ok("no custom files awaiting cleanup".into());
            }
            Ok(String::new())
        }
        ["keep", rest @ ..] if rest.len() <= 1 => {
            let fp = rest.first().copied();
            if let Some(fp) = fp {
                validate_fingerprint(fp, false)?;
            }
            clean_entry(socket, "keep", fp)
        }
        ["delete", rest @ ..] if rest.len() <= 1 => {
            let fp = rest.first().copied();
            if let Some(fp) = fp {
                validate_fingerprint(fp, false)?;
            }
            let entries = inventory(socket)?;
            let targets: Vec<_> = match fp {
                Some(fp) => {
                    let prefix = fp.to_ascii_lowercase();
                    let mut matches = entries
                        .iter()
                        .filter(|entry| entry.model_fp.starts_with(&prefix));
                    let target = matches
                        .next()
                        .ok_or("not_found: custom model cache entry not found")?;
                    if matches.next().is_some() {
                        return Err(
                            "bad_request: custom model fingerprint prefix is ambiguous".into()
                        );
                    }
                    vec![target]
                }
                None => entries
                    .iter()
                    .filter(|entry| entry.recorded && !entry.active)
                    .collect(),
            };
            if targets.is_empty() {
                return Ok("no custom files available to delete".into());
            }
            let status = sock::get_status(socket)?;
            let current = status
                .contribution
                .and_then(|contribution| contribution.room_id);
            let mut total = 0u64;
            for entry in &targets {
                validate_fingerprint(&entry.model_fp, true)?;
                total = total.saturating_add(entry.bytes);
                crate::write_stdout_line(&cache_line(entry, true))?;
                warn_redownload(entry, current.as_deref());
            }
            let action = format!(
                "Delete the listed room files ({:.1} GiB total) on {local_account}",
                gib(total)
            );
            if yes {
                eprintln!("{action}.");
            } else {
                confirm(&action)?;
            }
            let mut errors = Vec::new();
            for entry in targets {
                match delete_entry(socket, &entry.model_fp) {
                    Ok(message) => crate::write_stdout_line(&message)?,
                    Err(error @ RequestError::Refused { .. }) => {
                        errors.push(format!("{}: {error}", entry.model_fp));
                    }
                    Err(error) => {
                        errors.push(uncertain_delete(&entry.model_fp, &error));
                        return Err(errors.join("\n"));
                    }
                }
            }
            if errors.is_empty() {
                Ok(String::new())
            } else {
                Err(errors.join("\n"))
            }
        }
        _ => Err("usage: publicompute custom clean [list|keep [fp]|delete [fp]] [--yes]".into()),
    }
}

fn list_cache(socket: &Socket) -> Result<String, String> {
    let entries = inventory(socket)?;
    if entries.is_empty() {
        return Ok("no downloaded custom files".into());
    }
    Ok(entries
        .iter()
        .map(|entry| cache_line(entry, false))
        .collect::<Vec<_>>()
        .join("\n"))
}

fn validate_fingerprint(fp: &str, full: bool) -> Result<(), String> {
    if (fp.len() == 64 || (!full && fp.len() == 16)) && fp.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err("bad_request: expected a 64-digit fingerprint or a 16-digit hex prefix".into())
    }
}

fn clean_entry(socket: &Socket, action: &str, fp: Option<&str>) -> Result<String, String> {
    if action == "delete" {
        let fp = fp.ok_or("a full fingerprint is required to delete custom files")?;
        return delete_entry(socket, fp).map_err(|error| match error {
            RequestError::Refused { .. } => error.to_string(),
            _ => uncertain_delete(fp, &error),
        });
    }
    if action == "complete" {
        let fp = fp.ok_or("a full fingerprint is required to complete a model")?;
        let reply = sock::request_within(
            socket,
            &json!({"op": "custom_clean", "action": "complete", "model_fp": fp}),
            sock::REQUEST_TIMEOUT,
        )
        .map_err(|error| error.to_string())?;
        return Ok(reply["text"]
            .as_str()
            .unwrap_or("Full model download queued.")
            .to_owned());
    }
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "keep", "model_fp": fp}),
        sock::REQUEST_TIMEOUT,
    )
    .map_err(|error| error.to_string())?;
    Ok(format!(
        "Kept {} cache entries.",
        reply["kept"].as_array().map_or(0, Vec::len)
    ))
}

fn delete_entry(socket: &Socket, fp: &str) -> Result<String, RequestError> {
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "delete", "model_fp": fp}),
        Duration::from_secs(60),
    )?;
    let mut message = format!(
        "{}: freed {}.",
        fp,
        size(reply["freed_bytes"].as_u64().unwrap_or_default())
    );
    if let Some(skipped) = reply["skipped_active"]
        .as_array()
        .filter(|skipped| !skipped.is_empty())
    {
        let fingerprints: Vec<_> = skipped
            .iter()
            .filter_map(Value::as_str)
            .map(terminal::single_line)
            .collect();
        message.push_str(&format!(" Skipped active: {}.", fingerprints.join(", ")));
    }
    Ok(message)
}

fn uncertain_delete(fp: &str, error: &RequestError) -> String {
    format!("deletion outcome for {fp} is uncertain ({error}). Run publicompute custom clean list to check.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_line_formats_unresolved_tail_layer_end_as_end() {
        let entry = CacheEntry {
            model_fp: "0123456789abcdef".repeat(4),
            model_id: "qwen4".into(),
            repo: "owner/repo".into(),
            room_id: "room-tail".into(),
            layer_start: 23,
            layer_end: 0,
            bytes: 2 * (1u64 << 30),
            status: "pending".into(),
            active: false,
            recorded: true,
            complete: false,
            cached_stages: 0,
        };
        let line = cache_line(&entry, false);
        assert!(line.contains("layers 23–end"), "unexpected line: {line}");
        assert!(!line.contains("layers 23–0"), "unexpected line: {line}");

        let resolved = CacheEntry {
            layer_end: 40,
            ..entry
        };
        let line = cache_line(&resolved, false);
        assert!(line.contains("layers 23–40"), "unexpected line: {line}");
    }

    #[test]
    fn model_name_appends_quant_without_duplicating() {
        let model = |display_name: &str, id: &str, quantization: &str| Model {
            display_name: display_name.into(),
            id: id.into(),
            quantization: quantization.into(),
            ..Default::default()
        };

        assert_eq!(
            model_name(&model("Qwen4-35B-A3B", "", "Q4_K")),
            "Qwen4-35B-A3B Q4_K"
        );
        assert_eq!(
            model_name(&model(
                "Mistral-5-Flash-422B-A24B-Unbound",
                "",
                "MXFP4_MOE"
            )),
            "Mistral-5-Flash-422B-A24B-Unbound MXFP4_MOE"
        );
        assert_eq!(
            model_name(&model("Qwen4-35B-A3B-Q4_K_M", "", "Q4_K_M")),
            "Qwen4-35B-A3B-Q4_K_M"
        );
        assert_eq!(
            model_name(&model("Qwen4-35B-A3B-q4_k_m-chat", "", " Q4_K_M ")),
            "Qwen4-35B-A3B-q4_k_m-chat"
        );
        assert_eq!(
            model_name(&model("Qwen4-35B-A3B", "", "   ")),
            "Qwen4-35B-A3B"
        );
        assert_eq!(model_name(&model("", "fallback-id", "Q8_0")), "fallback-id Q8_0");
        assert_eq!(model_name(&model("", "", "Q4_K_M")), "");
    }
}
