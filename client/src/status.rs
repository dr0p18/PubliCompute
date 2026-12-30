//! Deserializes agent status snapshots and maps health, room, and download state
//! to prioritized status lines and tones. Unknown fields are ignored.

use serde::Deserialize;

use crate::chat::terminal::single_line;

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Preference {
    #[serde(default)]
    pub mode: String,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub temperature_celsius: u32,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Contribution {
    #[serde(default)]
    pub effective_mode: String,
    #[serde(default)]
    pub room_id: Option<String>,
    #[serde(default)]
    pub serving: Option<String>,
    #[serde(default)]
    pub in_chain: bool,
    #[serde(default)]
    pub free_seat: bool,
    #[serde(default)]
    pub reason: String,
    /// Coordinator explanation, already in English; absent from older agents.
    #[serde(default)]
    pub detail: String,
    /// Earliest time a preference change can take effect, in Unix seconds.
    pub stable_until: Option<i64>,
    /// Quality limits of the private room, when the card is in one.
    #[serde(default)]
    pub room_limits: Option<RoomLimits>,
    #[serde(default)]
    pub room_active_chains: u32,
    #[serde(default)]
    pub room_queue_position: u32,
    #[serde(default)]
    pub room_queue_size: u32,
}

impl Contribution {
    pub fn room_chains_text(&self) -> Option<String> {
        (self.room_active_chains > 0).then(|| format!("{} active", self.room_active_chains))
    }

    pub fn room_queue_text(&self) -> Option<String> {
        (self.room_queue_position > 0 && self.room_queue_size > 0)
            .then(|| format!("#{} of {}", self.room_queue_position, self.room_queue_size))
    }
}

/// Limits chosen by the room creator and the values the model gives them (zero = unknown).
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
pub struct RoomLimits {
    #[serde(default)]
    pub locality: String,
    #[serde(default)]
    pub max_rtt_ms: u32,
    #[serde(default)]
    pub min_vram_gib: u32,
    #[serde(default)]
    pub recommended_min_vram_gib: u32,
    #[serde(default)]
    pub est_tok_s_one_user: f32,
    #[serde(default)]
    pub est_tok_s_full: f32,
}

impl RoomLimits {
    pub fn locality_text(&self) -> String {
        if self.locality.is_empty() { "-".into() } else { single_line(&self.locality).into_owned() }
    }

    pub fn rtt_text(&self) -> String {
        format!("{} ms", self.max_rtt_ms)
    }

    pub fn vram_text(&self) -> String {
        match self.recommended_min_vram_gib {
            0 => format!("{} GiB (recommended n/a)", self.min_vram_gib),
            rec => format!("{} GiB (recommended {rec} GiB)", self.min_vram_gib),
        }
    }

    pub fn estimate_text(&self) -> String {
        if self.est_tok_s_one_user > 0.0 && self.est_tok_s_full > 0.0 {
            format_estimate(self.est_tok_s_one_user, self.est_tok_s_full)
        } else {
            "n/a".into()
        }
    }
}

pub(crate) fn format_estimate(one: f32, full: f32) -> String {
    if one <= 0.0 {
        return "n/a".into();
    }
    if full <= 0.0 || (one - full).abs() < 0.05 {
        format!("{one:.1} tok/s per user")
    } else {
        format!("{one:.1} tok/s solo, {full:.1} tok/s per user when full")
    }
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Summary {
    pub days: u32,
    pub free_chats: u32,
    pub service_seconds: u64,
    pub work_seconds: u64,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Network {
    pub download_bits_per_sec: u64,
    pub upload_bits_per_sec: u64,
    pub bandwidth_measured_at: Option<u64>,
    pub coordinator_rtt_micros: Option<u32>,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct BackgroundDownload {
    pub model_id: String,
    pub bytes: u64,
    pub total_bytes: u64,
    #[serde(default)]
    pub paused_for_inference: bool,
}

fn default_download_policy() -> String {
    "slice".into()
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct CustomDownload {
    pub model_id: String,
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub room_id: String,
    pub bytes: u64,
    pub total_bytes: u64,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub(crate) struct CacheEntry {
    pub model_fp: String,
    pub model_id: String,
    pub repo: String,
    pub room_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub bytes: u64,
    pub status: String,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub recorded: bool,
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub cached_stages: usize,
}

pub(crate) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Status {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub node_id: Option<String>,
    #[serde(default = "default_download_policy")]
    pub download_policy: String,
    pub connected: bool,
    pub update_required: Option<String>,
    #[serde(default)]
    pub update_available: Option<String>,
    pub paused: bool,
    #[serde(default)]
    pub preference: Preference,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub loaded_model: Option<String>,
    #[serde(default)]
    pub custom_download: Option<CustomDownload>,
    #[serde(default)]
    pub background_download: Option<BackgroundDownload>,
    #[serde(default)]
    pub pending_custom_cleanup: Vec<CacheEntry>,
    #[serde(default)]
    pub custom_cache: Vec<CacheEntry>,
    #[serde(default)]
    pub model_error: Option<String>,
    #[serde(default)]
    pub active_leases: u32,
    #[serde(default)]
    pub chain_id: Option<String>,
    #[serde(default)]
    pub gpu: Option<Gpu>,
    #[serde(default)]
    pub gpu_lost: bool,
    #[serde(default)]
    pub contribution: Option<Contribution>,
    #[serde(default)]
    pub summary: Option<Summary>,
    #[serde(default)]
    pub network: Option<Network>,
    #[serde(default)]
    pub nat_class: Option<String>,
    #[serde(default)]
    pub direct_p2p_blocked: bool,
    #[serde(default)]
    pub direct_p2p_reason: Option<String>,
}

impl Status {
    pub fn in_custom_room(&self) -> bool {
        self.contribution.as_ref().is_some_and(|c| c.effective_mode == "custom")
    }

    pub fn is_lucky(&self) -> bool {
        self.preference.mode == "lucky"
            || self.contribution.as_ref().is_some_and(|c| c.effective_mode == "lucky")
    }

    pub fn mode_label(&self) -> &'static str {
        if self.in_custom_room() {
            "Room (E2E)"
        } else if self.is_lucky() {
            "I feel lucky"
        } else {
            "Idle"
        }
    }

    pub fn is_idle_for_welcome(&self) -> bool {
        (self.preference.mode.is_empty() || self.preference.mode == "idle")
            && self.chain_id.is_none()
            && !self.in_custom_room()
            && self.custom_download.is_none()
            && self.contribution.as_ref().is_none_or(|c| c.serving.is_none() && c.room_id.is_none())
    }

    pub fn direct_p2p_warning(&self) -> Option<String> {
        if !self.direct_p2p_blocked && self.nat_class.as_deref() != Some("blocked") {
            return None;
        }
        // Surface the agent's concrete probe failure when available; otherwise explain the relay-free constraint.
        let reason = self
            .direct_p2p_reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| single_line(s).into_owned());
        Some(reason.unwrap_or_else(|| {
            "Direct P2P (UDP hole-punching) failed — relay data-plane is disabled, so this node cannot join Chains."
                .into()
        }))
    }

    pub fn readiness_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.gpu_lost || self.gpu.is_none() {
            warnings.push("GPU unavailable — check NVIDIA driver".into());
        }
        if let Some(n) = &self.network {
            if (n.download_bits_per_sec > 0 || n.upload_bits_per_sec > 0)
                && (n.download_bits_per_sec < 100_000_000 || n.upload_bits_per_sec < 100_000_000)
            {
                warnings.push(format!(
                    "Network below standard ({:.0}/{:.0} Mbit/s; 100/100 Mbit/s recommended for fast chains)",
                    n.download_bits_per_sec as f64 / 1e6,
                    n.upload_bits_per_sec as f64 / 1e6,
                ));
            }
            if let Some(us) = n.coordinator_rtt_micros {
                if us > 60_000 {
                    warnings.push(format!(
                        "High latency to coordinator ({:.0} ms; <= 60 ms recommended)",
                        f64::from(us) / 1000.0,
                    ));
                }
            }
        }
        warnings
    }

    pub fn background_download_line(&self) -> Option<String> {
        let b = self.background_download.as_ref()?;
        let paused = if b.paused_for_inference { " (paused during inference)" } else { "" };
        Some(format!(
            "background download: {} {}{paused}",
            single_line(&b.model_id),
            download_progress(b.bytes, b.total_bytes),
        ))
    }

    pub fn update_message(&self) -> Option<String> {
        self.update_required.as_ref().map(|reason| format!("Update required: {} — run publicompute update", single_line(reason)))
    }

    pub fn update_available_line(&self) -> Option<String> {
        let version = self.update_available.as_deref().filter(|_| self.update_required.is_none())?;
        Some(format!("Update available: {} — run publicompute update", single_line(version)))
    }

    /// Release `publicompute update` installs; falls back to trailing semver in `update_required`.
    pub fn update_target(&self) -> Option<String> {
        if let Some(version) = &self.update_available {
            return Some(version.clone());
        }
        self.update_required.as_deref()?.split_whitespace().rev().find_map(|word| {
            let word = word.trim_matches(|c: char| !c.is_ascii_digit());
            let parts: Vec<&str> = word.split('.').collect();
            let numeric = |p: &&str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && (p.len() == 1 || !p.starts_with('0'));
            (parts.len() == 3 && parts.iter().all(numeric)).then(|| word.to_owned())
        })
    }

    fn custom_download_line(&self) -> Option<String> {
        let d = self.custom_download.as_ref()?;
        Some(format!("custom download: {} {}", single_line(&d.model_id), download_progress(d.bytes, d.total_bytes)))
    }
}

fn download_progress(bytes: u64, total_bytes: u64) -> String {
    if total_bytes == 0 {
        format!("{:.1} GiB downloaded (total unknown)", gib(bytes))
    } else {
        format!("{:.1}/{:.1} GiB", gib(bytes), gib(total_bytes))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    Good,
    Plain,
    Warn,
}

/// The agent reports busy without a cause, so the summary uses temperature to identify heat.
const HOT_CELSIUS: u32 = 85;

/// Evaluate the status conditions in priority order and display the first match.
pub const GPU_LOST: &str = "GPU not available: check the driver, then sudo systemctl restart publicompute-agent";

pub fn status_text(status: &Status, now: u64) -> String {
    let (line, tone) = status_line(status);
    let mut text = if tone == Tone::Warn { format!("! {line}") } else { line.clone() };
    if let Some(warning) = status.direct_p2p_warning() {
        if line == warning {
            text.push_str("\nDirect P2P: blocked");
        } else {
            text.push_str(&format!("\n! Direct P2P: blocked — {warning}"));
        }
    }
    if status.in_custom_room() {
        if let Some(c) = &status.contribution {
            if let Some(chains) = c.room_chains_text() {
                text.push_str(&format!("\nroom chains: {chains}"));
            }
            if let Some(queue) = c.room_queue_text() {
                text.push_str(&format!("\nroom queue: {queue} in region"));
            }
        }
    }
    if let Some(detail) = status.custom_download_line() {
        text.push('\n');
        text.push_str(&detail);
    }
    if let Some(detail) = status.background_download_line() {
        text.push('\n');
        text.push_str(&detail);
    }
    if let Some(error) = &status.model_error {
        text.push_str(&format!("\n! {}", single_line(error)));
    }
    if let Some(line) = status.update_available_line() {
        text.push('\n');
        text.push_str(&line);
    }
    let pending = status.pending_custom_cleanup.len();
    if pending > 0 {
        text.push_str(&format!("\ncustom files awaiting cleanup: {pending}. Run publicompute custom clean"));
    }
    let Some(network) = &status.network else { return text };
    let rate = |bits: u64| {
        if bits == 0 { "?".into() } else { format!("{:.1}", bits as f64 / 1e6) }
    };
    let rtt = network.coordinator_rtt_micros.map_or_else(|| "?".into(), |micros| format!("{:.1}", f64::from(micros) / 1000.0));
    text.push_str(&format!(
        "\nnetwork: {}/{} Mbit/s, {rtt} ms",
        rate(network.download_bits_per_sec), rate(network.upload_bits_per_sec)
    ));
    let fresh = network.bandwidth_measured_at
        .and_then(|at| now.checked_sub(at))
        .is_some_and(|age| age <= 8 * 86400);
    if !fresh || network.download_bits_per_sec.min(network.upload_bits_per_sec) < 100_000_000 {
        text.push_str("\nchains: below the network standard (100 Mbit/s up and down)");
    }
    text
}

// Priority: update > GPU lost > weights/boot > offline > quarantine > pause > recover > direct P2P blocked > busy > room/seat.
pub fn status_line(s: &Status) -> (String, Tone) {
    use Tone::*;
    if let Some(message) = s.update_message() {
        return (message, Warn);
    }
    let loaded = single_line(s.loaded_model.as_deref().unwrap_or("the model"));
    if s.gpu_lost {
        return (GPU_LOST.into(), Warn);
    }
    if s.engine == "verifying weights" {
        return ("Verifying weights".into(), Plain);
    }
    if s.engine == "weights error" {
        return ("Model weights unavailable".into(), Warn);
    }
    if s.engine == "starting" {
        return (format!("Starting {loaded}"), Plain);
    }
    if !s.connected {
        return ("Not connected to the coordinator — retrying".into(), Warn);
    }
    if s.engine == "quarantined" {
        return ("Engine stopped: the agent needs a restart".into(), Warn);
    }
    if s.paused {
        return ("Paused — resume with [P]".into(), Plain);
    }
    if s.engine == "recovering" {
        return ("Recovering the engine".into(), Warn);
    }
    // Surface blocked direct P2P before seat/room details so users immediately see why joins fail.
    if let Some(warning) = s.direct_p2p_warning() {
        return (warning, Warn);
    }
    let Some(c) = &s.contribution else {
        if s.is_lucky() {
            return ("I feel lucky — waiting for a chain missing a GPU".into(), Plain);
        }
        return match s.loaded_model.as_deref() {
            Some(model) => (format!("Serving {}", single_line(model)), Plain),
            None => ("Idle — join a room or choose I feel lucky".into(), Plain),
        };
    };
    let serving = c.serving.as_deref().map_or_else(|| loaded.clone(), single_line);
    let reason = c.reason.strip_prefix("FREE_SEAT_REASON_").unwrap_or(&c.reason);
    if reason == "BUSY" {
        return match s.gpu.as_ref().map(|g| g.temperature_celsius) {
            Some(t) if t >= HOT_CELSIUS => (format!("Card hot ({t} °C) — it resumes by itself"), Warn),
            _ => ("Card busy with another program — the free seat is suspended".into(), Warn),
        };
    }
    if s.in_custom_room() {
        let room = c.room_id.as_deref().filter(|s| !s.is_empty()).map(single_line);
        let label = room.map_or_else(|| "Custom room".to_owned(), |id| format!("Custom room {id}"));
        let available = c.free_seat;
        let fallback = if available { format!("Serving {serving}") } else { "Waiting for a private chain".into() };
        let tone = if matches!(reason, "DISK_TOO_SMALL" | "VRAM_TOO_SMALL" | "INSUFFICIENT_RAM" | "NAT_BLOCKED") {
            Warn
        } else if available {
            Good
        } else {
            Plain
        };
        return (format!("{label} — {}", detail_or(&c.detail, fallback)), tone);
    }
    if c.free_seat {
        let chain = if c.in_chain { " (in chain)" } else { "" };
        return (format!("Free seat active on {serving}{chain}"), Good);
    }
    match reason {
        "NOT_PLACED" => (
            detail_or(&c.detail, format!("Serving {serving}. The card was not placed in a chain")),
            Plain,
        ),
        // The coordinator explains these with live numbers, so its text wins over ours.
        "WAITING_PEERS" => (detail_or(&c.detail, format!("Waiting for other cards to form a chain of {serving}")), Plain),
        "CHAIN_FULL" => (detail_or(&c.detail, format!("The chains of {serving} are full — waiting for a seat")), Plain),
        "NETWORK_BELOW_STANDARD" => (
            detail_or(&c.detail, "Network below the chain standard (100 Mbit/s each way, 60 ms)".into()),
            Warn,
        ),
        "VRAM_TOO_SMALL" => (detail_or(&c.detail, format!("This card cannot hold a stage of {serving}")), Warn),
        "INSUFFICIENT_RAM" => (
            detail_or(&c.detail, format!("Not enough RAM on this PC to run the first stage of {serving}")),
            Warn,
        ),
        "NAT_BLOCKED" => (
            detail_or(&c.detail, "The router blocks incoming connections — the card cannot join a chain".into()),
            Warn,
        ),
        _ if s.is_lucky() => match c.serving.as_deref() {
            Some(model) => (format!("I feel lucky — {}", detail_or(&c.detail, format!("serving {}", single_line(model)))), Plain),
            None => ("I feel lucky — waiting for a chain missing a GPU".into(), Plain),
        },
        // A reason newer than this client: the detail is the only explanation we have.
        _ => (detail_or(&c.detail, format!("Serving {serving}")), Plain),
    }
}

/// The coordinator's detail with the first letter capitalized, or the fallback when it is empty.
fn detail_or(detail: &str, fallback: String) -> String {
    let mut chars = detail.trim().chars();
    match chars.next() {
        Some(first) => single_line(&first.to_uppercase().chain(chars).collect::<String>()).into_owned(),
        None => fallback,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn custom_room_status_warns_for_stage_and_network_limits() {
        let mut status: Status = serde_json::from_value(json!({
            "connected": true, "paused": false,
            "contribution": {
                "effective_mode": "custom", "room_id": "cr_test", "serving": "custom-1",
                "detail": "waiting for peers"
            }
        })).unwrap();
        assert_eq!(status_line(&status), ("Custom room cr_test — Waiting for peers".into(), Tone::Plain));
        for reason in ["DISK_TOO_SMALL", "VRAM_TOO_SMALL", "INSUFFICIENT_RAM", "NAT_BLOCKED"] {
            let contribution = status.contribution.as_mut().unwrap();
            contribution.reason = format!("FREE_SEAT_REASON_{reason}");
            contribution.detail = "check the agent\nfor details".into();
            assert_eq!(status_line(&status), ("Custom room cr_test — Check the agent\\nfor details".into(), Tone::Warn));
        }
    }

    #[test]
    fn custom_progress_is_indeterminate_and_shows_cleanup_notice() {
        let status: Status = serde_json::from_value(json!({
            "connected": true, "paused": false,
            "custom_download": {"model_id":"custom-1", "bytes":1073741824, "total_bytes":0},
            "pending_custom_cleanup": [{
                "model_fp":"1234567890abcdef", "model_id":"custom-1", "repo":"org/repo",
                "room_id":"cr_test", "layer_start":0, "layer_end":8, "bytes":1073741824, "status":"pending"
            }]
        })).unwrap();
        let text = status_text(&status, 0);
        assert!(text.contains("custom download: custom-1 1.0 GiB downloaded (total unknown)"));
        assert!(text.contains("custom files awaiting cleanup: 1. Run publicompute custom clean"));
    }
}
