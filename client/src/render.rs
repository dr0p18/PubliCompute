//! Pure terminal frame renderer: builds width-clamped ANSI rows with zero I/O.

use std::time::Duration;

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    chat::terminal::single_line,
    status::{status_line, CacheEntry, Status, Tone},
};

const NAME: &str = "PubliCompute";
pub(crate) const DONATE_URL: &str = "https://ko-fi.com/jacopoleonardi";
const KEYS_SIMPLE: [&str; 5] = [
    "[C] Chat",
    "[W] Web UI",
    "[H] Home",
    "[X] Settings",
    "[Q] Quit",
];
const KEYS_EXPERT_BASE: [&str; 7] = [
    "[C] Chat",
    "[W] Web UI",
    "[H] Home",
    "[D] Models",
    "[X] Settings",
    "[P] Pause",
    "[Q] Quit",
];
const KEYS_EXPERT_ROOM: [&str; 8] = [
    "[C] Chat",
    "[W] Web UI",
    "[H] Home",
    "[R] Room",
    "[D] Models",
    "[X] Settings",
    "[P] Pause",
    "[Q] Quit",
];

// Simple (default) shows summary state; Expert exposes card/room metrics and extra keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiMode {
    #[default]
    Simple,
    Expert,
}

impl UiMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Simple => "Simple",
            Self::Expert => "Expert",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Expert => "expert",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("expert") {
            Self::Expert
        } else {
            Self::Simple
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Simple => Self::Expert,
            Self::Expert => Self::Simple,
        }
    }
}

pub struct WelcomeView<'a> {
    pub hw: HardwareSummary,
    pub warnings: &'a [String],
    pub active_summary: Option<&'a str>,
    pub in_room: bool,
    pub ui_mode: UiMode,
    pub serve_url: Option<&'a str>,
}

pub struct SettingsView<'a> {
    pub ui_mode: UiMode,
    pub download_policy: &'a str,
    pub paused: bool,
    pub serve_url: Option<&'a str>,
    pub in_room: bool,
    pub status: &'a Status,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HardwareSummary {
    pub gpu_name: String,
    pub vram_total_gib: String,
    pub ram_gib: String,
    pub bandwidth_text: String,
}

impl HardwareSummary {
    pub fn from_status(s: &Status) -> Self {
        let (gpu_name, vram_total_gib) = match &s.gpu {
            Some(g) => (single_line(&g.name).into_owned(), format!("{} GiB VRAM", gib(g.vram_total_bytes))),
            None => ("GPU not reported".into(), "VRAM n/a".into()),
        };
        let bandwidth_text = match &s.network {
            Some(n) if n.download_bits_per_sec > 0 || n.upload_bits_per_sec > 0 => {
                format!(
                    "{:.0}/{:.0} Mbit/s",
                    n.download_bits_per_sec as f64 / 1e6,
                    n.upload_bits_per_sec as f64 / 1e6,
                )
            }
            _ => "bandwidth pending".into(),
        };
        Self {
            gpu_name,
            vram_total_gib,
            ram_gib: String::new(),
            bandwidth_text,
        }
    }

    pub fn line(&self) -> String {
        let mut parts = vec![format!("{} ({})", self.gpu_name, self.vram_total_gib)];
        if !self.ram_gib.is_empty() {
            parts.push(self.ram_gib.clone());
        }
        parts.push(self.bandwidth_text.clone());
        parts.join(" · ")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LobbyItem {
    pub id: String,
    pub model: String,
    pub region: String,
    pub status: String,
    pub missing: String,
    pub vram_ram: String,
    pub est_tok_s: String,
    pub note: String,
    pub official: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JoinPreviewView {
    pub room_id: String,
    pub model: String,
    pub arch: String,
    pub license: String,
    pub ctx: String,
    pub memory_mode: String,
    pub room_status: String,
    pub forms_chain_now: bool,
    pub slice_text: String,
    pub size_text: String,
    pub hw_check: String,
    pub net_check: String,
    pub estimate: String,
    pub responsibility: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WizardView {
    pub step: usize,
    pub custom_url: String,
    pub ctx: String,
    pub locality: String,
    pub max_rtt: u32,
    pub min_vram: u32,
    pub ram_offload: bool,
    pub listed: bool,
    pub lobby_note: String,
    pub download_policy: String,
    pub input_buffer: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoomPanelView {
    pub room_id: String,
    pub model: String,
    pub role: String,
    pub limits: String,
    pub chains: Vec<String>,
    pub queue: String,
    pub members: Vec<String>,
    pub last_code: Option<String>,
    pub confirm_leave: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiskView {
    pub policy: String,
    pub entries: Vec<String>,
    pub selected: usize,
}

// Each terminal cell packs two vertical pixels of the 12×11 mark.
const MARK: [&str; 6] = [
    "█▀▀█    █▀▀█",
    "█▄▄█▀▀▀▀█▄▄█",
    " ▀▄      ▄▀",
    "   ▀▄▄▄▄▀",
    "    █  █",
    "    ▀▀▀▀",
];

const LOGO: [&str; 4] = [
    "█▀▀▀▄ █   █ █▀▀▀▄ █     ▀█▀ ▄▀▀▀▀ ▄▀▀▀▄ █▄ ▄█ █▀▀▀▄ █   █ ▀▀█▀▀ █▀▀▀▀",
    "█▄▄▄▀ █   █ █▄▄▄▀ █      █  █     █   █ █ █ █ █▄▄▄▀ █   █   █   █▄▄▄",
    "█     █   █ █   █ █      █  █     █   █ █   █ █     █   █   █   █",
    "▀      ▀▀▀  ▀▀▀▀  ▀▀▀▀▀ ▀▀▀  ▀▀▀▀  ▀▀▀  ▀   ▀ ▀      ▀▀▀    ▀   ▀▀▀▀▀",
];

// Crop the empty space around and between the eyes to fit a narrow terminal.
const EYES_WIDTH: usize = 29;
const EYES_BLANK: [&str; 5] = [""; 5];
const EYES_CLOSED: [&str; 5] = [
    "",
    "",
    "            ▄   ▀▄▄▄▄    ▄▄▄▄",
    "▀█▀▀▄▄▄▄▀▀▀█     ▀   ▀█▀▀  ▀",
    "      ▀",
];
const EYES_OPEN: [&str; 5] = [
    "    ▄▄ ▄▄▄       ▄▄█▀▀ ▀▀▄▄",
    " ▄██ ▄   ███▄   ████ ▀   ███▄",
    "████     ████   ▀███▄   ▄████",
    "▀▀███▄▄▄██▀▀       ▀▀▀▀▀▀▀▀",
    "",
];
const EYES_RIGHT: [&str; 5] = [
    "    ▄▄▄▄▄        ▄▄█████▀",
    " ▄█████▀▄       ███████ ▀",
    "███████         ▀██████▄    ▄",
    "▀▀██████▄▄         ▀▀▀▀▀▀▀▀",
    "",
];
const EYES_LEFT: [&str; 5] = [
    "    ▄▄▄▄▄▄          ▀████▄▄",
    "  ▄  ▀██████▄     ▀   ██████▄",
    "      ███████        ▄███████",
    "▀ ▄▄▄█████▀▀       ▀▀▀▀▀▀▀▀",
    "",
];
const EYES_UP: [&str; 5] = [
    "     ▄   ▄       ▄▄█ ▀   ▄▄",
    " ▄██     ███▄   ████▄   ▄███▄",
    "█████▄▄▄█████   ▀████████████",
    "▀▀████████▀▀       ▀▀▀▀▀▀▀▀",
    "",
];
// BULB from the same source, sampled down to seven pixels across.
const BULB: [&str; 5] = [" ▄███▄", "▄█████▄", "▀█████▀", "  ███", "  ▀█▀"];

#[derive(Clone, Copy)]
enum Style {
    Plain,
    Dim,
    Signal,
    Warn,
}

struct Row(String, Style);

pub fn supports_color(tty: bool) -> bool {
    tty && std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM").is_ok_and(|term| {
            !matches!(term.as_str(), "" | "dumb" | "mono")
                && !term.starts_with("vt")
                && !term.ends_with("-mono")
                && !term.ends_with("-m")
        })
}

pub fn motion_enabled(tty: bool) -> bool {
    tty && std::env::var_os("PUBLICOMPUTE_REDUCED_MOTION").is_none()
        && std::env::var("TERM").is_ok_and(|term| !term.is_empty() && term != "dumb")
}

fn cells(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

// Truncate by display cell width and neutralize control chars.
fn fit(text: &str, width: usize) -> String {
    let text = text.replace(char::is_control, " ");
    if cells(text.as_str()) <= width {
        return text;
    }
    let Some(mut left) = width.checked_sub(1) else {
        return String::new();
    };
    let mut result = String::new();
    for ch in text.chars() {
        let size = ch.width().unwrap_or(0);
        if size > left {
            break;
        }
        result.push(ch);
        left -= size;
    }
    result.push('…');
    result
}

fn paint(text: &str, style: Style, color: bool) -> String {
    if !color || text.is_empty() {
        return text.into();
    }
    let code = match style {
        Style::Plain => "38;2;244;245;247",
        Style::Dim => "38;2;154;160;171",
        Style::Signal => "38;2;198;255;61",
        Style::Warn => "1;38;2;255;255;255",
    };
    format!("\x1b[{code}m{text}\x1b[0m")
}

fn finish(rows: Vec<Row>, width: u16, color: bool) -> Vec<String> {
    rows.into_iter()
        .map(|Row(text, style)| paint(&fit(&text, width.into()), style, color))
        .collect()
}

fn rule(width: u16, color: bool) -> String {
    paint(&"─".repeat(width.into()), Style::Dim, color)
}

fn section(title: &str, width: u16, color: bool) -> String {
    paint(&fit(title, width.into()), Style::Dim, color)
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 30) as f64)
}

fn hours(seconds: u64) -> u64 {
    seconds.saturating_add(1800) / 3600
}

fn hhmm_utc(unix: i64) -> String {
    let m = unix.rem_euclid(86400) / 60;
    format!("{:02}:{:02}", m / 60, m % 60)
}

fn vram_bar(used: u64, total: u64) -> String {
    let filled = if total == 0 { 0 } else { ((used as f64 / total as f64) * 10.0).round() as usize };
    let filled = filled.min(10);
    format!("[{}{}]", "█".repeat(filled), "·".repeat(10 - filled))
}

fn field(label: &str, value: impl std::fmt::Display) -> Row {
    Row(format!("  {label:<11}{value}"), Style::Plain)
}

fn wrap_groups<'a>(groups: impl IntoIterator<Item = &'a str>, separator: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    let mut line = String::new();
    for group in groups {
        if !line.is_empty() && cells(&line) + cells(separator) + cells(group) > width {
            rows.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push_str(separator);
        }
        line.push_str(group);
    }
    if !line.is_empty() {
        rows.push(line);
    }
    rows
}

fn message(text: &str, width: u16, style: Style, color: bool) -> Vec<String> {
    grouped_message(text.split_whitespace(), width, style, color)
}

fn grouped_message<'a>(
    groups: impl IntoIterator<Item = &'a str>, width: u16, style: Style, color: bool,
) -> Vec<String> {
    let rows = wrap_groups(groups, " ", usize::from(width).saturating_sub(2));
    finish(rows.into_iter().map(|line| Row(format!("  {line}"), style)).collect(), width, color)
}

fn custom_rows(s: &Status, width: u16, color: bool) -> Vec<String> {
    let contribution = s.contribution.as_ref();
    let download = s.custom_download.as_ref();
    let room = contribution.and_then(|c| c.room_id.as_deref()).filter(|id| !id.is_empty())
        .or_else(|| download.map(|d| d.room_id.as_str()).filter(|id| !id.is_empty()));
    let model = download.map(|d| if d.repo.is_empty() { &d.model_id } else { &d.repo })
        .or_else(|| contribution.and_then(|c| c.serving.as_ref()).filter(|s| !s.is_empty()));
    let mut rows = vec![section("CUSTOM", width, color)];
    rows.extend(finish(vec![
        field("Room", single_line(room.unwrap_or("unknown"))),
        field("Model", single_line(model.map_or("unknown", String::as_str))),
    ], width, color));
    if let Some(c) = contribution {
        let mut fields = Vec::new();
        if let Some(chains) = c.room_chains_text() {
            fields.push(field("Chains", chains));
        }
        if let Some(queue) = c.room_queue_text() {
            fields.push(field("Queue", queue));
        }
        if !fields.is_empty() {
            rows.extend(finish(fields, width, color));
        }
    }
    if let Some(limits) = contribution.and_then(|c| c.room_limits.as_ref()) {
        let mut fields = vec![field("Max RTT", limits.rtt_text()), field("Min VRAM", limits.vram_text())];
        if !limits.locality.is_empty() {
            fields.insert(0, field("Locality", limits.locality_text()));
        }
        rows.extend(finish(fields, width, color));
        rows.extend(message(&format!("Estimate: {}", limits.estimate_text()), width, Style::Plain, color));
    }
    if let Some(d) = download {
        let (bar, progress) = if d.total_bytes == 0 {
            (None, format!("{} GiB (total unknown)", gib(d.bytes)))
        } else {
            let percent = 100.0 * d.bytes.min(d.total_bytes) as f64 / d.total_bytes as f64;
            (Some(vram_bar(d.bytes, d.total_bytes)),
                format!("{percent:.0}% {}/{} GiB", gib(d.bytes), gib(d.total_bytes)))
        };
        let value = bar.as_ref().map_or_else(|| progress.clone(), |bar| format!("{bar} {progress}"));
        let row = field("Download", value);
        if cells(&row.0) <= usize::from(width) {
            rows.extend(finish(vec![row], width, color));
        } else {
            let groups = ["Download"].into_iter().chain(bar.as_deref()).chain([progress.as_str()]);
            rows.extend(grouped_message(groups, width, Style::Plain, color));
        }
    }
    rows.extend(message("members: publicompute custom", width, Style::Dim, color));
    rows
}

fn warning_rows(warnings: &[String], width: u16, color: bool) -> Vec<String> {
    let mut rows = Vec::new();
    for w in warnings {
        rows.extend(message(&format!("! {}", single_line(w)), width, Style::Warn, color));
    }
    rows
}

fn web_ui_rows(serve_url: Option<&str>, width: u16, color: bool) -> Vec<String> {
    match serve_url {
        Some(url) => {
            let line = format!("Web UI: {url} [ON]");
            let mut rows = message(&line, width, Style::Plain, false);
            if color {
                rows = rows
                    .into_iter()
                    .map(|r| {
                        if let Some(prefix) = r.strip_suffix("[ON]") {
                            format!("{}{}", paint(prefix, Style::Plain, true), paint("[ON]", Style::Signal, true))
                        } else {
                            paint(&r, Style::Plain, true)
                        }
                    })
                    .collect();
            }
            rows
        }
        None => message("Web UI: off (press [W] to open in browser)", width, Style::Dim, color),
    }
}

fn headline_rows(s: &Status, width: u16, color: bool) -> Vec<String> {
    let (line, tone) = status_line(s);
    let mut rows = vec![paint(&fit(NAME, width.into()), Style::Plain, color), rule(width, color)];
    match tone {
        Tone::Good => {
            let mut status = message(&format!("ONLINE {line}"), width, Style::Plain, false).into_iter();
            if let Some(first) = status.next() {
                let detail = first.strip_prefix("  ONLINE");
                let first = match detail {
                    Some(detail) => format!(
                        "  {}{}", paint("ONLINE", Style::Signal, color), paint(detail, Style::Plain, color)
                    ),
                    None => paint(&first, Style::Plain, color),
                };
                rows.push(first);
            }
            rows.extend(status.map(|row| paint(&row, Style::Plain, color)));
        }
        Tone::Plain => rows.extend(message(&line, width, Style::Plain, color)),
        Tone::Warn => rows.extend(message(&format!("! {line}"), width, Style::Warn, color)),
    }
    rows
}

fn download_progress_rows(s: &Status, width: u16, color: bool) -> Vec<String> {
    let mut rows = Vec::new();
    if let Some(d) = &s.custom_download {
        let label = single_line(if d.repo.is_empty() { &d.model_id } else { &d.repo });
        let progress = if d.total_bytes == 0 {
            format!("{} GiB (total unknown)", gib(d.bytes))
        } else {
            let pct = 100.0 * d.bytes.min(d.total_bytes) as f64 / d.total_bytes as f64;
            format!("{} {pct:.0}% {}/{} GiB", vram_bar(d.bytes, d.total_bytes), gib(d.bytes), gib(d.total_bytes))
        };
        rows.extend(message(&format!("Downloading slice: {label} {progress}"), width, Style::Plain, color));
    }
    if let Some(bg) = &s.background_download {
        let paused = if bg.paused_for_inference { " (paused during inference)" } else { "" };
        let bar = if bg.total_bytes > 0 {
            let pct = 100.0 * bg.bytes.min(bg.total_bytes) as f64 / bg.total_bytes as f64;
            format!(
                "{} {pct:.0}% {}/{} GiB",
                vram_bar(bg.bytes, bg.total_bytes),
                gib(bg.bytes),
                gib(bg.total_bytes),
            )
        } else {
            format!("{} GiB (total unknown)", gib(bg.bytes))
        };
        let line = format!("background download: {} {bar}{paused}", single_line(&bg.model_id));
        rows.extend(message(&line, width, Style::Dim, color));
    }
    rows
}

fn simple_status_rows(s: &Status, serve_url: Option<&str>, width: u16, color: bool) -> Vec<String> {
    let mut rows = headline_rows(s, width, color);
    let direct_p2p = s.direct_p2p_warning();
    if let Some(warning) = &direct_p2p {
        if status_line(s).0 != *warning {
            rows.extend(message(&format!("! Direct P2P: {warning}"), width, Style::Warn, color));
        }
    }
    let warnings = s.readiness_warnings();
    if !warnings.is_empty() {
        rows.extend(warning_rows(&warnings, width, color));
    }
    if let Some(error) = &s.model_error {
        rows.extend(message(&format!("! {}", single_line(error)), width, Style::Warn, color));
    }
    if let Some(line) = s.update_available_line() {
        rows.extend(message(&line, width, Style::Plain, color));
    }
    rows.push(String::new());
    if s.in_custom_room() {
        let contribution = s.contribution.as_ref();
        let room = contribution.and_then(|c| c.room_id.as_deref()).filter(|id| !id.is_empty()).unwrap_or("unknown");
        let model = s.custom_download.as_ref().map(|d| if d.repo.is_empty() { &d.model_id } else { &d.repo })
            .or_else(|| contribution.and_then(|c| c.serving.as_ref()).filter(|m| !m.is_empty()))
            .or(s.loaded_model.as_ref())
            .map_or("unknown", String::as_str);
        rows.extend(finish(vec![
            field("Room", single_line(room)),
            field("Model", single_line(model)),
        ], width, color));
    } else if let Some(model) = &s.loaded_model {
        rows.extend(finish(vec![field("Model", single_line(model))], width, color));
    } else if s.is_lucky() {
        rows.extend(finish(vec![field("Mode", "I feel lucky")], width, color));
    }
    if direct_p2p.is_some() {
        rows.extend(finish(vec![Row(format!("  {:<11}blocked", "Direct P2P"), Style::Warn)], width, color));
    }
    let dl = download_progress_rows(s, width, color);
    if !dl.is_empty() {
        rows.push(String::new());
        rows.extend(dl);
    }
    rows.push(String::new());
    rows.extend(web_ui_rows(serve_url, width, color));
    rows
}

fn status_rows(s: &Status, serve_url: Option<&str>, width: u16, now: i64, color: bool) -> Vec<String> {
    let mut rows = headline_rows(s, width, color);
    let direct_p2p = s.direct_p2p_warning();
    if let Some(warning) = &direct_p2p {
        if status_line(s).0 != *warning {
            rows.extend(message(&format!("! Direct P2P: {warning}"), width, Style::Warn, color));
        }
    }
    let warnings = s.readiness_warnings();
    if !warnings.is_empty() {
        rows.extend(warning_rows(&warnings, width, color));
    }
    if let Some(bg) = &s.background_download {
        let paused = if bg.paused_for_inference { " (paused during inference)" } else { "" };
        let bar = if bg.total_bytes > 0 {
            let pct = 100.0 * bg.bytes.min(bg.total_bytes) as f64 / bg.total_bytes as f64;
            format!(
                "{} {pct:.0}% {}/{} GiB",
                vram_bar(bg.bytes, bg.total_bytes),
                gib(bg.bytes),
                gib(bg.total_bytes),
            )
        } else {
            format!("{} GiB (total unknown)", gib(bg.bytes))
        };
        let line = format!("background download: {} {bar}{paused}", single_line(&bg.model_id));
        rows.extend(message(&line, width, Style::Dim, color));
    }
    if let Some(error) = &s.model_error {
        rows.extend(message(&format!("! {}", single_line(error)), width, Style::Warn, color));
    }
    if let Some(line) = s.update_available_line() {
        rows.extend(message(&line, width, Style::Plain, color));
    }
    if let Some(until) = s.contribution.as_ref().and_then(|c| c.stable_until).filter(|u| *u > now) {
        rows.extend(message(&format!("change pending until {} UTC", hhmm_utc(until)), width, Style::Dim, color));
    }

    rows.push(String::new());
    if s.in_custom_room() || s.custom_download.is_some() {
        rows.extend(custom_rows(s, width, color));
        rows.push(String::new());
    }
    rows.push(section("CARD", width, color));
    let mut card = Vec::new();
    match &s.gpu {
        Some(g) => {
            card.push(field("GPU", single_line(&g.name)));
            let used = format!("{} / {} GiB", gib(g.vram_used_bytes), gib(g.vram_total_bytes));
            let bar = vram_bar(g.vram_used_bytes, g.vram_total_bytes);
            let vram = if cells(&used) + cells(&bar) + 15 <= usize::from(width) {
                format!("{used}  {bar}")
            } else {
                used
            };
            card.push(field("VRAM", vram));
            card.push(field("Temp", format_args!("{} °C", g.temperature_celsius)));
        }
        None => card.push(field("GPU", "not reported")),
    }
    card.push(field("Mode", s.mode_label()));
    card.push(field("Model", single_line(s.loaded_model.as_deref().unwrap_or("none loaded"))));
    let chats = match s.active_leases {
        0 => "none".into(),
        n => format!("{n} in progress"),
    };
    card.push(field("Chats", chats));
    let chain = match &s.chain_id {
        Some(id) => format!("yes ({})", single_line(id)),
        None => "no".into(),
    };
    card.push(field("Chain", chain));
    if direct_p2p.is_some() {
        card.push(Row(format!("  {:<11}blocked", "Direct P2P"), Style::Warn));
    }
    rows.extend(finish(card, width, color));

    rows.push(String::new());
    match &s.summary {
        Some(m) => {
            rows.push(section(&format!("LAST {} DAYS", m.days), width, color));
            rows.extend(finish(vec![
                field("Free chats", m.free_chats),
                field("In service", format_args!("{} h", hours(m.service_seconds))),
                field("Working", format_args!("{} h", hours(m.work_seconds))),
            ], width, color));
        }
        None => rows.push(section("LAST 30 DAYS: NO DATA YET", width, color)),
    }
    rows.push(String::new());
    rows.extend(web_ui_rows(serve_url, width, color));
    rows
}

fn cleanup_banner(entries: &[CacheEntry], width: u16, color: bool) -> Option<(Vec<String>, &str)> {
    const ACTIONS: &str = "[Y] delete [K] keep";
    let (entry, more) = entries.split_first()?;
    let inner = usize::from(width).saturating_sub(2);
    if inner < cells(ACTIONS) || entry.model_fp.len() != 64 || !entry.model_fp.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let name = single_line(if entry.repo.is_empty() { &entry.model_id } else { &entry.repo });
    let question = format!("{}?", fit(&name, inner - 1));
    let prompt = format!("Custom chain ended. Delete {} GiB downloaded for", gib(entry.bytes));
    let extra = format!("(+{} more)", more.len());
    let groups = prompt.split_whitespace().chain([question.as_str(), ACTIONS])
        .chain((!more.is_empty()).then_some(extra.as_str()));
    Some((grouped_message(groups, width, Style::Warn, color), &entry.model_fp))
}

pub struct Dashboard<'a> {
    pub rows: Vec<String>,
    /// Present only when the entire banner fits on screen, so Y/K cannot hit a hidden prompt.
    pub cleanup_model_fp: Option<&'a str>,
}

#[cfg(test)]
pub fn render_dashboard<'a>(
    s: &'a Status, width: u16, height: u16, now: i64, notice: &str, color: bool,
) -> Dashboard<'a> {
    render_dashboard_mode(s, UiMode::Expert, None, width, height, now, notice, color)
}

#[allow(clippy::too_many_arguments)]
pub fn render_dashboard_mode<'a>(
    s: &'a Status,
    ui_mode: UiMode,
    serve_url: Option<&str>,
    width: u16,
    height: u16,
    now: i64,
    notice: &str,
    color: bool,
) -> Dashboard<'a> {
    let mut rows = match ui_mode {
        UiMode::Simple => simple_status_rows(s, serve_url, width, color),
        UiMode::Expert => status_rows(s, serve_url, width, now, color),
    };
    let style = if notice.starts_with('!') { Style::Warn } else { Style::Plain };
    let mut notices = message(&single_line(notice), width, style, color);
    let key_items: &[&str] = match ui_mode {
        UiMode::Simple => &KEYS_SIMPLE,
        UiMode::Expert if s.in_custom_room() => &KEYS_EXPERT_ROOM,
        UiMode::Expert => &KEYS_EXPERT_BASE,
    };
    let mut keys = finish(
        wrap_groups(key_items.iter().copied(), "  ", width.into()).into_iter().map(|s| Row(s, Style::Dim)).collect(),
        width, color,
    );
    let available = usize::from(height).saturating_sub(keys.len());
    let (banner, cleanup_model_fp) = cleanup_banner(&s.pending_custom_cleanup, width, color)
        .filter(|(banner, _)| banner.len() <= available)
        .map_or_else(|| (Vec::new(), None), |(banner, fp)| (banner, Some(fp)));
    if height > 0 {
        let height = usize::from(height);
        if keys.len() > height {
            keys.drain(..keys.len() - height);
        }
        let available = available - banner.len();
        notices.truncate(available);
        rows.truncate(available - notices.len());
    }
    if height == 0 || rows.len() + notices.len() + banner.len() + keys.len() < usize::from(height) {
        rows.push(String::new());
    }
    rows.extend(notices);
    rows.extend(banner);
    rows.extend(keys);
    Dashboard { rows, cleanup_model_fp }
}

#[cfg(test)]
pub fn render(s: &Status, width: u16, height: u16, now: i64, notice: &str, color: bool) -> Vec<String> {
    render_dashboard(s, width, height, now, notice, color).rows
}

pub fn render_down(width: u16, notice: &str, color: bool) -> Vec<String> {
    let detail = if notice.is_empty() { crate::sock::START } else { notice };
    let mut rows = vec![paint(&fit(NAME, width.into()), Style::Plain, color), rule(width, color)];
    rows.extend(message(&format!("! {}", single_line(detail)), width, Style::Warn, color));
    rows.extend(message("Retrying every 2 s.", width, Style::Dim, color));
    rows.push(String::new());
    rows.push(section("[Q] quit", width, color));
    rows
}

// Reserve footer keys first, then notices, then clamp body rows to fit height.
fn finalize_screen(mut rows: Vec<String>, notice: &str, keys: &[&str], width: u16, height: u16, color: bool) -> Vec<String> {
    let style = if notice.starts_with('!') { Style::Warn } else { Style::Plain };
    let mut notices = message(&single_line(notice), width, style, color);
    let mut key_rows = finish(
        wrap_groups(keys.iter().copied(), "  ", width.into()).into_iter().map(|s| Row(s, Style::Dim)).collect(),
        width, color,
    );
    if height > 0 {
        let height = usize::from(height);
        if key_rows.len() > height {
            key_rows.drain(..key_rows.len() - height);
        }
        let available = height.saturating_sub(key_rows.len());
        notices.truncate(available);
        rows.truncate(available - notices.len());
    }
    if height == 0 || rows.len() + notices.len() + key_rows.len() < usize::from(height) {
        rows.push(String::new());
    }
    rows.extend(notices);
    rows.extend(key_rows);
    rows
}

fn donate_row(width: u16, color: bool) -> Vec<String> {
    let plain = "  [6] Support / Donate       (opens in your browser)";
    if cells(plain) <= usize::from(width) {
        return vec![paint(plain, Style::Plain, color)];
    }
    message("[6] Support / Donate (opens in your browser)", width, Style::Plain, color)
}

pub fn render_welcome(view: &WelcomeView<'_>, width: u16, height: u16, notice: &str, color: bool) -> Vec<String> {
    let mut body = vec![rule(width, color)];
    body.extend(message(&view.hw.line(), width, Style::Dim, color));
    if !view.warnings.is_empty() {
        body.extend(warning_rows(view.warnings, width, color));
    }
    if let Some(active) = view.active_summary {
        body.push(String::new());
        body.extend(message(&format!("Active: {}", single_line(active)), width, Style::Signal, color));
        if view.in_room {
            let hint = if view.serve_url.is_some() { "[C] Chat  [W] Web UI [ON]" } else { "[C] Chat  [W] Web UI" };
            body.extend(message(hint, width, Style::Dim, color));
        }
    }
    if let Some(url) = view.serve_url {
        if !view.in_room {
            body.extend(web_ui_rows(Some(url), width, color));
        }
    }
    let menu_head_blank = body.len();
    body.push(String::new());
    body.push(section("JOIN OR CREATE A ROOM", width, color));
    body.extend(message("[1] Browse lobby          (pick a model — official rooms first)", width, Style::Plain, color));
    body.extend(message("[2] Join with invite code (enter PC-XXXXX-XXXX)", width, Style::Plain, color));
    body.extend(message("[3] Create a new chain    (Hugging Face GGUF URL)", width, Style::Plain, color));
    body.extend(message("[4] I feel lucky          (complete any open room needing a GPU)", width, Style::Plain, color));
    body.extend(message("[5] Downloaded models     (view slices/full models, complete or delete)", width, Style::Plain, color));
    body.extend(donate_row(width, color));

    let view_key = format!("[V] View: {}", view.ui_mode.label());
    let mut keys: Vec<&str> = vec!["[1-6] Choose"];
    if view.in_room {
        keys.push("[C] Chat");
        keys.push("[W] Web UI");
    }
    keys.push(view_key.as_str());
    keys.push("[X] Settings");
    keys.push("[D] Status");
    keys.push("[Q] Quit");

    let key_lines = wrap_groups(keys.iter().copied(), "  ", width.into()).len();
    let notice_lines = if notice.is_empty() { 0 } else { message(&single_line(notice), width, Style::Plain, false).len() };
    let menu_rows = (body.len() + key_lines + notice_lines + 1) as u16;

    let mut rows = if height >= 24 && width >= 65 {
        let logo = render_logo(width, color);
        if usize::from(height.saturating_sub(menu_rows)) >= logo.len() {
            logo
        } else {
            vec![paint(&fit(NAME, width.into()), Style::Plain, color)]
        }
    } else {
        vec![paint(&fit(NAME, width.into()), Style::Plain, color)]
    };
    if height > 0 && rows.len() + body.len() + notice_lines + key_lines + 1 > usize::from(height) {
        body.remove(menu_head_blank);
    }
    rows.extend(body);
    finalize_screen(rows, notice, &keys, width, height, color)
}

pub fn render_settings(view: &SettingsView<'_>, width: u16, height: u16, notice: &str, color: bool) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / SETTINGS", width.into()), Style::Plain, color), rule(width, color)];
    rows.push(section("CONTROLS", width, color));
    rows.extend(message(&format!("[V] Interface mode: {}", view.ui_mode.label()), width, Style::Plain, color));
    rows.extend(message(
        &format!("[S]/[F] Download policy: {} (slice-first + background)", single_line(view.download_policy)),
        width, Style::Plain, color,
    ));
    rows.extend(message(
        &format!("[P] GPU contribution: {}", if view.paused { "Paused (press to resume)" } else { "Active (press to pause)" }),
        width, Style::Plain, color,
    ));
    let web_line = match view.serve_url {
        Some(url) => format!("[W] Local Web UI & API: ON ({url})"),
        None => "[W] Local Web UI & API: OFF".into(),
    };
    rows.extend(message(&web_line, width, if view.serve_url.is_some() { Style::Signal } else { Style::Plain }, color));
    if view.in_room {
        rows.extend(message("[R] Room controls", width, Style::Plain, color));
    }
    rows.extend(message("[D] Downloaded models & disk cache", width, Style::Plain, color));

    rows.push(String::new());
    rows.push(section("SYSTEM INFO", width, color));
    let s = view.status;
    let mut info = vec![
        field("Node ID", single_line(s.node_id.as_deref().unwrap_or("-"))),
        field("Version", single_line(if s.version.is_empty() { "-" } else { &s.version })),
    ];
    match &s.gpu {
        Some(g) => {
            info.push(field("GPU", single_line(&g.name)));
            info.push(field("VRAM", format!("{} / {} GiB", gib(g.vram_used_bytes), gib(g.vram_total_bytes))));
            info.push(field("Temp", format_args!("{} °C", g.temperature_celsius)));
        }
        None => info.push(field("GPU", "not reported")),
    }
    if let Some(n) = &s.network {
        let rate = if n.download_bits_per_sec > 0 || n.upload_bits_per_sec > 0 {
            format!("{:.0}/{:.0} Mbit/s", n.download_bits_per_sec as f64 / 1e6, n.upload_bits_per_sec as f64 / 1e6)
        } else {
            "pending".into()
        };
        let rtt = n.coordinator_rtt_micros.map_or_else(|| "n/a".into(), |us| format!("{:.0} ms", f64::from(us) / 1000.0));
        info.push(field("Network", format!("{rate}, RTT {rtt}")));
    }
    info.push(field("Chain", single_line(s.chain_id.as_deref().unwrap_or("none"))));
    info.push(field("Mode", s.mode_label()));
    rows.extend(finish(info, width, color));

    let mut keys: Vec<&str> = vec!["[V] View", "[S/F] Policy", "[P] Pause", "[W] Web UI"];
    if view.in_room {
        keys.push("[R] Room");
    }
    keys.push("[D] Models");
    keys.push("[Esc] Back");
    finalize_screen(rows, notice, &keys, width, height, color)
}

pub fn render_lobby(
    items: &[LobbyItem],
    selected: usize,
    loading: bool,
    error: &str,
    width: u16,
    height: u16,
    color: bool,
) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / LOBBY", width.into()), Style::Plain, color), rule(width, color)];
    if loading {
        rows.extend(message("Loading open rooms from the lobby…", width, Style::Dim, color));
    } else if items.is_empty() && error.is_empty() {
        rows.extend(message("No open rooms are currently listed in the lobby.", width, Style::Dim, color));
        rows.extend(message("Press [N] to create one or [R] to refresh.", width, Style::Dim, color));
    } else {
        let header = "  Room / Model | Region | Status | Missing | VRAM/RAM | Est.";
        rows.push(paint(&fit(header, width.into()), Style::Dim, color));
        for (i, item) in items.iter().enumerate() {
            let marker = if i == selected { ">" } else { " " };
            let badge = if item.official { "[OFFICIAL] " } else { "" };
            let summary = format!(
                "{marker} {badge}{} ({}) | {} | {} | {} | {} | {}",
                single_line(&item.id),
                single_line(&item.model),
                single_line(&item.region),
                single_line(&item.status),
                single_line(&item.missing),
                single_line(&item.vram_ram),
                single_line(&item.est_tok_s),
            );
            let style = if i == selected { Style::Signal } else { Style::Plain };
            rows.push(paint(&fit(&summary, width.into()), style, color));
            if i == selected && !item.note.is_empty() {
                rows.extend(message(&format!("note: {}", single_line(&item.note)), width, Style::Dim, color));
            }
        }
    }
    finalize_screen(rows, error, &["[Up/Down] Select", "[Enter] Preview", "[R] Refresh", "[Esc] Back", "[Q] Quit"], width, height, color)
}

pub fn render_join_code(input: &str, error: &str, width: u16, height: u16, color: bool) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / JOIN WITH CODE", width.into()), Style::Plain, color), rule(width, color)];
    rows.extend(message("Enter the room invite code (PC-XXXXX-XXXX):", width, Style::Plain, color));
    rows.push(String::new());
    let prompt = format!("  > {}_", single_line(input));
    rows.push(paint(&fit(&prompt, width.into()), Style::Signal, color));
    finalize_screen(rows, error, &["[Enter] Preview", "[Esc] Back"], width, height, color)
}

pub fn render_join_preview(
    view: &JoinPreviewView,
    width: u16,
    height: u16,
    busy: bool,
    error: &str,
    color: bool,
) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / JOIN PREVIEW", width.into()), Style::Plain, color), rule(width, color)];
    if busy {
        rows.extend(message("Loading personalized preview…", width, Style::Dim, color));
    } else {
        rows.extend(finish(vec![
            field("Room", single_line(&view.room_id)),
            field("Model", single_line(&view.model)),
            field("Arch", single_line(&view.arch)),
            field("License", single_line(&view.license)),
            field("Context", single_line(&view.ctx)),
            field("Memory", single_line(&view.memory_mode)),
            field("Status", single_line(&view.room_status)),
            field("Slice", single_line(&view.slice_text)),
            field("Download", single_line(&view.size_text)),
            field("Hardware", single_line(&view.hw_check)),
            field("Network", single_line(&view.net_check)),
            field("Estimate", single_line(&view.estimate)),
        ], width, color));
        if view.forms_chain_now {
            rows.extend(message("Joining now forms a chain!", width, Style::Signal, color));
        }
        if !view.responsibility.is_empty() {
            rows.extend(message(&single_line(&view.responsibility), width, Style::Dim, color));
        }
    }
    finalize_screen(
        rows,
        error,
        &["[S] Join (only my slice)", "[F] Join (full model, slice-first)", "[Esc] Cancel"],
        width,
        height,
        color,
    )
}

pub fn render_new_chain_wizard(
    view: &WizardView,
    width: u16,
    height: u16,
    error: &str,
    color: bool,
) -> Vec<String> {
    let mut rows = vec![
        paint(&fit(&format!("PubliCompute / NEW CHAIN ({}/6)", view.step + 1), width.into()), Style::Plain, color),
        rule(width, color),
    ];
    match view.step {
        0 => {
            rows.push(section("STEP 1: MODEL URL", width, color));
            rows.extend(message("Enter a Hugging Face GGUF URL:", width, Style::Plain, color));
            rows.push(paint(&fit(&format!("  URL: {}_", single_line(&view.input_buffer)), width.into()), Style::Signal, color));
        }
        1 => {
            rows.push(section("STEP 2: CONTEXT PER SLOT", width, color));
            rows.extend(message(&format!("Selected: {}", view.ctx), width, Style::Signal, color));
            rows.extend(message("[1] 32k   [2] 64k   [3] 100k", width, Style::Plain, color));
        }
        2 => {
            rows.push(section("STEP 3: LIMITS", width, color));
            rows.extend(finish(vec![
                field("Locality", if view.locality.is_empty() { "any".into() } else { single_line(&view.locality).into_owned() }),
                field("Max RTT", format!("{} ms  (recommended: < 30 ms for best speed)", view.max_rtt)),
                field("Min VRAM", format!("{} GiB", view.min_vram)),
                field("RAM offload", if view.ram_offload { "ON" } else { "OFF" }),
            ], width, color));
            rows.extend(message("[O] Toggle RAM offload  [+/-] Max RTT  [L] Locality (optional)", width, Style::Dim, color));
            if !view.input_buffer.is_empty() {
                rows.push(paint(&fit(&format!("  Locality input: {}_", single_line(&view.input_buffer)), width.into()), Style::Plain, color));
            }
        }
        3 => {
            rows.push(section("STEP 4: VISIBILITY", width, color));
            rows.extend(message("[P] Private (invite code only)", width, if !view.listed { Style::Signal } else { Style::Plain }, color));
            rows.extend(message("[L] Listed on public lobby", width, if view.listed { Style::Signal } else { Style::Plain }, color));
            if view.listed {
                rows.push(paint(&fit(&format!("  Note: {}_", single_line(&view.lobby_note)), width.into()), Style::Plain, color));
            }
        }
        4 => {
            rows.push(section("STEP 5: DOWNLOAD POLICY", width, color));
            rows.extend(message("[S] Only my slice (fast, lightweight)", width, if view.download_policy == "slice" { Style::Signal } else { Style::Plain }, color));
            rows.extend(message("[F] Full model (slice-first + background)", width, if view.download_policy == "full" { Style::Signal } else { Style::Plain }, color));
        }
        _ => {
            rows.push(section("STEP 6: CONFIRM", width, color));
            rows.extend(finish(vec![
                field("Model", single_line(&view.custom_url)),
                field("Context", single_line(&view.ctx)),
                field("Max RTT", format!("{} ms", view.max_rtt)),
                field("RAM offload", if view.ram_offload { "ON" } else { "OFF" }),
                field("Visibility", if view.listed { "Listed in lobby" } else { "Private code-only" }),
                field("Download", single_line(&view.download_policy)),
            ], width, color));
        }
    }
    let keys: &[&str] = if view.step >= 5 {
        &["[Enter] Create room", "[Esc] Back"]
    } else {
        &["[Enter] Next", "[Esc] Back"]
    };
    finalize_screen(rows, error, keys, width, height, color)
}

pub fn render_download_policy(mode_label: &str, width: u16, height: u16, notice: &str, color: bool) -> Vec<String> {
    let mut rows = vec![
        paint(&fit(&format!("PubliCompute / {}", mode_label.to_ascii_uppercase()), width.into()), Style::Plain, color),
        rule(width, color),
    ];
    rows.extend(message(&format!("Choose download policy for {mode_label}:"), width, Style::Plain, color));
    rows.push(String::new());
    rows.extend(message("[S] Only my assigned slice   (smaller disk footprint)", width, Style::Plain, color));
    rows.extend(message("[F] Full model (slice-first + background completion)", width, Style::Plain, color));
    finalize_screen(rows, notice, &["[S] Slice", "[F] Full (slice-first)", "[Esc] Back"], width, height, color)
}

pub fn render_room_panel(view: &RoomPanelView, width: u16, height: u16, notice: &str, color: bool) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / ROOM PANEL", width.into()), Style::Plain, color), rule(width, color)];
    rows.extend(finish(vec![
        field("Room", single_line(&view.room_id)),
        field("Model", single_line(&view.model)),
        field("Role", single_line(&view.role)),
        field("Limits", single_line(&view.limits)),
    ], width, color));
    if !view.queue.is_empty() {
        rows.extend(finish(vec![field("Queue", single_line(&view.queue))], width, color));
    }
    if !view.chains.is_empty() {
        rows.push(section("CHAINS", width, color));
        for c in &view.chains {
            rows.extend(message(&single_line(c), width, Style::Plain, color));
        }
    }
    if !view.members.is_empty() {
        rows.push(section("MEMBERS", width, color));
        for m in &view.members {
            rows.extend(message(&single_line(m), width, Style::Plain, color));
        }
    }
    if let Some(code) = &view.last_code {
        rows.extend(message(&format!("New invite code: {}", single_line(code)), width, Style::Signal, color));
    }
    if view.confirm_leave {
        rows.extend(message("Confirm leaving/deleting this room? Press [Y] to confirm, [N] to cancel.", width, Style::Warn, color));
    }
    finalize_screen(rows, notice, &["[T] Rotate code", "[L] Leave/Delete", "[R] Refresh", "[Esc] Back"], width, height, color)
}

pub fn render_disk_manager(view: &DiskView, width: u16, height: u16, notice: &str, color: bool) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / DOWNLOADED MODELS", width.into()), Style::Plain, color), rule(width, color)];
    rows.extend(finish(vec![field("Policy", single_line(&view.policy))], width, color));
    rows.push(String::new());
    rows.push(section("DOWNLOADED MODELS", width, color));
    if view.entries.is_empty() {
        rows.extend(message("No downloaded models yet.", width, Style::Dim, color));
    } else {
        for (i, entry) in view.entries.iter().enumerate() {
            let marker = if i == view.selected { ">" } else { " " };
            let style = if i == view.selected { Style::Signal } else { Style::Plain };
            rows.push(paint(&fit(&format!("{marker} {}", single_line(entry)), width.into()), style, color));
        }
    }
    finalize_screen(
        rows,
        notice,
        &["[C] Complete full", "[X] Delete", "[K] Keep", "[Up/Down] Select", "[Esc] Back"],
        width,
        height,
        color,
    )
}

pub fn render_logo(width: u16, color: bool) -> Vec<String> {
    logo(width, color, None)
}

// The site intro: the green block blinks three times in the middle of the
// screen (three 600 ms periods), then the name is written in steps.
pub const INTRO_BLINK: Duration = Duration::from_millis(1800);
pub const INTRO_REVEAL: Duration = Duration::from_millis(1200);
pub const INTRO: Duration = Duration::from_millis(1800 + 1200 + 500);

pub fn render_intro(width: u16, height: u16, color: bool, elapsed: Duration) -> Vec<String> {
    let (w, h) = (usize::from(width), usize::from(height));
    let Some(writing) = elapsed.checked_sub(INTRO_BLINK) else {
        // Two rows of one cell: about the tall, narrow shape of the site cursor.
        let on = elapsed.as_millis() % 600 < 300;
        let block = if on { paint("█", Style::Signal, color) } else { String::new() };
        return center(vec![block.clone(), block], 1, w, h);
    };
    let reveal = (writing.as_millis() * 600 / INTRO_REVEAL.as_millis()).min(600) as usize;
    center(logo(width, color, Some((reveal, true))), logo_cells(width), w, h)
}

// Visible width of logo(width): the space the name will take once written,
// so the logo does not move while it is revealed.
fn logo_cells(width: u16) -> usize {
    let width = usize::from(width);
    let mark = width >= 40;
    let block = width >= 16 + cells(LOGO[0]) + 1;
    let word = if block { cells(LOGO[0]) + 1 } else { cells(NAME) + 1 };
    if mark { 16 + word } else { word }.min(width)
}

fn center(lines: Vec<String>, cells: usize, w: usize, h: usize) -> Vec<String> {
    let top = h.saturating_sub(lines.len()) / 2;
    let pad = " ".repeat(w.saturating_sub(cells) / 2);
    let mut out = vec![String::new(); top];
    out.extend(lines.into_iter().map(|l| if l.is_empty() { l } else { format!("{pad}{l}") }));
    out
}

fn logo(width: u16, color: bool, intro: Option<(usize, bool)>) -> Vec<String> {
    let width = usize::from(width);
    let mark = width >= 40;
    let block = width >= 16 + cells(LOGO[0]) + 1;
    let word = if block { &LOGO[..] } else { &[NAME] };
    let word_width = cells(word[0]);
    let (shown, cursor) = intro.map_or((word_width, false), |(reveal, cursor)| {
        (reveal * word_width / 600, cursor && reveal < 600)
    });
    let word_top = if block { 1 } else if mark { 2 } else { 0 };
    let height = if mark { MARK.len() } else { 1 };
    (0..height).map(|y| {
        let mut line = String::new();
        if mark {
            line.push_str(&paint(&format!("{:<12}    ", MARK[y]), Style::Signal, color));
        }
        if let Some(row) = y.checked_sub(word_top).and_then(|i| word.get(i)) {
            let ink: String = row.chars().take(shown).collect();
            let show_cursor = cursor && y == word_top + usize::from(block);
            let prefix = if show_cursor { format!("{ink:<shown$}") } else { ink };
            line.push_str(&paint(&fit(&prefix, width.saturating_sub(if mark { 16 } else { 0 })), Style::Plain, color));
            if show_cursor && shown < width.saturating_sub(if mark { 16 } else { 0 }) {
                line.push_str(&paint("▍", Style::Signal, color));
            }
        }
        if !color {
            line.truncate(line.trim_end().len());
        }
        line
    }).collect()
}

pub fn chat_header(model: &str, width: u16, color: bool) -> Vec<String> {
    let mut rows = vec![paint(&fit("PubliCompute / CHAT", width.into()), Style::Plain, color), rule(width, color)];
    rows.extend(finish(vec![field("Model", model), Row("  /exit to quit".into(), Style::Dim)], width, color));
    rows
}

pub fn chat_prompt(color: bool) -> String {
    paint("> ", Style::Signal, color)
}

pub fn chat_eyes(width: u16, color: bool, elapsed: Option<Duration>) -> Vec<String> {
    if usize::from(width) < EYES_WIDTH {
        return Vec::new();
    }
    let (eyes, bulb) = match elapsed.map(|t| t.as_millis() % 13_000) {
        Some(1820..=2859 | 8580..=9619) => (EYES_CLOSED, false),
        Some(2860..=3899 | 7800..=8579) | None => (EYES_OPEN, false),
        Some(3900..=4939) => (EYES_RIGHT, false),
        Some(4940..=5979) => (EYES_LEFT, false),
        Some(5980..=7799) => (EYES_UP, true),
        _ => (EYES_BLANK, false),
    };
    let place = |line: &str, art_width: usize, style| {
        if line.is_empty() {
            String::new()
        } else {
            let margin = " ".repeat((usize::from(width) - art_width) / 2);
            format!("{margin}{}", paint(line, style, color))
        }
    };
    let mut rows = Vec::new();
    if elapsed.is_some() {
        rows.extend(BULB.map(|line| place(if bulb { line } else { "" }, 7, Style::Signal)));
    }
    rows.extend(eyes.map(|line| place(line, EYES_WIDTH, Style::Plain)));
    if elapsed.is_none() {
        while rows.last().is_some_and(String::is_empty) {
            rows.pop();
        }
    }
    rows
}

pub fn render_empty_chat(model: &str, width: u16, color: bool, elapsed: Option<Duration>) -> Vec<String> {
    let mut rows = chat_header(model, width, color);
    rows.push(String::new());
    rows.extend(chat_eyes(width, color, elapsed));
    rows.push(String::new());
    rows.push(if width >= 2 { chat_prompt(color) } else { fit(">", width.into()) });
    rows
}
