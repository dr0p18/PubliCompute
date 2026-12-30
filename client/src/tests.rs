use std::{
    io::{BufRead, BufReader, Read, Write},
    os::unix::net::{UnixListener, UnixStream},
    path::PathBuf,
    sync::mpsc,
    thread,
    time::Duration,
};

use serde_json::{json, Value};
use unicode_width::UnicodeWidthStr;

use crate::{
    command, command_with_uninstaller, follow_updates, render, run_uninstaller,
    sock::{self, Socket}, status::*, Cleanup, KeyCode, KeyEvent, KeyModifiers, Msg, Tui,
};

/// Fixture shaped like the agent's JSON status reply.
pub(crate) fn sample_json() -> Value {
    json!({
        "version": "0.1.0", "connected": true, "paused": false,
        "preference": {"mode": "idle", "revision": 3},
        "engine": "ready", "loaded_model": "qwen3.5-9b", "active_leases": 1, "chain_id": null,
        "gpu": {"name": "NVIDIA GeForce RTX 2080 SUPER", "vram_used_bytes": 6442450944u64,
                "vram_total_bytes": 8589934592u64, "temperature_celsius": 62},
        "contribution": {"effective_mode": "idle", "serving": "qwen3.5-9b", "in_chain": false, "free_seat": true,
                         "reason": "FREE_SEAT_REASON_OK", "stable_until": null, "revision": 3},
        "summary": {"days": 30, "free_value_mc": 1240, "free_chats": 86, "earned_mc": 310,
                    "service_seconds": 255600, "work_seconds": 32400, "balance_mc": 500}
    })
}

fn sample() -> Status {
    serde_json::from_value(sample_json()).unwrap()
}

fn with_reason(reason: &str, free_seat: bool) -> Status {
    let mut s = sample();
    let c = s.contribution.as_mut().unwrap();
    c.reason = format!("FREE_SEAT_REASON_{reason}");
    c.free_seat = free_seat;
    s
}

/// Measure cells after removing terminal styling and OSC sequences.
fn visible(line: &str) -> usize {
    let mut plain = String::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some(']') => {
                    chars.next();
                    while let Some(e) = chars.next() {
                        if e == '\x07' {
                            break;
                        }
                        if e == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {
                    for e in chars.by_ref() {
                        if e == 'm' {
                            break;
                        }
                    }
                }
            }
        } else {
            plain.push(c);
        }
    }
    plain.width()
}

#[test]
fn parses_status_reply() {
    let s = sample();
    assert!(s.connected && !s.paused);
    assert_eq!(s.preference.mode, "idle");
    assert_eq!(s.gpu.as_ref().unwrap().temperature_celsius, 62);
    assert_eq!(s.summary.as_ref().unwrap().free_chats, 86);
    assert!(s.chain_id.is_none());
}

#[test]
fn render_adapts_to_30_60_and_100_columns() {
    let mut s = sample();
    s.gpu.as_mut().unwrap().name = "測試測試測試測試測試測試測試測試 GPU".into();
    s.contribution.as_mut().unwrap().stable_until = Some(i64::MAX);
    s.chain_id = Some("a-very-long-chain-identifier-that-goes-on".into());
    for w in [30u16, 60, 100] {
        for color in [false, true] {
            let dashboard = render::render(&s, w, 40, 0, "I feel lucky enabled (full)", color);
            for key in ["[C]", "[W]", "[H]", "[D]", "[X]", "[P]", "[Q]"] {
                assert!(dashboard.iter().any(|line| line.contains(key)), "width {w}: missing {key} in {dashboard:?}");
            }
            let simple = render::render_dashboard_mode(&s, render::UiMode::Simple, None, w, 40, 0, "", color).rows;
            for key in ["[C]", "[W]", "[H]", "[X]", "[Q]"] {
                assert!(simple.iter().any(|line| line.contains(key)), "width {w}: missing {key} in {simple:?}");
            }
            let welcome_view = render::WelcomeView {
                hw: render::HardwareSummary::from_status(&s),
                warnings: &[],
                active_summary: None,
                in_room: false,
                ui_mode: render::UiMode::Simple,
                serve_url: None,
            };
            let settings_view = render::SettingsView {
                ui_mode: render::UiMode::Simple,
                download_policy: &s.download_policy,
                paused: s.paused,
                serve_url: None,
                in_room: false,
                status: &s,
            };
            let frames = [
                dashboard,
                simple,
                render::render_down(w, "cannot connect to /var/lib/publicompute/agent.sock: No such file", color),
                render::render_logo(w, color),
                render::render_intro(w, 40, color, Duration::from_millis(540)),
                render::render_intro(w, 40, color, Duration::from_millis(2400)),
                render::render_empty_chat("medium", w, color, None),
                render::render_empty_chat("medium", w, color, Some(Duration::from_secs(7))),
                render::render_welcome(&welcome_view, w, 40, "", color),
                render::render_settings(&settings_view, w, 40, "", color),
                render::render_lobby(&[], 0, false, "", w, 40, color),
                render::render_join_code("PC-ABCD-EFGH", "", w, 40, color),
                render::render_join_preview(&render::JoinPreviewView::default(), w, 40, false, "", color),
                render::render_download_policy("I feel lucky", w, 40, "", color),
            ];
            for line in frames.iter().flatten() {
                assert!(visible(line) <= w as usize, "width {w}: {line:?}");
                assert!(color || !line.contains('\x1b'), "{line:?}");
            }
        }
        let logo = render::render_logo(w, false);
        match w {
            30 => assert_eq!(logo, ["PubliCompute"]),
            60 => {
                assert_eq!(logo.len(), 6);
                assert!(logo[0].starts_with("█▀▀█    █▀▀█"));
                assert!(logo.iter().any(|line| line.contains("PubliCompute")));
            }
            100 => {
                assert_eq!(logo.len(), 6);
                assert!(logo[0].starts_with("█▀▀█    █▀▀█"));
                assert!(logo[1].width() > 60);
                assert!(!logo.iter().any(|line| line.contains("PubliCompute")));
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn render_uses_signal_for_indicators_and_keeps_warnings_visible() {
    let signal = "\x1b[38;2;198;255;61m";
    let mut s = sample();
    let active = render::render(&s, 60, 24, 0, "", true).join("\n");
    assert_eq!(active.matches(signal).count(), 1);
    assert!(active.contains(&format!("{signal}ONLINE\x1b[0m")));
    s.paused = true;
    let paused = render::render(&s, 60, 24, 0, "! command failed", true).join("\n");
    assert!(!paused.contains(signal));
    assert!(paused.contains("\x1b[1;38;2;255;255;255m  ! command failed"));
    assert!(render::chat_prompt(true).contains(signal));
}

#[test]
fn empty_chat_eyes_follow_the_site_cycle() {
    let frame = |ms| render::chat_eyes(60, true, Some(Duration::from_millis(ms)));
    assert!(frame(0).iter().all(String::is_empty));
    assert_ne!(frame(2000), frame(3000));
    assert_ne!(frame(4000), frame(5000));
    assert_eq!(frame(2000), frame(9000));
    assert_eq!(frame(0), frame(13_000));
    assert!(!frame(5000).join("").contains("198;255;61"));
    assert!(frame(7000).join("").contains("198;255;61"));
    assert_eq!(render::chat_eyes(60, true, None), frame(3000)[5..9]);
}

#[test]
fn render_fits_height_and_keeps_keys() {
    let lines = render::render(&sample(), 80, 6, 0, "", false);
    assert_eq!(lines.len(), 6);
    let footer = lines[4..].join(" ");
    assert!(footer.contains("[C] Chat") && footer.contains("[Q] Quit"), "{lines:?}");
    let notice = "downloading medium (20.8 GiB remaining), see publicompute status";
    let lines = render::render(&sample(), 80, 6, 0, notice, false);
    assert_eq!(lines.len(), 6);
    assert!(lines.iter().any(|line| line.trim() == notice));
}

#[test]
fn render_shows_usage_without_credits() {
    let text = render::render(&sample(), 80, 40, 0, "", false).join("\n");
    assert!(text.contains("LAST 30 DAYS"));
    assert!(text.contains("Free chats 86"));
    assert!(text.contains("In service 71 h"));
    assert!(text.contains("Working    9 h"));
    assert!(!text.contains("credits"));
    assert!(!text.contains(" mc"));
}

#[test]
fn custom_section_fits_and_shows_downloads() {
    let download = json!({
        "room_id": "download-room", "repo": "owner/private-model", "model_id": "custom-model",
        "bytes": 1_u64 << 30, "total_bytes": 4_u64 << 30
    });
    for width in [40, 80, 120] {
        let mut data = sample_json();
        let standard = render::render(&sample(), width, 40, 0, "", false);
        assert!(standard.iter().any(|row| row == "CARD"));
        assert!(!standard.iter().any(|row| row == "CUSTOM" || row.contains("members:")));

        data["contribution"]["effective_mode"] = json!("custom");
        data["contribution"]["room_id"] = json!("current-room");
        data["contribution"]["serving"] = json!("custom-model");
        let assert_custom = |data: &Value| {
            let status = serde_json::from_value(data.clone()).unwrap();
            let rows = render::render(&status, width, 40, 0, "", false);
            assert!(rows.iter().all(|row| visible(row) <= usize::from(width)), "{rows:?}");
            let custom = rows.iter().position(|row| row == "CUSTOM").unwrap();
            let card = rows.iter().position(|row| row == "CARD").unwrap();
            assert!(custom < card);
            assert!(rows[custom..card].iter().any(|row| row.trim() == "members: publicompute custom"));
            rows.join("\n")
        };
        let room = assert_custom(&data);
        assert!(room.contains("Room       current-room"));
        assert!(room.contains("Model      custom-model"));
        assert!(!room.contains("Download"));

        data["custom_download"] = download.clone();
        let dl = assert_custom(&data);
        assert!(dl.contains("Room       current-room"));
        assert!(dl.contains("Model      owner/private-model"));
        assert!(dl.contains("[███·······] 25% 1.0/4.0 GiB"), "{dl}");
        assert_eq!(dl.matches("Download").count(), 1);

        data["contribution"] = sample_json()["contribution"].clone();
        data["custom_download"]["repo"] = json!("");
        data["custom_download"]["total_bytes"] = json!(0);
        let unknown = assert_custom(&data);
        assert!(unknown.contains("Room       download-room"));
        assert!(unknown.contains("Model      custom-model"));
        assert!(unknown.contains("1.0 GiB (total unknown)"));
        assert!(!unknown.contains('%'));

        data["custom_download"] = Value::Null;
        let outside = serde_json::from_value(data).unwrap();
        assert_eq!(render::render(&outside, width, 40, 0, "", false), standard);
    }
}

#[test]
fn custom_section_shows_room_limits_only_when_the_agent_sends_them() {
    for width in [40, 80, 120] {
        let mut data = sample_json();
        data["contribution"]["effective_mode"] = json!("custom");
        data["contribution"]["room_id"] = json!("current-room");
        data["contribution"]["serving"] = json!("custom-model");
        let render_rows = |data: &Value| {
            let status = serde_json::from_value(data.clone()).unwrap();
            let rows = render::render(&status, width, 40, 0, "", false);
            assert!(rows.iter().all(|row| visible(row) <= usize::from(width)), "{rows:?}");
            rows.join("\n")
        };
        let without = render_rows(&data);
        assert!(!without.contains("Max RTT") && !without.contains("Estimate"));

        data["contribution"]["room_limits"] = json!({
            "locality": "IT-NORD", "max_rtt_ms": 90, "min_vram_gib": 12, "recommended_min_vram_gib": 9,
            "est_tok_s_one_user": 12.3, "est_tok_s_full": 7.5
        });
        let with = render_rows(&data);
        assert!(with.contains("IT-NORD") && with.contains("90 ms") && with.contains("12 GiB (recommended 9 GiB)"), "{with}");
        assert!(with.contains("12.3 tok/s") || with.contains("12.3"), "{with}");

        data["contribution"]["room_limits"] = json!({"max_rtt_ms": 60, "min_vram_gib": 0});
        let unknown = render_rows(&data);
        assert!(unknown.contains("0 GiB (recommended n/a)") && unknown.contains("Estimate: n/a") && !unknown.contains("Locality"), "{unknown}");
    }
}

#[test]
fn custom_room_is_online_only_with_a_free_seat() {
    let mut status = with_reason("NOT_PLACED", false);
    let contribution = status.contribution.as_mut().unwrap();
    contribution.effective_mode = "custom".into();
    contribution.room_id = Some("private-room".into());
    contribution.in_chain = true;
    for detail in ["Downloading the room model.", "The custom chain is preparing the model."] {
        status.contribution.as_mut().unwrap().detail = detail.into();
        assert_eq!(status_line(&status).1, Tone::Plain);
        let rows = render::render(&status, 80, 40, 0, "", false);
        assert!(!rows.iter().any(|row| row.trim_start().starts_with("ONLINE")));
    }

    let contribution = status.contribution.as_mut().unwrap();
    contribution.reason = "FREE_SEAT_REASON_OK".into();
    contribution.free_seat = true;
    contribution.detail = "Your card serves the room's model: you have a free seat.".into();
    assert_eq!(status_line(&status).1, Tone::Good);
    let rows = render::render(&status, 80, 40, 0, "", false);
    assert!(rows.iter().any(|row| row.trim_start().starts_with("ONLINE Custom room")));
}

#[test]
fn custom_room_uses_fallbacks_for_empty_room_and_model_names() {
    let mut status = with_reason("NOT_PLACED", false);
    let contribution = status.contribution.as_mut().unwrap();
    contribution.effective_mode = "custom".into();
    contribution.room_id = Some(String::new());
    contribution.serving = Some(String::new());
    assert_eq!(status_line(&status).0, "Custom room — Waiting for a private chain");
    let rows = render::render(&status, 80, 40, 0, "", false);
    assert!(rows.iter().any(|row| row.trim() == "Room       unknown"));
    assert!(rows.iter().any(|row| row.trim() == "Model      unknown"));
}

#[test]
fn dashboard_outside_a_room_keeps_the_standard_frame() {
    let rows = render::render(&sample(), 80, 40, 0, "", false);
    assert_eq!(rows, [
        "PubliCompute",
        &"─".repeat(80),
        "  ONLINE Free seat active on qwen3.5-9b",
        "",
        "CARD",
        "  GPU        NVIDIA GeForce RTX 2080 SUPER",
        "  VRAM       6.0 / 8.0 GiB  [████████··]",
        "  Temp       62 °C",
        "  Mode       Idle",
        "  Model      qwen3.5-9b",
        "  Chats      1 in progress",
        "  Chain      no",
        "",
        "LAST 30 DAYS",
        "  Free chats 86",
        "  In service 71 h",
        "  Working    9 h",
        "",
        "  Web UI: off (press [W] to open in browser)",
        "",
        "[C] Chat  [W] Web UI  [H] Home  [D] Models  [X] Settings  [P] Pause  [Q] Quit",
    ]);
}

fn cleanup_status() -> Status {
    let mut data = sample_json();
    data["pending_custom_cleanup"] = json!([
        {
            "model_fp": "a".repeat(64), "model_id": "custom-first", "repo": "owner/private-model",
            "room_id": "room-first", "bytes": 3_u64 << 29, "layer_start": 0, "layer_end": 8, "status": "pending"
        },
        {
            "model_fp": "b".repeat(64), "model_id": "custom-second", "repo": "",
            "room_id": "room-second", "bytes": 1_u64 << 30, "layer_start": 8, "layer_end": 16, "status": "pending"
        }
    ]);
    serde_json::from_value(data).unwrap()
}

#[test]
fn cleanup_banner_reserves_space_and_reports_visibility() {
    let status = cleanup_status();
    for width in [40, 80, 120] {
        let frame = render::render_dashboard(&status, width, 40, 0, "", false);
        assert_eq!(frame.cleanup_model_fp, Some(status.pending_custom_cleanup[0].model_fp.as_str()));
        assert!(frame.rows.iter().all(|row| visible(row) <= usize::from(width)));
        let banner = frame.rows.iter().position(|row| row.contains("Custom chain ended.")).unwrap();
        let keys = frame.rows.iter().position(|row| row.starts_with("[C] Chat")).unwrap();
        let prompt = frame.rows[banner..keys].iter().map(|row| row.trim()).collect::<Vec<_>>().join(" ");
        assert_eq!(prompt, "Custom chain ended. Delete 1.5 GiB downloaded for owner/private-model? [Y] delete [K] keep (+1 more)");

        let footer_height = (frame.rows.len() - banner) as u16;
        let short = render::render_dashboard(&status, width, footer_height + 1, 0, "", false);
        assert_eq!(short.cleanup_model_fp, frame.cleanup_model_fp);
        assert_eq!(&short.rows[1..], &frame.rows[banner..]);
        assert_eq!(short.rows[0], "PubliCompute");
        for height in [0, 1, footer_height - 1] {
            let hidden = render::render_dashboard(&status, width, height, 0, "", false);
            assert_eq!(hidden.cleanup_model_fp, None);
            assert!(!hidden.rows.iter().any(|row| row.contains("Custom chain ended.") || row.contains("[K] keep")));
        }
    }
}

#[test]
fn dashboard_escapes_socket_text_and_banner_model_fallback() {
    let mut status = cleanup_status();
    let entry = &mut status.pending_custom_cleanup[0];
    entry.repo.clear();
    entry.model_id = "private\nmodel\x1b".into();
    let contribution = status.contribution.as_mut().unwrap();
    contribution.effective_mode = "custom".into();
    contribution.detail = "waiting\nfor\tpeers".into();
    contribution.room_id = Some("room\x1b[2J\rnext".into());
    contribution.serving = Some("model\nnext".into());
    status.model_error = Some("model error\x07".into());
    status.gpu.as_mut().unwrap().name = "gpu\tname".into();
    status.chain_id = Some("chain\rname".into());
    let rows = render::render(&status, 120, 40, 0, "reply\ntext", false);
    assert!(rows.iter().all(|row| !row.chars().any(char::is_control)));
    let text = rows.join("\n");
    for escaped in [
        r"Waiting\nfor\tpeers", r"room\u{1b}[2J\rnext", r"model\nnext", r"private\nmodel\u{1b}?",
        r"model error\u{7}", r"gpu\tname", r"chain\rname", r"reply\ntext",
    ] {
        assert!(text.contains(escaped), "{escaped:?} missing in {text}");
    }
}

#[test]
fn render_down_text() {
    let text = render::render_down(120, "", false).join("\n");
    assert!(text.contains(sock::START));
}

fn line_of(s: &Status) -> String {
    status_line(s).0
}

#[test]
fn line_not_connected() {
    let mut s = sample();
    s.connected = false;
    assert_eq!(status_line(&s), ("Not connected to the coordinator — retrying".into(), Tone::Warn));
}

#[test]
fn line_quarantined_beats_pause() {
    let mut s = sample();
    s.engine = "quarantined".into();
    s.paused = true;
    assert_eq!(line_of(&s), "Engine stopped: the agent needs a restart");
}

#[test]
fn line_paused() {
    let mut s = sample();
    s.paused = true;
    assert_eq!(line_of(&s), "Paused — resume with [P]");
}

#[test]
fn line_busy_hot_and_other() {
    let mut s = with_reason("BUSY", false);
    assert_eq!(line_of(&s), "Card busy with another program — the free seat is suspended");
    s.gpu.as_mut().unwrap().temperature_celsius = 88;
    assert_eq!(line_of(&s), "Card hot (88 °C) — it resumes by itself");
}

#[test]
fn line_free_seat() {
    let mut s = with_reason("OK", true);
    assert_eq!(status_line(&s), ("Free seat active on qwen3.5-9b".into(), Tone::Good));
    s.contribution.as_mut().unwrap().in_chain = true;
    assert_eq!(line_of(&s), "Free seat active on qwen3.5-9b (in chain)");
}

#[test]
fn line_not_placed() {
    let mut s = with_reason("NOT_PLACED", false);
    assert_eq!(
        line_of(&s),
        "Serving qwen3.5-9b. The card was not placed in a chain"
    );
    s.contribution.as_mut().unwrap().detail =
        "this model is waiting for memory measurements before it can run in a chain".into();
    assert_eq!(
        status_line(&s),
        ("This model is waiting for memory measurements before it can run in a chain".into(), Tone::Plain)
    );
}

#[test]
fn line_new_reasons_prefer_coordinator_detail() {
    let mut s = with_reason("WAITING_PEERS", false);
    s.contribution.as_mut().unwrap().detail =
        "waiting for peers: 1 card(s) online in your region, a chain needs at least 2".into();
    assert_eq!(line_of(&s), "Waiting for peers: 1 card(s) online in your region, a chain needs at least 2");
    assert_eq!(line_of(&with_reason("WAITING_PEERS", false)), "Waiting for other cards to form a chain of qwen3.5-9b");
    assert_eq!(line_of(&with_reason("CHAIN_FULL", false)), "The chains of qwen3.5-9b are full — waiting for a seat");
    assert_eq!(
        line_of(&with_reason("NETWORK_BELOW_STANDARD", false)),
        "Network below the chain standard (100 Mbit/s each way, 60 ms)"
    );
    assert_eq!(line_of(&with_reason("VRAM_TOO_SMALL", false)), "This card cannot hold a stage of qwen3.5-9b");
    assert_eq!(
        line_of(&with_reason("NAT_BLOCKED", false)),
        "The router blocks incoming connections — the card cannot join a chain"
    );
    assert_eq!(
        line_of(&with_reason("INSUFFICIENT_RAM", false)),
        "Not enough RAM on this PC to run the first stage of qwen3.5-9b"
    );
}

#[test]
fn line_unknown_reason_uses_detail() {
    let mut s = with_reason("SOMETHING_NEW", false);
    assert_eq!(line_of(&s), "Serving qwen3.5-9b");
    s.contribution.as_mut().unwrap().detail = "a newer coordinator explains it".into();
    assert_eq!(line_of(&s), "A newer coordinator explains it");
}

#[test]
fn line_no_contribution_status() {
    let mut s = sample();
    s.contribution = None;
    assert_eq!(line_of(&s), "Serving qwen3.5-9b");
    s.loaded_model = None;
    assert_eq!(line_of(&s), "Idle — join a room or choose I feel lucky");
    s.preference.mode = "lucky".into();
    assert_eq!(line_of(&s), "I feel lucky — waiting for a chain missing a GPU");
}

#[test]
#[ignore = "prints the preview on demand"]
fn capture_ui_preview() {
    let mut active = sample();
    active.loaded_model = Some("qwen3.6-35b-a3b".into());
    active.contribution.as_mut().unwrap().serving = active.loaded_model.clone();
    active.contribution.as_mut().unwrap().in_chain = true;
    active.chain_id = Some("chain-012a".into());
    let mut lucky = active.clone();
    lucky.preference.mode = "lucky".into();
    lucky.loaded_model = None;
    lucky.active_leases = 0;
    lucky.chain_id = None;
    lucky.gpu.as_mut().unwrap().vram_used_bytes = 0;
    let contribution = lucky.contribution.as_mut().unwrap();
    contribution.serving = None;
    contribution.free_seat = false;
    contribution.in_chain = false;
    contribution.reason = String::new();
    let mut paused = active.clone();
    paused.paused = true;
    for width in [100, 60] {
        for (name, frame) in [
            ("SERVING", render::render(&active, width, 24, 0, "", false)),
            ("LUCKY", render::render(&lucky, width, 24, 0, "", false)),
            ("PAUSED", render::render(&paused, width, 24, 0, "", false)),
            ("EMPTY CHAT", render::render_empty_chat("qwen3.6-35b-a3b", width, false, None)),
            ("LOGO", render::render_logo(width, false)),
        ] {
            println!("# {width} COLUMNS / {name}\n\n{}\n", frame.join("\n"));
        }
    }
}


pub(crate) fn temp_socket(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("publicompute-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("agent.sock");
    let _ = std::fs::remove_file(&path);
    path
}

/// Reply to one socket connection and return the request line for assertions.
fn fake_agent(path: &PathBuf, reply: Value) -> mpsc::Receiver<Value> {
    let listener = UnixListener::bind(path).unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(s.try_clone().unwrap()).read_line(&mut line).unwrap();
        let _ = tx.send(serde_json::from_str(&line).unwrap());
        writeln!(s, "{reply}").unwrap();
    });
    rx
}

fn accept_request(listener: &UnixListener, op: &str) -> UnixStream {
    let (stream, _) = listener.accept().unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["op"], op);
    stream
}

#[test]
fn silent_follow_falls_back_to_status_and_reports_down_if_also_silent() {
    let path = temp_socket("silent-follow");
    let listener = UnixListener::bind(&path).unwrap();
    let server = thread::spawn(move || {
        let _follow = accept_request(&listener, "follow");
        let mut status = accept_request(&listener, "status");
        assert_eq!(status.read(&mut [0]).unwrap(), 0);
    });

    let mut events = Vec::new();
    assert!(follow_updates(&Socket::Explicit(path), Duration::from_millis(200), |event| {
        events.push(event);
        true
    }));
    assert!(matches!(events.as_slice(), [Msg::Down(why)] if why.contains("stopped sending")));
    server.join().unwrap();
}

#[test]
fn quiet_healthy_agent_keeps_panel_status_during_reconnect() {
    let path = temp_socket("quiet-healthy");
    let listener = UnixListener::bind(&path).unwrap();
    let server = thread::spawn(move || {
        let reply = json!({"ok": true, "status": sample_json()});
        let mut follow = accept_request(&listener, "follow");
        writeln!(follow, "{reply}").unwrap();
        let mut status = accept_request(&listener, "status");
        writeln!(status, "{reply}").unwrap();
        let mut next = accept_request(&listener, "follow");
        writeln!(next, "{reply}").unwrap();
    });

    let socket = Socket::Explicit(path);
    let silence = Duration::from_millis(200);
    let mut snapshots = Vec::new();
    let mut emit = |event| {
        let Msg::Status(status) = event else { panic!("healthy agent reported down") };
        snapshots.push(status);
        snapshots.len() < 3
    };
    assert!(follow_updates(&socket, silence, &mut emit));
    assert!(!follow_updates(&socket, silence, &mut emit));
    assert_eq!(snapshots.len(), 3);
    assert!(snapshots.iter().all(|status| status.connected && !status.paused));
    server.join().unwrap();
}

#[test]
fn follow_watchdog_resets_for_snapshots_but_not_for_invalid_lines() {
    let path = temp_socket("watchdog");
    let listener = UnixListener::bind(&path).unwrap();
    let (closed, wait) = mpsc::channel();
    let server = thread::spawn(move || {
        let reply = json!({"ok": true, "status": sample_json()});
        let mut follow = accept_request(&listener, "follow");
        for _ in 0..3 {
            writeln!(follow, "{reply}").unwrap();
            thread::sleep(Duration::from_millis(250));
        }
        let invalid = [
            json!({"ok": true, "status": {}}),
            json!({"status": sample_json()}),
            json!({"ok": true, "status": {"connected": true}}),
            json!({"ok": true, "status": {"paused": false}}),
        ];
        for reply in invalid.iter().cycle().take(8) {
            if writeln!(follow, "{reply}").is_err() {
                return;
            }
            if wait.recv_timeout(Duration::from_millis(100)).is_ok() {
                return;
            }
        }
        panic!("invalid lines kept the follower open");
    });

    let mut snapshots = 0;
    let result = sock::follow(&Socket::Explicit(path), Duration::from_millis(400), |_| {
        snapshots += 1;
        true
    });
    let _ = closed.send(());
    assert_eq!(snapshots, 3);
    assert!(result.unwrap_err().contains("stopped sending"));
    server.join().unwrap();
}

#[cfg(target_os = "linux")]
fn queued_listener(path: &std::path::Path) -> (UnixListener, UnixStream) {
    use rustix::net::{self, AddressFamily, SocketAddrUnix, SocketType};

    let listener = net::socket(AddressFamily::UNIX, SocketType::STREAM, None).unwrap();
    net::bind(&listener, &SocketAddrUnix::new(path).unwrap()).unwrap();
    net::listen(&listener, 0).unwrap();
    let queued = UnixStream::connect(path).unwrap();
    (UnixListener::from(listener), queued)
}

#[cfg(target_os = "linux")]
#[test]
fn status_times_out_if_the_listen_queue_stays_full() {
    let path = temp_socket("full-queue");
    let (_listener, _queued) = queued_listener(&path);
    let (done, wait) = mpsc::channel();
    let client = thread::spawn(move || {
        done.send(sock::get_status(&Socket::Explicit(path))).unwrap();
    });
    let err = wait.recv_timeout(Duration::from_secs(5)).unwrap().unwrap_err();
    assert!(err.contains("cannot connect") && err.contains("timed out"), "{err}");
    client.join().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn status_read_uses_only_the_time_left_after_connecting() {
    use rustix::event::{poll, PollFd, PollFlags, Timespec};

    let path = temp_socket("shared-budget");
    let (listener, _queued) = queued_listener(&path);
    let server = thread::spawn(move || {
        thread::sleep(Duration::from_secs(2));
        drop(listener.accept().unwrap());
        let mut fds = [PollFd::new(&listener, PollFlags::IN)];
        let timeout = Timespec::try_from(Duration::from_secs(3)).unwrap();
        assert_ne!(poll(&mut fds, Some(&timeout)).unwrap(), 0, "status did not connect");
        let mut status = accept_request(&listener, "status");
        assert_eq!(status.read(&mut [0]).unwrap(), 0);
    });

    let start = std::time::Instant::now();
    assert!(sock::get_status(&Socket::Explicit(path)).is_err());
    let elapsed = start.elapsed();
    assert!(elapsed >= Duration::from_secs(2) && elapsed < Duration::from_millis(4500), "{elapsed:?}");
    server.join().unwrap();
}

#[test]
fn command_status_and_json() {
    let p = temp_socket("status");
    let rx = fake_agent(&p, json!({"ok": true, "status": sample_json()}));
    let out = command(&Socket::Explicit(p.clone()), &["status".into()]).unwrap();
    assert_eq!(rx.recv().unwrap(), json!({"op": "status"}));
    assert_eq!(out, "Free seat active on qwen3.5-9b");

    let p = temp_socket("status-json");
    fake_agent(&p, json!({"ok": true, "status": sample_json()}));
    let out = command(&Socket::Explicit(p.clone()), &["status".into(), "--json".into()]).unwrap();
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["gpu"]["temperature_celsius"], 62);
}

#[test]
fn blocked_agent_displays_update_reason_in_status_and_dashboard() {
    let mut status = sample_json();
    status["connected"] = json!(false);
    status["engine"] = json!("blocked");
    status["gpu_lost"] = json!(true);
    status["update_required"] = json!("the coordinator requires agent version 0.6.0");
    let expected = "Update required: the coordinator requires agent version 0.6.0 — run publicompute update";
    for (name, args) in [("blocked-default", vec![]), ("blocked-status", vec!["status".into()])] {
        let p = temp_socket(name);
        let rx = fake_agent(&p, json!({"ok": true, "status": status}));
        assert_eq!(command(&Socket::Explicit(p), &args).unwrap(), format!("! {expected}"));
        assert_eq!(rx.recv().unwrap(), json!({"op":"status"}));
    }
    let p = temp_socket("blocked-start");
    fake_agent(&p, json!({"ok": true, "status": status}));
    assert_eq!(command(&Socket::Explicit(p), &["start".into()]).unwrap_err(), expected);
    let status = serde_json::from_value(status).unwrap();
    let rows = render::render(&status, 100, 30, 0, "", false);
    assert!(rows.iter().any(|row| row.trim() == format!("! {expected}")), "{rows:?}");
}

#[test]
fn an_available_update_is_shown_in_status_and_dashboard_but_not_for_a_blocked_agent() {
    let mut status = sample_json();
    status["update_available"] = json!("0.5.0");
    let expected = "Update available: 0.5.0 — run publicompute update";
    let p = temp_socket("update-available");
    fake_agent(&p, json!({"ok": true, "status": status}));
    let out = command(&Socket::Explicit(p), &["status".into()]).unwrap();
    assert!(out.lines().any(|line| line == expected), "{out}");
    let parsed: Status = serde_json::from_value(status.clone()).unwrap();
    let rows = render::render(&parsed, 100, 30, 0, "", false);
    assert!(rows.iter().any(|row| row.trim() == expected), "{rows:?}");

    status["update_required"] = json!("the coordinator requires agent version 0.5.0");
    let blocked: Status = serde_json::from_value(status).unwrap();
    assert_eq!(blocked.update_available_line(), None);
}

#[test]
fn command_rejects_removed_legacy_commands() {
    let path = temp_socket("legacy");
    for removed in ["farm", "login", "logout", "use", "free"] {
        let err = command(&Socket::Explicit(path.clone()), &[removed.into()]).unwrap_err();
        assert!(err.starts_with("unknown command"), "{removed}: {err}");
        assert!(err.contains(" | lucky ["), "{removed}: {err}");
        assert!(!err.contains("login") && !err.contains("logout") && !err.contains(" | free ["), "{err}");
    }
}

/// Serve one reply per connection, in order: pause and start ask for the
/// status before changing it.
pub(crate) fn fake_agent_seq(path: &PathBuf, replies: Vec<Value>) -> mpsc::Receiver<Value> {
    let listener = UnixListener::bind(path).unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for reply in replies {
            let (mut s, _) = listener.accept().unwrap();
            let mut line = String::new();
            BufReader::new(s.try_clone().unwrap()).read_line(&mut line).unwrap();
            let _ = tx.send(serde_json::from_str(&line).unwrap());
            writeln!(s, "{reply}").unwrap();
        }
    });
    rx
}

#[test]
fn cleanup_keys_ignore_hidden_banner_and_non_dashboard_screens() {
    let dir = tempfile::tempdir().unwrap();
    let socket = Socket::Explicit(dir.path().join("agent.sock"));
    let (tx, _) = mpsc::channel();
    let status = cleanup_status();
    let mut tui = Tui { status: Some(status.clone()), screen: crate::Screen::Dashboard, screen_initialized: true, ..Tui::default() };
    let key = |c| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
    let hidden = render::render_dashboard(&status, 40, 1, 0, "", false);
    for c in ['y', 'Y', 'k', 'K'] {
        tui.key(&socket, &tx, key(c), hidden.cleanup_model_fp);
    }
    assert!(tui.cleaning.is_none());
    assert!(tui.notice.is_empty());

    tui.screen = crate::Screen::WelcomeChoice;
    let shown = render::render_dashboard(&status, 80, 24, 0, "", false);
    assert!(shown.cleanup_model_fp.is_some());
    for c in ['y', 'Y', 'k', 'K'] {
        tui.key(&socket, &tx, key(c), shown.cleanup_model_fp);
    }
    assert!(tui.cleaning.is_none());
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));
    tui.screen = crate::Screen::Dashboard;
    tui.key(&socket, &tx, KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL), shown.cleanup_model_fp);
    assert!(tui.cleaning.is_none());
}

#[test]
fn cleanup_keys_send_the_drawn_fingerprint_and_lock_through_completion() {
    for (key, action, start, done) in [
        ('Y', "delete", "Deleting custom files…", "Deleted custom files. Freed 1.5 GiB."),
        ('k', "keep", "Keeping custom files…", "Kept custom files."),
    ] {
        let path = temp_socket(action);
        let requests = fake_agent_seq(&path, vec![
            json!({"ok": true, "freed_bytes": 3_u64 << 29}),
            json!({"ok": true, "status": sample_json()}),
        ]);
        let socket = Socket::Explicit(path);
        let (tx, events) = mpsc::channel();
        let status = cleanup_status();
        let shown = render::render_dashboard(&status, 80, 24, 0, "", false);
        let fp = shown.cleanup_model_fp.unwrap();
        let mut tui = Tui { status: Some(status.clone()), ..Tui::default() };
        tui.key(&socket, &tx, KeyEvent::new(KeyCode::Char(key), KeyModifiers::NONE), Some(fp));
        assert_eq!(tui.notice, start);
        assert_eq!(tui.cleaning.as_deref(), Some(fp));
        assert_eq!(requests.recv_timeout(Duration::from_secs(2)).unwrap(),
            json!({"op":"custom_clean", "action":action, "model_fp":fp}));

        let Msg::Cleaned(cleanup, result) = events.recv_timeout(Duration::from_secs(2)).unwrap() else {
            panic!("expected cleanup completion");
        };
        tui.status.as_mut().unwrap().pending_custom_cleanup.swap(0, 1);
        let next_fp = &status.pending_custom_cleanup[1].model_fp;
        for repeated in ['y', 'Y', 'k', 'K'] {
            tui.key(&socket, &tx, KeyEvent::new(KeyCode::Char(repeated), KeyModifiers::NONE), Some(next_fp));
        }
        assert_eq!(tui.cleaning.as_deref(), Some(fp));
        assert_eq!(tui.notice, start);
        tui.cleaned(&socket, &tx, cleanup, result);
        assert!(tui.cleaning.is_none());
        assert_eq!(tui.notice, done);
        let pending = &tui.status.as_ref().unwrap().pending_custom_cleanup;
        assert_eq!(pending.len(), 1);
        assert_eq!(&pending[0].model_fp, next_fp);
        assert_eq!(requests.recv_timeout(Duration::from_secs(2)).unwrap(), json!({"op":"status"}));
        let Msg::Refreshed(generation, status) = events.recv_timeout(Duration::from_secs(2)).unwrap() else {
            panic!("expected a fresh status");
        };
        assert_eq!(generation, tui.status_generation);
        tui.set_status(status);
        assert!(tui.status.unwrap().pending_custom_cleanup.is_empty());
        assert_eq!(tui.notice, done);
    }
}

#[test]
fn cleanup_completion_preserves_errors_and_marks_delete_timeout_uncertain() {
    use sock::RequestError;

    let dir = tempfile::tempdir().unwrap();
    let socket = Socket::Explicit(dir.path().join("agent.sock"));
    let (tx, _) = mpsc::channel();
    for (action, error, expected) in [
        (Cleanup::Delete, RequestError::Refused { code: "stage_active".into(), text: "stage is active".into() },
            "! stage_active: stage is active"),
        (Cleanup::Keep, RequestError::Refused { code: "not_found".into(), text: "entry not found".into() },
            "! not_found: entry not found"),
        (Cleanup::Delete, RequestError::Transport("the agent closed the connection".into()),
            "! the agent closed the connection"),
        (Cleanup::Delete, RequestError::Timeout,
            "! Deletion outcome is uncertain: the agent request timed out after 60 s."),
        (Cleanup::Keep, RequestError::Timeout, "! the agent request timed out"),
    ] {
        let status = cleanup_status();
        let mut tui = Tui {
            cleaning: Some(status.pending_custom_cleanup[0].model_fp.clone()),
            status: Some(status),
            ..Tui::default()
        };
        tui.cleaned(&socket, &tx, action, Err(error));
        assert!(tui.cleaning.is_none());
        assert!(tui.notice.starts_with(expected), "{}", tui.notice);
        assert_eq!(tui.status.unwrap().pending_custom_cleanup.len(), 2);
    }
}

#[test]
fn disconnect_clears_pending_switch_state() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("agent.sock");
    let listener = UnixListener::bind(&path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let socket = Socket::Explicit(path);
    let (tx, _) = mpsc::channel();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let mut tui = Tui {
        status: Some(sample()),
        status_generation: 1,
        screen: crate::Screen::Dashboard,
        screen_initialized: true,
        ..Tui::default()
    };
    tui.clear_status();
    assert!(tui.status.is_none());
    assert_eq!(tui.status_generation, 2);

    assert!(!tui.key(&socket, &tx, key(KeyCode::Char('Q')), None));
    assert!(tui.confirm_quit);
    assert!(tui.notice.contains("Enter"), "{}", tui.notice);
    assert!(tui.key(&socket, &tx, key(KeyCode::Enter), None));
    assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
}

#[test]
fn quit_requires_enter_confirmation_except_ctrl_c() {
    let dir = tempfile::tempdir().unwrap();
    let socket = Socket::Explicit(dir.path().join("agent.sock"));
    let (tx, _) = mpsc::channel();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let mut tui = Tui::default();
    tui.set_status(sample());

    // Dashboard: Q asks for confirmation, N cancels cleanly, Q + Enter exits.
    assert!(!tui.key(&socket, &tx, key(KeyCode::Char('q')), None));
    assert!(tui.confirm_quit);
    assert!(tui.notice.contains("Enter"), "{}", tui.notice);
    assert!(!tui.key(&socket, &tx, key(KeyCode::Char('n')), None));
    assert!(!tui.confirm_quit);
    assert!(tui.notice.is_empty());

    assert!(!tui.key(&socket, &tx, key(KeyCode::Char('q')), None));
    assert!(tui.confirm_quit);
    assert!(tui.key(&socket, &tx, key(KeyCode::Enter), None));

    // Home: Q asks for confirmation, Esc cancels without leaving Home, Ctrl+C exits immediately.
    let mut tui = Tui { screen: crate::Screen::WelcomeChoice, screen_initialized: true, status: Some(sample()), ..Tui::default() };
    assert!(!tui.key(&socket, &tx, key(KeyCode::Char('q')), None));
    assert!(tui.confirm_quit);
    assert!(tui.notice.contains("Enter"), "{}", tui.notice);
    assert!(!tui.key(&socket, &tx, key(KeyCode::Esc), None));
    assert!(!tui.confirm_quit);
    assert!(tui.notice.is_empty());
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));

    assert!(tui.key(&socket, &tx, KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL), None));
}

#[test]
fn home_and_settings_navigation_work_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let socket = Socket::Explicit(dir.path().join("agent.sock"));
    let (tx, _) = mpsc::channel();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let mut tui = Tui::default();
    let mut status = sample();
    status.contribution.as_mut().unwrap().effective_mode = "custom".into();
    tui.set_status(status);
    assert!(matches!(tui.screen, crate::Screen::Dashboard));

    // [M] and [H] jump directly to Home even when inside a room.
    tui.key(&socket, &tx, key(KeyCode::Char('m')), None);
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));
    tui.key(&socket, &tx, key(KeyCode::Char('d')), None);
    assert!(matches!(tui.screen, crate::Screen::Dashboard));
    tui.key(&socket, &tx, key(KeyCode::Char('h')), None);
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));

    // [X] opens Settings and [Esc] returns to Home.
    tui.key(&socket, &tx, key(KeyCode::Char('x')), None);
    assert!(matches!(tui.screen, crate::Screen::Settings));
    tui.key(&socket, &tx, key(KeyCode::Esc), None);
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));

    // [5] opens Downloaded models and [Esc] returns to Home.
    tui.key(&socket, &tx, key(KeyCode::Char('5')), None);
    assert!(matches!(tui.screen, crate::Screen::DiskManager { back: crate::ReturnScreen::Home, .. }));
    tui.key(&socket, &tx, key(KeyCode::Esc), None);
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));

    // [6] stays on Home and sets a browser-opening notice without exposing the URL.
    tui.key(&socket, &tx, key(KeyCode::Char('6')), None);
    assert!(matches!(tui.screen, crate::Screen::WelcomeChoice));
    assert!(!tui.notice.is_empty(), "expected non-empty notice");
    assert!(!tui.notice.contains("ko-fi.com"), "notice should not expose URL: {}", tui.notice);

    // [X] from Dashboard returns to Dashboard.
    tui.key(&socket, &tx, key(KeyCode::Char('d')), None);
    tui.key(&socket, &tx, key(KeyCode::Char('x')), None);
    assert!(matches!(tui.screen, crate::Screen::Settings));
    tui.key(&socket, &tx, key(KeyCode::Esc), None);
    assert!(matches!(tui.screen, crate::Screen::Dashboard));
}

#[test]
fn new_tui_screens_fit_40_80_120_and_show_official_badge_lucky_and_background_download() {
    let mut status = sample();
    status.preference.mode = "lucky".into();
    let c = status.contribution.as_mut().unwrap();
    c.effective_mode = "lucky".into();
    c.free_seat = false;
    c.reason = String::new();
    status.background_download = Some(BackgroundDownload {
        model_id: "qwen4-35b-a3b".into(),
        bytes: 10 << 30,
        total_bytes: 34 << 30,
        paused_for_inference: true,
    });
    assert!(status_line(&status).0.contains("I feel lucky"));
    assert!(status_text(&status, 0).contains("paused during inference"));

    let hw = render::HardwareSummary::from_status(&status);
    let lobby_items = vec![render::LobbyItem {
        id: "cr_open".into(),
        model: "qwen4-35b-a3b".into(),
        region: "EU".into(),
        status: "chain -1 (ready!)".into(),
        missing: "1 GPU".into(),
        vram_ram: "12 GiB + RAM".into(),
        est_tok_s: "~24.0 tok/s".into(),
        note: "fast eu node".into(),
        official: true,
    }];
    let preview = render::JoinPreviewView {
        room_id: "cr_open".into(),
        model: "Qwen4-35B-A3B".into(),
        arch: "qwen4exp".into(),
        license: "Apache 2.0".into(),
        ctx: "65536 tokens".into(),
        memory_mode: "VRAM + RAM offload".into(),
        room_status: "0 active, 1 queued — forms chain now!".into(),
        forms_chain_now: true,
        slice_text: "layers 20-39 (tail)".into(),
        size_text: "~10.4 GiB slice / ~20.8 GiB full".into(),
        hw_check: "12 GiB VRAM (ok)".into(),
        net_check: "26 ms (limit 60 ms), 300 Mbit/s".into(),
        estimate: "~24.5 tok/s (1 user) / ~18.2 tok/s (full)".into(),
        responsibility: "Members are responsible for the license.".into(),
    };
    let wizard = render::WizardView {
        step: 0,
        listed: true,
        lobby_note: "EU team".into(),
        ctx: "64k".into(),
        max_rtt: 60,
        ram_offload: true,
        download_policy: "full".into(),
        ..Default::default()
    };
    let disk = render::DiskView {
        policy: "full".into(),
        entries: vec![
            "[FULL] org/full-model  10.4 GiB  active".into(),
            "[SLICE layers 0-8] org/repo  1.5 GiB  pending".into(),
        ],
        selected: 0,
    };
    let room_panel = render::RoomPanelView {
        room_id: "cr_open".into(),
        model: "qwen4-35b-a3b".into(),
        role: "creator".into(),
        limits: "max_rtt=60ms".into(),
        chains: vec!["ch-1 [EU]: ready (1/4 seats)".into()],
        queue: "1 member (1 card)".into(),
        members: vec!["node-1 (creator) (you)".into()],
        last_code: Some("PC-ABCD-EFGH".into()),
        confirm_leave: true,
    };

    for width in [40u16, 80, 120] {
        let dash = render::render(&status, width, 40, 0, "", false);
        let dash_joined = dash.iter().flat_map(|r| r.split_whitespace()).collect::<Vec<_>>().join(" ");
        assert!(dash_joined.contains("I feel lucky"), "width {width}: {dash:?}");
        assert!(dash_joined.contains("paused during inference"), "width {width}: {dash:?}");

        let welcome_view = render::WelcomeView {
            hw: hw.clone(),
            warnings: &[],
            active_summary: Some("qwen4-35b-a3b (Ready)"),
            in_room: true,
            ui_mode: render::UiMode::Simple,
            serve_url: Some("http://127.0.0.1:8421/ui"),
        };
        let welcome = render::render_welcome(&welcome_view, width, 24, "", false);
        let welcome_joined = welcome.join("\n");
        assert!(welcome_joined.contains("[1] Browse lobby") && welcome_joined.contains("[4] I feel lucky"), "{welcome_joined}");
        assert!(welcome_joined.contains("[5] Downloaded models"), "{welcome_joined}");
        assert!(welcome_joined.contains("[6] Support / Donate"), "{welcome_joined}");
        assert!(!welcome_joined.contains("ko-fi.com"), "Home should hide donate URL: {welcome_joined}");
        assert!(welcome_joined.contains("[1-6] Choose"), "{welcome_joined}");
        assert!(!welcome_joined.contains("Qwen4 public"), "{welcome_joined}");

        let lobby = render::render_lobby(&lobby_items, 0, false, "", width, 24, false);
        assert!(lobby.iter().any(|r| r.contains("[OFFICIAL]")), "width {width}: {lobby:?}");

        let mut room_status = status.clone();
        room_status.contribution.as_mut().unwrap().effective_mode = "custom".into();
        let room_dash = render::render(&room_status, width, 40, 0, "", false);
        assert!(room_dash.iter().any(|r| r.contains("[R] Room")), "width {width}: {room_dash:?}");
        assert!(!dash.iter().any(|r| r.contains("[R] Room")), "width {width}: {dash:?}");

        let simple_dash = render::render_dashboard_mode(
            &room_status, render::UiMode::Simple, Some("http://127.0.0.1:8421/ui"), width, 24, 0, "", false,
        ).rows;
        assert!(simple_dash.iter().any(|r| r.contains("[ON]")), "width {width}: {simple_dash:?}");

        let settings_view = render::SettingsView {
            ui_mode: render::UiMode::Expert,
            download_policy: "full",
            paused: false,
            serve_url: Some("http://127.0.0.1:8421/ui"),
            in_room: true,
            status: &room_status,
        };
        let settings = render::render_settings(&settings_view, width, 30, "", false);
        let disk_rows = render::render_disk_manager(&disk, width, 24, "", false);
        let disk_joined = disk_rows.join("\n");
        assert!(disk_joined.contains("[FULL]") && disk_joined.contains("[SLICE layers 0-8]"), "{disk_joined}");

        for screen in [
            dash,
            room_dash,
            simple_dash,
            welcome,
            settings,
            lobby,
            render::render_join_code("PC-ABCD-EFGH", "", width, 24, false),
            render::render_join_preview(&preview, width, 30, false, "", false),
            render::render_new_chain_wizard(&wizard, width, 24, "", false),
            render::render_download_policy("I feel lucky", width, 24, "", false),
            render::render_room_panel(&room_panel, width, 30, "", false),
            disk_rows,
        ] {
            assert!(screen.iter().all(|row| visible(row) <= usize::from(width)), "width {width}: {screen:?}");
        }
    }
}

#[test]
fn readiness_warnings_and_tok_s_format_behave_as_specified() {
    let mut s = sample();
    assert!(s.readiness_warnings().is_empty());

    s.gpu = None;
    s.network = Some(Network {
        download_bits_per_sec: 45_000_000,
        upload_bits_per_sec: 120_000_000,
        bandwidth_measured_at: Some(100),
        coordinator_rtt_micros: Some(85_000),
    });
    let w = s.readiness_warnings();
    assert_eq!(w.len(), 3, "{w:?}");
    assert!(w[0].contains("GPU unavailable"));
    assert!(w[1].contains("45/120 Mbit/s"));
    assert!(w[2].contains("85 ms"));

    let equal = RoomLimits { est_tok_s_one_user: 12.0, est_tok_s_full: 12.02, ..Default::default() };
    assert_eq!(equal.estimate_text(), "12.0 tok/s per user");
    let diff = RoomLimits { est_tok_s_one_user: 24.5, est_tok_s_full: 10.2, ..Default::default() };
    assert_eq!(diff.estimate_text(), "24.5 tok/s solo, 10.2 tok/s per user when full");
}

fn status_with_pause(paused: bool) -> Value {
    let mut v = sample_json();
    v["paused"] = json!(paused);
    json!({"ok": true, "status": v})
}

#[test]
fn command_pause_and_start() {
    let p = temp_socket("pause");
    let rx = fake_agent_seq(&p, vec![status_with_pause(false), json!({"ok": true})]);
    assert_eq!(command(&Socket::Explicit(p.clone()), &["pause".into()]).unwrap(), "paused");
    assert_eq!(rx.recv().unwrap(), json!({"op": "status"}));
    assert_eq!(rx.recv().unwrap(), json!({"op": "pause", "active": true}));

    let p = temp_socket("start");
    let rx = fake_agent_seq(&p, vec![status_with_pause(true), json!({"ok": true})]);
    assert_eq!(command(&Socket::Explicit(p.clone()), &["start".into()]).unwrap(), "started");
    assert_eq!(rx.recv().unwrap(), json!({"op": "status"}));
    assert_eq!(rx.recv().unwrap(), json!({"op": "pause", "active": false}));
}

#[test]
fn command_pause_and_start_already_there() {
    let p = temp_socket("pause-again");
    let rx = fake_agent_seq(&p, vec![status_with_pause(true), json!({"ok": true})]);
    let out = command(&Socket::Explicit(p.clone()), &["pause".into()]).unwrap();
    assert!(out.starts_with("already paused") && out.contains("publicompute start"));
    assert_eq!(rx.recv().unwrap(), json!({"op": "status"}));
    assert_eq!(rx.recv().unwrap(), json!({"op": "pause", "active": true}));

    let p = temp_socket("start-again");
    fake_agent_seq(&p, vec![status_with_pause(false)]);
    let out = command(&Socket::Explicit(p.clone()), &["start".into()]).unwrap();
    assert!(out.starts_with("already running") && out.contains("publicompute pause"));
}

#[test]
fn messages_without_agent() {
    use std::io::ErrorKind;
    let path = PathBuf::from("/run/publicompute-agent/agent.sock");
    for kind in [ErrorKind::NotFound, ErrorKind::ConnectionRefused] {
        assert!(sock::connect_error(&path, &kind.into(), false).contains("curl -fsSL https://publicompute.com/install.sh | sh"));
        assert!(sock::connect_error(&path, &kind.into(), true).contains("sudo systemctl start publicompute-agent"));
    }
    let permission = sock::connect_error(&path, &ErrorKind::PermissionDenied.into(), true);
    assert!(permission.contains("publicompute-agent group") && permission.contains("log out and back in"));
    assert!(command(&Socket::Explicit(temp_socket("none")), &["status".into()]).is_err());
}

#[test]
fn gpu_lost_message_at_40_80_120_columns() {
    let mut value = sample_json();
    value["gpu_lost"] = true.into();
    value["connected"] = false.into();
    let s: Status = serde_json::from_value(value).unwrap();
    assert_eq!(status_line(&s), (GPU_LOST.into(), Tone::Warn));
    for width in [40, 80, 120] {
        let lines = render::render(&s, width, 40, 0, "", false);
        assert!(lines.iter().all(|line| visible(line) <= width as usize));
        let text = lines.iter().flat_map(|line| line.split_whitespace()).collect::<Vec<_>>().join(" ");
        assert!(text.contains(GPU_LOST), "{text}");
    }
}

#[test]
fn uninstall_without_agent_still_runs_script() {
    use std::{fs, process::Command};
    let socket = temp_socket("uninstall");
    let dir = socket.parent().unwrap();
    let script = dir.join("uninstall.sh");
    fs::write(&script, "test \"$1\" = --keep-models && printf done > \"$2\"\n").unwrap();
    let marker = dir.join("ran");
    let mut script_command = Command::new("sh");
    script_command.arg(&script);
    let args = ["uninstall".into(), "--keep-models".into()];
    command_with_uninstaller(&Socket::Explicit(socket.clone()), &args, |args| {
        let mut args = args.to_vec();
        args.push(marker.to_string_lossy().into_owned());
        run_uninstaller(&mut script_command, &args)
    })
    .unwrap();
    assert_eq!(fs::read_to_string(&marker).unwrap(), "done");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn status_displays_network_and_checks_both_rates_and_age() {
    let mut status = sample();
    let original = status_line(&status).0;
    assert_eq!(status_text(&status, 1_000_000), original);

    let now = 1_000_000;
    status.network = Some(Network {
        download_bits_per_sec: 105_000_000,
        upload_bits_per_sec: 100_000_000,
        bandwidth_measured_at: Some(now - 8 * 86400),
        coordinator_rtt_micros: Some(14_200),
    });
    let measured = status_text(&status, now);
    assert!(measured.ends_with("network: 105.0/100.0 Mbit/s, 14.2 ms"));
    let warning = "chains: below the network standard (100 Mbit/s up and down)";
    assert!(status_text(&status, now + 1).ends_with(warning));

    status.network.as_mut().unwrap().download_bits_per_sec = 99_999_999;
    assert!(status_text(&status, now).ends_with(warning));
    status.network.as_mut().unwrap().download_bits_per_sec = 100_000_000;
    status.network.as_mut().unwrap().upload_bits_per_sec = 99_999_999;
    assert!(status_text(&status, now).ends_with(warning));
}

#[test]
fn version_accepts_an_agent_version_without_other_status_fields() {
    for alias in ["--version", "version"] {
        let path = temp_socket(alias);
        let received = fake_agent(&path, json!({"ok": true, "status": {"version": "0.8.1-beta"}}));
        assert_eq!(command(&Socket::Explicit(path), &[alias.into()]).unwrap(),
            concat!("publicompute ", env!("CARGO_PKG_VERSION"), "\npublicompute-agent 0.8.1-beta"));
        assert_eq!(received.recv().unwrap(), json!({"op": "status"}));
    }
}

#[test]
fn version_succeeds_without_an_agent() {
    let path = temp_socket("version-offline");
    assert_eq!(command(&Socket::Explicit(path), &["--version".into()]).unwrap(),
        concat!("publicompute ", env!("CARGO_PKG_VERSION")));
}

#[test]
fn status_displays_custom_download_progress() {
    let mut status = sample_json();
    status["custom_download"] = json!({
        "model_id": "custom-1",
        "repo": "org/repo",
        "room_id": "cr_1",
        "bytes": 1073741824_u64,
        "total_bytes": 2147483648_u64
    });
    let s: Status = serde_json::from_value(status).unwrap();
    let text = status_text(&s, 0);
    assert!(text.contains("custom download: custom-1 1.0/2.0 GiB"), "{text}");
    assert!(render::render(&s, 80, 30, 0, "", false).iter().any(|line| line.contains("50% 1.0/2.0 GiB")));
}

#[test]
fn status_text_and_tui_show_room_chains_and_queue_when_present() {
    let mut data = sample_json();
    data["contribution"]["effective_mode"] = json!("custom");
    data["contribution"]["room_id"] = json!("cr_multi");
    data["contribution"]["serving"] = json!("custom-1");
    data["contribution"]["detail"] = json!("Queued for another room chain.");

    let zero_status: Status = serde_json::from_value(data.clone()).unwrap();
    let zero_text = status_text(&zero_status, 0);
    assert!(!zero_text.contains("room chains:") && !zero_text.contains("room queue:"));
    let zero_rows = render::render(&zero_status, 80, 40, 0, "", false).join("\n");
    assert!(!zero_rows.contains("Chains     ") && !zero_rows.contains("Queue      "), "{zero_rows}");

    data["contribution"]["room_active_chains"] = json!(2);
    data["contribution"]["room_queue_position"] = json!(2);
    data["contribution"]["room_queue_size"] = json!(3);
    let status: Status = serde_json::from_value(data).unwrap();
    let text = status_text(&status, 0);
    assert!(text.contains("room chains: 2 active"), "{text}");
    assert!(text.contains("room queue: #2 of 3 in region"), "{text}");

    for width in [40, 80, 120] {
        let rows = render::render(&status, width, 40, 0, "", false);
        assert!(rows.iter().all(|row| visible(row) <= usize::from(width)), "{rows:?}");
        let rendered = rows.join("\n");
        assert!(rendered.contains("Chains") && rendered.contains("2 active"), "{rendered}");
        assert!(rendered.contains("Queue") && rendered.contains("#2 of 3"), "{rendered}");
    }
}

#[test]
fn wizard_step_3_shows_max_rtt_recommendation_without_clamping() {
    for rtt in [60u32, 120] {
        let view = render::WizardView {
            step: 2,
            max_rtt: rtt,
            ram_offload: true,
            ..Default::default()
        };
        let step3 = render::render_new_chain_wizard(&view, 80, 24, "", false).join("\n");
        assert!(
            step3.contains(&format!("Max RTT    {rtt} ms  (recommended: < 30 ms for best speed)")),
            "{step3}"
        );
        let confirm = render::WizardView { step: 5, ..view };
        let step6 = render::render_new_chain_wizard(&confirm, 80, 24, "", false).join("\n");
        assert!(step6.contains(&format!("Max RTT    {rtt} ms")), "{step6}");
        assert!(!step6.contains("recommended: < 30 ms"), "{step6}");
    }
}

#[test]
fn direct_p2p_blocked_surfaces_warning_in_status_and_dashboards() {
    let default_msg =
        "Direct P2P (UDP hole-punching) failed — relay data-plane is disabled, so this node cannot join Chains.";

    // Healthy status stays uncluttered.
    let healthy = sample();
    assert_eq!(healthy.direct_p2p_warning(), None);
    assert!(!status_text(&healthy, 0).contains("Direct P2P"));
    let healthy_dash = render::render(&healthy, 80, 40, 0, "", false).join("\n");
    assert!(!healthy_dash.contains("Direct P2P"));

    // Flag-based failure falls back to the UDP hole-punching message and beats active seat text.
    let mut blocked_json = sample_json();
    blocked_json["direct_p2p_blocked"] = json!(true);
    let blocked: Status = serde_json::from_value(blocked_json).unwrap();
    assert_eq!(status_line(&blocked), (default_msg.into(), Tone::Warn));
    let cli = status_text(&blocked, 0);
    assert!(cli.contains(&format!("! {default_msg}")), "{cli}");
    assert!(cli.lines().any(|line| line == "Direct P2P: blocked"), "{cli}");

    for ui_mode in [render::UiMode::Simple, render::UiMode::Expert] {
        let rows = render::render_dashboard_mode(&blocked, ui_mode, None, 100, 30, 0, "", false).rows;
        let joined = rows.iter().flat_map(|r| r.split_whitespace()).collect::<Vec<_>>().join(" ");
        assert!(joined.contains("UDP hole-punching"), "{ui_mode:?}: {joined}");
        assert!(rows.iter().any(|r| r.contains("Direct P2P") && r.contains("blocked")), "{ui_mode:?}: {rows:?}");
    }

    // `nat_class: "blocked"` with an explicit reason sanitizes control chars and preserves fatal precedence.
    let mut nat_json = sample_json();
    nat_json["nat_class"] = json!("blocked");
    nat_json["direct_p2p_reason"] = json!("UDP port blocked\ncheck router");
    let nat: Status = serde_json::from_value(nat_json.clone()).unwrap();
    assert_eq!(status_line(&nat), (r"UDP port blocked\ncheck router".into(), Tone::Warn));
    assert!(status_text(&nat, 0).contains("Direct P2P: blocked"), "{:?}", status_text(&nat, 0));

    nat_json["connected"] = json!(false);
    let offline: Status = serde_json::from_value(nat_json).unwrap();
    assert_eq!(status_line(&offline).0, "Not connected to the coordinator — retrying");
    let offline_cli = status_text(&offline, 0);
    assert!(offline_cli.contains(r"! Direct P2P: blocked — UDP port blocked\ncheck router"), "{offline_cli}");
    let offline_dash = render::render(&offline, 100, 30, 0, "", false).join("\n");
    assert!(offline_dash.contains(r"! Direct P2P: UDP port blocked\ncheck router"), "{offline_dash}");
}
