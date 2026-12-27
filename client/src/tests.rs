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
        "preference": {"mode": "use", "model": "qwen3.5-9b", "quant": "Q4_K_M", "revision": 3},
        "engine": "ready", "loaded_model": "qwen3.5-9b", "active_leases": 1, "chain_id": null,
        "gpu": {"name": "NVIDIA GeForce RTX 2080 SUPER", "vram_used_bytes": 6442450944u64,
                "vram_total_bytes": 8589934592u64, "temperature_celsius": 62},
        "contribution": {"effective_mode": "use", "serving": "qwen3.5-9b", "in_chain": false, "free_seat": true,
                         "reason": "FREE_SEAT_REASON_OK", "stable_until": null, "revision": 3},
        "summary": {"days": 30, "free_value_mc": 1240, "free_chats": 86, "earned_mc": 310,
                    "service_seconds": 255600, "work_seconds": 32400, "balance_mc": 500}
    })
}

fn sample() -> Status {
    serde_json::from_value(sample_json()).unwrap()
}

#[test]
fn tui_clears_the_switch_notice_only_after_the_requested_weights_are_loaded() {
    let mut status = sample_json();
    let mut pending = Some(sock::LocalModel {
        id: "qwen3.6-35b-a3b".into(), quant: "UD-Q4_K_XL".into(), weights_sha256: Some("cc".repeat(32)), state: None, loaded: false,
    });
    let mut notice = "switching to qwen3.6-35b-a3b".to_string();
    crate::clear_finished_switch(&serde_json::from_value(status.clone()).unwrap(), &mut pending, &mut notice);
    assert!(!notice.is_empty());

    status["loaded_model"] = json!("qwen3.6-35b-a3b");
    status["loaded_quant"] = json!("Q4_K_M");
    crate::clear_finished_switch(&serde_json::from_value(status.clone()).unwrap(), &mut pending, &mut notice);
    assert!(!notice.is_empty());

    status["loaded_quant"] = json!("UD-Q4_K_XL");
    status["weights_sha256"] = json!("bb".repeat(32));
    crate::clear_finished_switch(&serde_json::from_value(status.clone()).unwrap(), &mut pending, &mut notice);
    assert!(!notice.is_empty());

    status["weights_sha256"] = json!("cc".repeat(32));
    crate::clear_finished_switch(&serde_json::from_value(status).unwrap(), &mut pending, &mut notice);
    assert!(notice.is_empty());
    assert!(pending.is_none());
}

fn with_reason(reason: &str, free_seat: bool) -> Status {
    let mut s = sample();
    let c = s.contribution.as_mut().unwrap();
    c.reason = format!("FREE_SEAT_REASON_{reason}");
    c.free_seat = free_seat;
    s
}

/// Measure cells after removing terminal styling sequences.
fn visible(line: &str) -> usize {
    let mut plain = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for e in chars.by_ref() {
                if e == 'm' {
                    break;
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
    assert_eq!(s.preference.model.as_deref(), Some("qwen3.5-9b"));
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
            let dashboard = render::render(&s, w, 40, 0, "Use which model? [1] medium Q4_K_M [2] deepseek Q8_0", color);
            for key in ["[U]", "[F]", "[P]", "[C]", "[Q]"] {
                assert!(dashboard.iter().any(|line| line.contains(key)));
            }
            let frames = [
                dashboard,
                render::render_down(w, "cannot connect to /var/lib/publicompute/agent.sock: No such file", color),
                render::render_logo(w, color),
                render::render_intro(w, 40, color, Duration::from_millis(540)),
                render::render_intro(w, 40, color, Duration::from_millis(2400)),
                render::render_empty_chat("medium", w, color, None),
                render::render_empty_chat("medium", w, color, Some(Duration::from_secs(7))),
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
    assert_eq!(lines.last().unwrap(), "[U] use a model  [F] free card  [P] pause/resume  [C] chat link  [Q] quit");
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
fn custom_section_fits_and_only_shows_distinct_downloads() {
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
        data["download"] = json!({
            "id": "custom-model", "state": "downloading", "bytes": 1_u64 << 30, "total_bytes": 4_u64 << 30
        });
        let mirrored = assert_custom(&data);
        assert!(mirrored.contains("Room       current-room"));
        assert!(mirrored.contains("Model      owner/private-model"));
        assert!(mirrored.contains("[███·······] 25% 1.0/4.0 GiB"), "{mirrored}");
        assert_eq!(mirrored.matches("Download").count(), 1);
        assert!(!mirrored.contains("download:"), "{mirrored}");

        data["download"]["id"] = json!("standard-model");
        let distinct = assert_custom(&data);
        assert!(distinct.contains("download: standard-model 1.0/4.0 GiB"));
        assert!(distinct.contains("[███·······] 25% 1.0/4.0 GiB"));

        data["contribution"] = sample_json()["contribution"].clone();
        data["custom_download"]["repo"] = json!("");
        data["custom_download"]["total_bytes"] = json!(0);
        data["download"] = json!({
            "id": "custom-model", "state": "downloading", "bytes": 1_u64 << 30, "total_bytes": 0
        });
        let unknown = assert_custom(&data);
        assert!(unknown.contains("Room       download-room"));
        assert!(unknown.contains("Model      custom-model"));
        assert!(unknown.contains("1.0 GiB (total unknown)"));
        assert!(!unknown.contains('%') && !unknown.contains("download:"));

        data["custom_download"] = Value::Null;
        data["download"] = Value::Null;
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
        "  Model      qwen3.5-9b",
        "  Chats      1 in progress",
        "  Chain      no",
        "",
        "LAST 30 DAYS",
        "  Free chats 86",
        "  In service 71 h",
        "  Working    9 h",
        "",
        "[U] use a model  [F] free card  [P] pause/resume  [C] chat link  [Q] quit",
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
        let keys = frame.rows.iter().position(|row| row.starts_with("[U]")).unwrap();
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
fn line_warming_up() {
    assert_eq!(line_of(&with_reason("WARMING_UP", false)), "Starting qwen3.5-9b — free seat shortly");
}

#[test]
fn line_mode_free_chosen_and_automatic() {
    let mut s = with_reason("MODE_FREE", false);
    s.preference.mode = "free".into();
    assert_eq!(line_of(&s), "Free card — serving qwen3.5-9b");
    s.contribution.as_mut().unwrap().serving = None;
    assert_eq!(line_of(&s), "Free card — waiting for work");
    s.preference.mode = "use".into();
    assert_eq!(line_of(&s), "Free card (automatic) — back to use at the next chat on qwen3.5-9b");
}

#[test]
fn line_not_placed() {
    let mut s = with_reason("NOT_PLACED", false);
    s.preference.model = Some("qwen3.6-35b-a3b".into());
    assert_eq!(
        line_of(&s),
        "Serving qwen3.5-9b. The card was not placed in a chain of qwen3.6-35b-a3b"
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
fn line_unverified_quality_account_missing() {
    assert_eq!(line_of(&with_reason("UNVERIFIED", false)), "Serving, checks in progress — free seat after the first checks");
    assert_eq!(line_of(&with_reason("BELOW_QUALITY", false)), "Serving below the speed threshold — no free seat on qwen3.5-9b");
    assert_eq!(line_of(&with_reason("NO_ACCOUNT", false)), "Card without a linked user — link your user on the site");
    assert_eq!(line_of(&with_reason("MODEL_MISSING", false)), "qwen3.5-9b is not installed on this PC");
}

#[test]
fn line_no_contribution_status() {
    let mut s = sample();
    s.contribution = None;
    assert_eq!(line_of(&s), "Serving qwen3.5-9b");
}

#[test]
#[ignore = "prints the preview on demand"]
fn capture_ui_preview() {
    let mut active = sample();
    active.loaded_model = Some("qwen3.6-35b-a3b".into());
    active.contribution.as_mut().unwrap().serving = active.loaded_model.clone();
    active.contribution.as_mut().unwrap().in_chain = true;
    active.chain_id = Some("chain-012a".into());
    let mut free = active.clone();
    free.preference.mode = "free".into();
    free.loaded_model = None;
    free.active_leases = 0;
    free.chain_id = None;
    free.gpu.as_mut().unwrap().vram_used_bytes = 0;
    let contribution = free.contribution.as_mut().unwrap();
    contribution.serving = None;
    contribution.free_seat = false;
    contribution.in_chain = false;
    contribution.reason = "FREE_SEAT_REASON_MODE_FREE".into();
    let mut paused = active.clone();
    paused.paused = true;
    for width in [100, 60] {
        for (name, frame) in [
            ("SERVING", render::render(&active, width, 24, 0, "", false)),
            ("FREE CARD", render::render(&free, width, 24, 0, "", false)),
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
    status["update_required"] = json!("the coordinator requires agent version 0.5.0");
    let expected = "Update required: the coordinator requires agent version 0.5.0 — run publicompute update";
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
fn command_rejects_farm() {
    let path = temp_socket("farm");
    let err = command(&Socket::Explicit(path), &["farm".into()]).unwrap_err();
    assert!(err.starts_with("unknown command"));
    assert!(err.contains(" | free ["));
    assert!(!err.contains("farm"));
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
fn cleanup_keys_ignore_hidden_banner_and_model_picker() {
    let dir = tempfile::tempdir().unwrap();
    let socket = Socket::Explicit(dir.path().join("agent.sock"));
    let (tx, _) = mpsc::channel();
    let status = cleanup_status();
    let mut tui = Tui { status: Some(status.clone()), ..Tui::default() };
    let key = |c| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
    let hidden = render::render_dashboard(&status, 40, 1, 0, "", false);
    for c in ['y', 'Y', 'k', 'K'] {
        tui.key(&socket, &tx, key(c), hidden.cleanup_model_fp);
    }
    assert!(tui.cleaning.is_none());
    assert!(tui.notice.is_empty());

    tui.picking.push(sock::LocalModel {
        id: "medium".into(), quant: "Q4_K_M".into(), weights_sha256: None, state: None, loaded: false,
    });
    let shown = render::render_dashboard(&status, 80, 24, 0, "", false);
    assert!(shown.cleanup_model_fp.is_some());
    for c in ['y', 'Y', 'k', 'K'] {
        tui.key(&socket, &tx, key(c), shown.cleanup_model_fp);
    }
    assert!(tui.cleaning.is_none());
    assert_eq!(tui.picking.len(), 1);
    tui.picking.clear();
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
fn disconnect_clears_the_picker_and_offline_keys_ignore_stale_choices() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("agent.sock");
    let listener = UnixListener::bind(&path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let socket = Socket::Explicit(path);
    let (tx, _) = mpsc::channel();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let model = sock::LocalModel {
        id: "medium".into(), quant: "Q4_K_M".into(), weights_sha256: None, state: None, loaded: false,
    };
    let mut tui = Tui {
        status: Some(sample()),
        status_generation: 1,
        picking: vec![model.clone()],
        pending_switch: Some(model.clone()),
        ..Tui::default()
    };
    tui.clear_status();
    assert!(tui.status.is_none());
    assert_eq!(tui.status_generation, 2);
    assert!(tui.picking.is_empty());
    assert!(tui.pending_switch.is_none());

    for code in [KeyCode::Enter, KeyCode::Char('1'), KeyCode::Char('Q')] {
        tui.picking = vec![model.clone()];
        assert_eq!(tui.key(&socket, &tx, key(code), None), code == KeyCode::Char('Q'));
        assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
    }
}

#[test]
fn custom_room_blocks_preferences_and_an_open_model_picker() {
    let path = temp_socket("room-picker");
    let requests = fake_agent(&path, json!({"ok": true, "models": [{"id":"medium", "quant":"Q4_K_M"}]}));
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let (tx, _) = mpsc::channel();
    let mut tui = Tui::default();
    tui.set_status(sample());
    tui.key(&Socket::Explicit(path), &tx, key(KeyCode::Char('u')), None);
    assert_eq!(requests.recv_timeout(Duration::from_secs(2)).unwrap(), json!({"op":"models"}));
    assert_eq!(tui.picking.len(), 1);
    let models = tui.picking.clone();

    let path = temp_socket("room-no-preference");
    let listener = UnixListener::bind(&path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let socket = Socket::Explicit(path);
    let mut status = sample();
    status.contribution.as_mut().unwrap().effective_mode = "custom".into();
    tui.set_status(status);
    for code in [KeyCode::Enter, KeyCode::Char('1')] {
        tui.picking = models.clone();
        tui.key(&socket, &tx, key(code), None);
        assert!(tui.picking.is_empty());
        assert!(tui.notice.contains("publicompute use <model>"));
    }
    for (c, command) in [('u', "use <model>"), ('U', "use <model>"), ('f', "free"), ('F', "free")] {
        tui.key(&socket, &tx, key(KeyCode::Char(c)), None);
        assert!(tui.notice.contains(&format!("publicompute {command}")));
    }
    assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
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
fn status_displays_model_progress_and_failure() {
    let mut status = sample_json();
    status["download"] = json!({"id":"medium", "state":"downloading", "bytes":1073741824_u64, "total_bytes":2147483648_u64});
    let s: Status = serde_json::from_value(status.clone()).unwrap();
    assert_eq!(s.download_line().as_deref(), Some("download: medium 1.0/2.0 GiB"));
    assert!(render::render(&s, 80, 30, 0, "", false).iter().any(|line| line.contains("download: medium 1.0/2.0 GiB")));
    status["download"]["state"] = json!("failed");
    status["download"]["error"] = json!("SHA-256 mismatch");
    let s: Status = serde_json::from_value(status).unwrap();
    assert_eq!(s.download_line().as_deref(), Some("! download: medium failed: SHA-256 mismatch"));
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
