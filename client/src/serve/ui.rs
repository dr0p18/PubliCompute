//! Embedded chat Web UI and allow-listed loopback proxy for E2E room turns.
//! Static assets skip auth so the UI loads before a serve key is entered.

use std::{
    io::{self, Read},
    time::Duration,
};

use serde_json::json;
use ureq::Agent;

use crate::room_chat;

use super::{
    completion::write_failed,
    http::{Error, Request, Response},
    State,
};

// Restrict the embedded Web UI to local assets and same-origin requests so
// untrusted scripts or external origins cannot read local loopback responses.
const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'";
const INDEX_HTML: &str = include_str!("../../../web/chat/index.html");
const STYLE_CSS: &str = include_str!("../../../web/chat/style.css");
const LIB_JS: &str = include_str!("../../../web/chat/lib.js");
const ROOM_JS: &str = include_str!("../../../web/chat/room.js");
const SCRIPT_JS: &str = include_str!("../../../web/chat/script.js");
const FAVICON_SVG: &str = include_str!("../../../web/chat/favicon.svg");

const PROXY_TIMEOUT: Duration = Duration::from_secs(60);
const TURN_STREAM_TIMEOUT: Duration = Duration::from_secs(240);

pub(super) fn is_ui_path(path: &str) -> bool {
    matches!(
        path,
        "/ui"
            | "/ui/"
            | "/ui/index.html"
            | "/ui/style.css"
            | "/ui/lib.js"
            | "/ui/room.js"
            | "/ui/script.js"
            | "/ui/favicon.svg"
    )
}

// Strict allow-list prevents the loopback proxy from forwarding arbitrary
// coordinator paths or traversal segments.
pub(super) fn is_proxy_path(path: &str) -> bool {
    if matches!(path, "/ui/models" | "/v1/custom" | "/v1/custom/turns") {
        return true;
    }
    let Some(rest) = path.strip_prefix("/v1/custom/turns/") else {
        return false;
    };
    let mut segments = rest.split('/');
    if !segments.next().is_some_and(valid_turn_id) {
        return false;
    }
    match segments.next() {
        None => true,
        Some("stream") => segments.next().is_none(),
        Some(_) => false,
    }
}

fn valid_turn_id(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 128
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

pub(super) fn is_browser_route(path: &str) -> bool {
    is_ui_path(path)
        || is_proxy_path(path)
        || path == "/ui/config.json"
        || path == "/v1/models"
}

// Public node/coordinator identity only; no session tokens.
pub(super) fn serve_config(state: &State, response: &mut Response<'_>) -> Result<(), Error> {
    let node_id = state
        .account
        .node_id()
        .map_err(|message| Error::new(503, "agent_unavailable", message))?;
    let coordinator_pubkey = room_chat::coordinator_pubkey(&state.account)
        .map_err(|error| Error::new(error.0, error.1, error.2))?;
    let body = json!({
        "node_id": node_id,
        "coordinator_pubkey": coordinator_pubkey,
    })
    .to_string();
    response
        .write_raw_headers(
            200,
            "application/json; charset=utf-8",
            &[("X-Content-Type-Options", "nosniff")],
            Some(body.len()),
        )
        .and_then(|_| response.write_bytes(body.as_bytes()))
        .map_err(write_failed)
}

pub(super) fn serve_ui(path: &str, response: &mut Response<'_>) -> Result<(), Error> {
    if path == "/ui" {
        return response.redirect("/ui/").map_err(write_failed);
    }
    let (content_type, body) = match path {
        "/ui/" | "/ui/index.html" => ("text/html; charset=utf-8", INDEX_HTML),
        "/ui/style.css" => ("text/css; charset=utf-8", STYLE_CSS),
        "/ui/lib.js" => ("application/javascript; charset=utf-8", LIB_JS),
        "/ui/room.js" => ("application/javascript; charset=utf-8", ROOM_JS),
        "/ui/script.js" => ("application/javascript; charset=utf-8", SCRIPT_JS),
        "/ui/favicon.svg" => ("image/svg+xml", FAVICON_SVG),
        _ => return Err(Error::new(404, "not_found", "Unknown UI asset.")),
    };
    let headers = [
        ("Content-Security-Policy", CSP),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
    ];
    response
        .write_raw_headers(200, content_type, &headers, Some(body.len()))
        .and_then(|_| response.write_bytes(body.as_bytes()))
        .map_err(write_failed)
}

pub(super) fn proxy(
    state: &State,
    agent: &Agent,
    request: &Request,
    response: &mut Response<'_>,
) -> Result<(), Error> {
    if !matches!(request.method.as_str(), "GET" | "POST" | "DELETE") {
        return Err(Error::new(
            405,
            "method_not_allowed",
            "This method is not supported on the endpoint.",
        ));
    }
    let is_stream = request.path.ends_with("/stream")
        || request
            .accept
            .as_deref()
            .is_some_and(|a| a.contains("text/event-stream"));
    let timeout = if request.path.starts_with("/v1/custom/turns") {
        Some(TURN_STREAM_TIMEOUT)
    } else {
        Some(PROXY_TIMEOUT)
    };
    // Alias /ui/models to /v1/models within the proxy allow-list.
    let upstream_path = if request.path == "/ui/models" {
        "/v1/models"
    } else {
        request.path.as_str()
    };
    let upstream = state
        .account
        .forward_raw(
            agent,
            &request.method,
            upstream_path,
            request.content_type.as_deref(),
            request.accept.as_deref(),
            &request.body,
            timeout,
        )
        .map_err(|message| Error::new(502, "upstream_error", message))?;
    let status = upstream.status().as_u16();
    // Sanitize forwarded upstream header values to prevent CRLF/control-char injection.
    let content_type = upstream
        .headers()
        .get("Content-Type")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty() && !v.bytes().any(|b| b < b' ' || b == 0x7f))
        .unwrap_or(if is_stream {
            "text/event-stream"
        } else {
            "application/octet-stream"
        })
        .to_owned();
    let retry_after = upstream
        .headers()
        .get("Retry-After")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b' ' || b == b':' || b == b','))
        .map(str::to_owned);
    let mut extra = vec![("X-Content-Type-Options", "nosniff")];
    if let Some(ref retry) = retry_after {
        extra.push(("Retry-After", retry.as_str()));
    }
    // Flush each chunk without Content-Length for live SSE delivery.
    let mut reader = upstream.into_body().into_reader();
    let mut buf = [0u8; 8192];
    response
        .write_raw_headers(status, &content_type, &extra, None)
        .map_err(write_failed)?;
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                response.write_bytes(&buf[..n]).map_err(write_failed)?;
                response.flush().map_err(write_failed)?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(write_failed(io::Error::new(io::ErrorKind::UnexpectedEof, "upstream closed"))),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Read,
        net::{TcpListener, TcpStream},
        thread,
    };

    #[test]
    fn validates_ui_and_proxy_routes() {
        for path in ["/ui", "/ui/", "/ui/index.html", "/ui/style.css", "/ui/lib.js", "/ui/room.js", "/ui/script.js", "/ui/favicon.svg"] {
            assert!(is_ui_path(path), "{path}");
        }
        for path in ["/ui/../etc/passwd", "/ui/other.js"] {
            assert!(!is_ui_path(path), "{path}");
        }
        for path in [
            "/ui/models",
            "/v1/custom",
            "/v1/custom/turns",
            "/v1/custom/turns/abc_123-XYZ",
            "/v1/custom/turns/abc_123-XYZ/stream",
        ] {
            assert!(is_proxy_path(path), "{path}");
        }
        for path in [
            "/v1/me",
            "/v1/contribution",
            "/v1/custom/rooms",
            "/v1/custom/turns/",
            "/v1/custom/turns/..",
            "/v1/custom/turns/a/b",
            "/v1/custom/turns/a/stream/extra",
        ] {
            assert!(!is_proxy_path(path), "{path}");
        }
        assert!(is_browser_route("/ui/config.json"));
        assert!(is_browser_route("/v1/models"));
        assert!(!is_browser_route("/v1/chat/completions"));
    }

    #[test]
    fn serves_ui_redirect_and_assets_with_csp_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        for (path, want_status, want_type) in [
            ("/ui", "302 Found", "Location: /ui/"),
            ("/ui/", "200 OK", "text/html; charset=utf-8"),
            ("/ui/style.css", "200 OK", "text/css; charset=utf-8"),
            ("/ui/room.js", "200 OK", "application/javascript; charset=utf-8"),
            ("/ui/script.js", "200 OK", "application/javascript; charset=utf-8"),
        ] {
            let server = thread::spawn({
                let listener = listener.try_clone().unwrap();
                move || {
                    let (stream, _) = listener.accept().unwrap();
                    let mut response = Response::new(&stream);
                    serve_ui(path, &mut response).unwrap();
                }
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let mut raw = String::new();
            client.read_to_string(&mut raw).unwrap();
            server.join().unwrap();
            assert!(raw.starts_with(&format!("HTTP/1.1 {want_status}")), "{path}: {raw}");
            assert!(raw.contains(want_type), "{path}: {raw}");
            if path != "/ui" {
                assert!(raw.contains(&format!("Content-Security-Policy: {CSP}")), "{path}: {raw}");
            }
        }
    }
}
