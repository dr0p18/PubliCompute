//! Loopback HTTP/1.1 parser/writer: enforces framing, Host/Origin/Sec-Fetch-Site, and API key auth.

use std::{
    collections::HashMap,
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    time::{Duration, Instant},
};

use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 4 * 1024 * 1024;
const HEADER_TIMEOUT: Duration = Duration::from_secs(10);
const BODY_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub(super) struct Error {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl Error {
    pub fn new(status: u16, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request", message)
    }

    pub fn payload(&self) -> Value {
        let kind = match self.status {
            401 => "authentication_error",
            429 => "rate_limit_error",
            400..500 => "invalid_request_error",
            _ => "server_error",
        };
        json!({"error": {"message": self.message, "type": kind, "code": self.code}})
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
                Self::new(408, "request_timeout", "Reading the request timed out.")
            }
            _ => Self::invalid("Could not read the complete HTTP request."),
        }
    }
}

// Reject body overrides so callers cannot bypass the room pinned at startup.
pub(super) fn check_target(body: &[u8]) -> Result<(), Error> {
    fn reject<'de, D: Deserializer<'de>>(_: D) -> Result<(), D::Error> {
        Err(serde::de::Error::custom("destination override"))
    }

    #[derive(Deserialize)]
    struct TargetFields {
        #[serde(rename = "room_id", default, deserialize_with = "reject")]
        _room_id: (),
        #[serde(rename = "mode", default, deserialize_with = "reject")]
        _mode: (),
        #[serde(rename = "quantization", default, deserialize_with = "reject")]
        _quantization: (),
        #[serde(rename = "weights_sha256", default, deserialize_with = "reject")]
        _weights_sha256: (),
    }

    serde_json::from_slice::<TargetFields>(body).map(|_| ())
        .map_err(|_| Error::invalid("Invalid JSON or unsupported destination override."))
}

pub(super) struct Request {
    pub method: String,
    pub path: String,
    pub content_type: Option<String>,
    pub accept: Option<String>,
    pub body: Vec<u8>,
}

struct TimedReader<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}

impl Read for TimedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(remaining))?;
        self.stream.read(buf)
    }
}

fn line(reader: &mut impl BufRead, budget: &mut usize, limit: u16) -> Result<Vec<u8>, Error> {
    let mut line = Vec::new();
    let n = reader
        .take(*budget as u64 + 1)
        .read_until(b'\n', &mut line)?;
    if n > *budget {
        return Err(Error::new(
            limit,
            "headers_too_large",
            "HTTP headers exceed 64 KiB.",
        ));
    }
    *budget -= n;
    if !line.ends_with(b"\r\n") {
        return Err(Error::invalid("HTTP lines must end with CRLF."));
    }
    line.truncate(n - 2);
    Ok(line)
}

fn token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^`_|~".contains(&byte)
}

fn header(line: &[u8]) -> Result<(String, Vec<u8>), Error> {
    let index = line
        .iter()
        .position(|&b| b == b':')
        .ok_or_else(|| Error::invalid("Malformed HTTP header."))?;
    let (name, value) = (&line[..index], &line[index + 1..]);
    if name.is_empty()
        || !name.iter().copied().all(token_byte)
        || value.iter().any(|&b| (b < b' ' && b != b'\t') || b == 0x7f)
    {
        return Err(Error::invalid("Malformed HTTP header."));
    }
    let name = std::str::from_utf8(name)
        .expect("HTTP header names are ASCII")
        .to_ascii_lowercase();
    Ok((name, value.trim_ascii().to_vec()))
}

fn loopback_host(host: &[u8]) -> bool {
    let Ok(host) = std::str::from_utf8(host) else {
        return false;
    };
    ["127.0.0.1", "localhost", "[::1]"].iter().any(|name| {
        let Some(prefix) = host.get(..name.len()) else {
            return false;
        };
        if !prefix.eq_ignore_ascii_case(name) {
            return false;
        }
        let suffix = &host[name.len()..];
        suffix.is_empty()
            || suffix.strip_prefix(':').is_some_and(|port| {
                !port.is_empty()
                    && port.bytes().all(|b| b.is_ascii_digit())
                    && port.parse::<u16>().is_ok()
            })
    })
}

fn origin_matches_loopback_host(origin: &[u8], host: &[u8]) -> bool {
    let (Ok(origin), Ok(host)) = (std::str::from_utf8(origin), std::str::from_utf8(host)) else {
        return false;
    };
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let Some(rest) = rest else {
        return false;
    };
    rest.eq_ignore_ascii_case(host) && loopback_host(host.as_bytes())
}

fn sec_fetch_site_allowed(value: &[u8]) -> bool {
    value.eq_ignore_ascii_case(b"same-origin") || value.eq_ignore_ascii_case(b"none")
}

fn invalid_host() -> Error {
    Error::new(
        403,
        "forbidden",
        "The Host header must name a loopback address.",
    )
}

// Constant-time comparison to avoid leaking API key bytes or length via timing.
fn key_matches(value: &[u8], key: &[u8]) -> bool {
    let mut difference = value.len() ^ key.len();
    for (index, byte) in key.iter().enumerate() {
        let input = value.get(index).copied().unwrap_or_default();
        difference |= usize::from(std::hint::black_box(input ^ byte));
    }
    difference == 0
}

fn authorized(headers: &HashMap<String, Vec<u8>>, key: &[u8]) -> bool {
    let bearer = headers.get("authorization").and_then(|value| {
        let (scheme, key) = value.split_at_checked(7)?;
        scheme.eq_ignore_ascii_case(b"Bearer ").then_some(key)
    });
    let api_key = headers.get("x-api-key");
    bearer.is_some_and(|value| key_matches(value, key))
        | api_key.is_some_and(|value| key_matches(value, key))
}

fn too_large() -> Error {
    Error::new(
        413,
        "body_too_large",
        "The HTTP request body exceeds 4 MiB.",
    )
}

fn chunked(reader: &mut impl BufRead) -> Result<Vec<u8>, Error> {
    let mut body = Vec::new();
    loop {
        let mut budget = MAX_HEADER;
        let size = line(reader, &mut budget, 431)?;
        let size = size.split(|&byte| byte == b';').next().unwrap_or_default();
        if size.is_empty() || !size.iter().all(u8::is_ascii_hexdigit) {
            return Err(Error::invalid("Invalid HTTP chunk size."));
        }
        let size = std::str::from_utf8(size).expect("chunk sizes are ASCII");
        let size = usize::from_str_radix(size, 16).map_err(|_| too_large())?;
        if size > MAX_BODY - body.len() {
            return Err(too_large());
        }
        if size == 0 {
            let mut budget = MAX_HEADER;
            loop {
                let trailer = line(reader, &mut budget, 431)?;
                if trailer.is_empty() {
                    return Ok(body);
                }
                let (name, _) = header(&trailer)?;
                // Block security/framing headers in chunked trailers.
                if matches!(
                    name.as_str(),
                    "origin"
                        | "host"
                        | "authorization"
                        | "x-api-key"
                        | "content-length"
                        | "transfer-encoding"
                        | "expect"
                        | "x-chat-mode"
                ) {
                    return Err(Error::new(
                        403,
                        "forbidden",
                        "Security and framing headers are forbidden in trailers.",
                    ));
                }
            }
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..])?;
        let mut crlf = [0; 2];
        reader.read_exact(&mut crlf)?;
        if crlf != *b"\r\n" {
            return Err(Error::invalid("HTTP chunks must end with CRLF."));
        }
    }
}

pub(super) fn read_request(
    mut stream: &TcpStream,
    key: Option<&str>,
    on_path: impl FnOnce(&str),
) -> Result<Request, Error> {
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    let mut reader = BufReader::new(TimedReader {
        stream,
        deadline: Instant::now() + HEADER_TIMEOUT,
    });
    let mut budget = MAX_HEADER;
    let request = line(&mut reader, &mut budget, 431)?;
    let request =
        std::str::from_utf8(&request).map_err(|_| Error::invalid("Invalid HTTP request line."))?;
    let mut parts = request.split(' ');
    let (Some(method), Some(target), Some("HTTP/1.1"), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(Error::invalid("Expected an HTTP/1.1 request line."));
    };
    if method.is_empty()
        || !method.bytes().all(token_byte)
        || !target.starts_with('/')
        || target
            .bytes()
            .any(|b| !matches!(b, b'!'..=b'~') || b == b'#')
    {
        return Err(Error::invalid("Invalid HTTP request line."));
    }
    let path = target.split('?').next().unwrap_or(target);
    on_path(path);
    let mut headers = HashMap::new();
    let mut origin = None;
    let mut sec_fetch_site = None;
    loop {
        let field = line(&mut reader, &mut budget, 431)?;
        if field.is_empty() {
            break;
        }
        let (name, value) = header(&field)?;
        if name == "origin" {
            if origin.replace(value).is_some() {
                return Err(Error::new(
                    403,
                    "forbidden",
                    "Duplicate Origin header.",
                ));
            }
            continue;
        }
        if name == "sec-fetch-site" {
            if sec_fetch_site.replace(value).is_some() {
                return Err(Error::new(
                    403,
                    "forbidden",
                    "Cross-site requests are forbidden.",
                ));
            }
            continue;
        }
        if name == "x-chat-mode" {
            return Err(Error::invalid("Set the chat mode when starting the local server."));
        }
        if name == "host" && !loopback_host(&value) {
            return Err(invalid_host());
        }
        if matches!(
            name.as_str(),
            "host"
                | "content-length"
                | "transfer-encoding"
                | "expect"
                | "authorization"
                | "x-api-key"
                | "content-type"
                | "accept"
        ) {
            // Browsers and proxies may send multiple Accept headers; security-sensitive headers must be unique.
            let is_accept = name == "accept";
            if headers.insert(name, value).is_some() && !is_accept {
                return Err(Error::invalid("Duplicate HTTP header."));
            }
        }
    }
    let Some(host) = headers.get("host") else {
        return Err(invalid_host());
    };
    // Only browser-facing routes accept Origin, and only when it matches a loopback Host.
    // Non-browser API routes reject any Origin header to block cross-origin CSRF.
    let browser_route = super::ui::is_browser_route(path);
    if let Some(origin) = origin.as_deref() {
        if !browser_route || !origin_matches_loopback_host(origin, host) {
            return Err(Error::new(
                403,
                "forbidden",
                "Origin headers are forbidden.",
            ));
        }
    }
    if let Some(site) = sec_fetch_site.as_deref() {
        if !sec_fetch_site_allowed(site) {
            return Err(Error::new(
                403,
                "forbidden",
                "Cross-site requests are forbidden.",
            ));
        }
    }
    // Static /ui/ assets carry no secrets and must load before the user enters a serve key.
    if !super::ui::is_ui_path(path) && key.is_some_and(|key| !authorized(&headers, key.as_bytes())) {
        return Err(Error::new(
            401,
            "invalid_api_key",
            "A valid API key is required.",
        ));
    }

    let transfer = headers.get("transfer-encoding");
    let length = headers.get("content-length");
    if transfer.is_some() && length.is_some() {
        return Err(Error::invalid(
            "Use either Content-Length or Transfer-Encoding.",
        ));
    }
    if transfer.is_some_and(|value| !value.eq_ignore_ascii_case(b"chunked")) {
        return Err(Error::invalid(
            "Only chunked Transfer-Encoding is supported.",
        ));
    }
    let length = match length {
        Some(value) => {
            if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
                return Err(Error::invalid("Invalid Content-Length."));
            }
            let length = std::str::from_utf8(value).expect("Content-Length is ASCII");
            let length = length.parse::<usize>().map_err(|_| too_large())?;
            if length > MAX_BODY {
                return Err(too_large());
            }
            length
        }
        None => 0,
    };
    // Answer 100-continue only after Host, Origin, auth, and framing checks pass.
    if let Some(expect) = headers.get("expect") {
        if !expect.eq_ignore_ascii_case(b"100-continue") {
            return Err(Error::new(
                417,
                "expectation_failed",
                "Only Expect: 100-continue is supported.",
            ));
        }
        if transfer.is_some() || length > 0 {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
    }
    reader.get_mut().deadline = Instant::now() + BODY_TIMEOUT;
    let body = if transfer.is_some() {
        chunked(&mut reader)?
    } else {
        let mut body = vec![0; length];
        reader.read_exact(&mut body)?;
        body
    };
    let content_type = headers
        .get("content-type")
        .and_then(|v| std::str::from_utf8(v).ok())
        .map(str::to_owned);
    let accept = headers
        .get("accept")
        .and_then(|v| std::str::from_utf8(v).ok())
        .map(str::to_owned);
    Ok(Request {
        method: method.into(),
        path: path.into(),
        content_type,
        accept,
        body,
    })
}

pub(super) struct Response<'a> {
    stream: &'a TcpStream,
    streaming: bool,
}

impl<'a> Response<'a> {
    pub fn new(stream: &'a TcpStream) -> Self {
        Self {
            stream,
            streaming: false,
        }
    }

    pub fn write_raw_headers(
        &mut self,
        status: u16,
        content_type: &str,
        extra_headers: &[(&str, &str)],
        length: Option<usize>,
    ) -> io::Result<()> {
        let reason = match status {
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            302 => "Found",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            409 => "Conflict",
            413 => "Content Too Large",
            417 => "Expectation Failed",
            422 => "Unprocessable Content",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            504 => "Gateway Timeout",
            529 => "Overloaded",
            _ => "Error",
        };
        let mut headers = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nConnection: close\r\nCache-Control: no-store\r\n");
        for (name, value) in extra_headers {
            headers.push_str(&format!("{name}: {value}\r\n"));
        }
        if let Some(length) = length {
            headers.push_str(&format!("Content-Length: {length}\r\n"));
        }
        headers.push_str("\r\n");
        self.stream.write_all(headers.as_bytes())
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.stream.write_all(bytes)
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }

    pub fn redirect(&mut self, location: &str) -> io::Result<()> {
        let headers = format!(
            "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
        );
        self.stream.write_all(headers.as_bytes())
    }

    fn header(&mut self, status: u16, content_type: &str, length: Option<usize>) -> io::Result<()> {
        self.write_raw_headers(status, content_type, &[], length)
    }

    pub fn json(&mut self, status: u16, value: &Value) -> io::Result<()> {
        let body = value.to_string();
        self.header(status, "application/json", Some(body.len()))?;
        self.stream.write_all(body.as_bytes())
    }

    pub fn start_stream(&mut self) -> io::Result<()> {
        self.streaming = true;
        self.header(200, "text/event-stream", None)
    }

    pub fn streaming(&self) -> bool {
        self.streaming
    }

    pub fn event(&mut self, data: &str) -> io::Result<()> {
        write!(self.stream, "data: {data}\n\n")
    }

    pub fn named_event(&mut self, name: &str, data: &Value) -> io::Result<()> {
        let event = format!("event: {name}\ndata: {data}\n\n");
        self.stream.write_all(event.as_bytes())
    }

    pub fn keepalive(&mut self) -> io::Result<()> {
        self.stream.write_all(b": keepalive\n\n")
    }

    pub fn error(&mut self, error: &Error) -> io::Result<()> {
        let payload = error.payload();
        if self.streaming {
            self.event(&payload.to_string())?;
            self.event("[DONE]")
        } else {
            self.json(error.status, &payload)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener, thread};

    fn exchange(raw: &[u8], key: Option<&str>) -> Result<Request, Error> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.write_all(raw).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        let (server, _) = listener.accept().unwrap();
        read_request(&server, key, |_| ())
    }

    #[test]
    fn checks_host_origin_and_credentials() {
        for host in ["127.0.0.1:1", "localhost", "LOCALHOST:8421", "[::1]:8421"] {
            let raw = format!("GET /health HTTP/1.1\r\nhOsT: {host}\r\n\r\n");
            assert_eq!(exchange(raw.as_bytes(), None).unwrap().path, "/health");
        }
        for host in [
            "evil.com",
            "localhost.evil",
            "127.0.0.2",
            "::1",
            "[::1]evil",
            "127.0.0.1:+1",
        ] {
            let raw = format!("GET /health HTTP/1.1\r\nHost: {host}\r\n\r\n");
            assert_eq!(exchange(raw.as_bytes(), None).err().unwrap().status, 403);
        }
        for (extra, status) in [
            ("Origin:\r\n", 403),
            ("Origin: http://evil.com\r\n", 403),
            ("", 401),
            ("Authorization: Bearer wrong\r\n", 401),
            ("Authorization: bearer secret\r\n", 200),
            ("X-Api-Key: secret\r\n", 200),
        ] {
            let raw = format!("GET /health HTTP/1.1\r\nHost: localhost\r\n{extra}\r\n");
            assert_eq!(
                exchange(raw.as_bytes(), Some("secret")).map_or_else(|e| e.status, |_| 200),
                status
            );
        }
        // Same-origin browser requests to /ui and proxied routes are allowed; cross-origin or cross-site are rejected.
        for (req, status) in [
            ("GET /ui/ HTTP/1.1\r\nHost: 127.0.0.1:8421\r\nOrigin: http://127.0.0.1:8421\r\nSec-Fetch-Site: same-origin\r\n\r\n", 200),
            ("POST /v1/custom/turns HTTP/1.1\r\nHost: 127.0.0.1:8421\r\nOrigin: http://127.0.0.1:8421\r\nSec-Fetch-Site: same-origin\r\n\r\n", 200),
            ("POST /v1/custom/turns HTTP/1.1\r\nHost: 127.0.0.1:8421\r\nOrigin: http://127.0.0.1:9999\r\n\r\n", 403),
            ("POST /v1/custom/turns HTTP/1.1\r\nHost: 127.0.0.1:8421\r\nSec-Fetch-Site: cross-site\r\n\r\n", 403),
        ] {
            assert_eq!(exchange(req.as_bytes(), None).map_or_else(|e| e.status, |_| 200), status, "{req}");
        }
    }

    #[test]
    fn reads_chunked_and_rejects_ambiguous_or_oversize_framing() {
        let headers = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
        let raw = format!("{headers}Transfer-Encoding: CHUNKED\r\n\r\n2;name=value\r\nhe\r\n3\r\nllo\r\n0\r\nX-Foo: bar\r\n\r\n");
        let request = exchange(raw.as_bytes(), None).unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.body, b"hello");
        for (extra, status) in [
            ("Content-Length: 4194305\r\n\r\n", 413),
            (
                "Content-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n",
                400,
            ),
            ("Content-Length: 0\r\ncontent-length: 0\r\n\r\n", 400),
            ("Transfer-Encoding: chunked\r\n\r\n400001\r\n", 413),
            (
                "Transfer-Encoding: chunked\r\n\r\n0\r\nOrigin: evil\r\n\r\n",
                403,
            ),
        ] {
            let raw = format!("{headers}{extra}");
            assert_eq!(exchange(raw.as_bytes(), None).err().unwrap().status, status);
        }
        let large_header = format!("{headers}Extra: {}\r\n\r\n", "a".repeat(MAX_HEADER));
        assert_eq!(
            exchange(large_header.as_bytes(), None)
                .err()
                .unwrap()
                .status,
            431
        );
    }

    #[test]
    fn sends_continue_after_checking_headers_and_before_reading_the_body() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        thread::scope(|scope| {
            scope.spawn(|| {
                let (server, _) = listener.accept().unwrap();
                assert_eq!(
                    read_request(&server, Some("secret"), |_| ()).unwrap().body,
                    b"hi"
                );
            });
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            client.write_all(b"POST / HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nx-api-key: secret\r\nContent-Length: 2\r\n\r\n").unwrap();
            let mut reply = [0; 25];
            client.read_exact(&mut reply).unwrap();
            assert_eq!(&reply, b"HTTP/1.1 100 Continue\r\n\r\n");
            client.write_all(b"hi").unwrap();
        });
    }
}
