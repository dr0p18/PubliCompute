//! API origin validation (HTTPS off loopback) and node token redaction.

use std::net::IpAddr;

use ureq::http::Uri;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Endpoint(String);

impl Endpoint {
    pub(super) fn parse(value: &str) -> Result<Self, String> {
        let bad = || "API URL must be an http or https origin (scheme, host and optional port)".to_owned();
        let uri: Uri = value.parse().map_err(|_| bad())?;
        let scheme = uri.scheme_str().ok_or_else(bad)?;
        let default_port = match scheme {
            "https" => 443,
            "http" => 80,
            _ => return Err(bad()),
        };
        let authority = uri.authority().ok_or_else(bad)?;
        if uri.path() != "/" || uri.query().is_some() || value.contains('#') || authority.as_str().contains('@') {
            return Err(bad());
        }
        let raw_host = authority.host();
        let mut host = raw_host.to_ascii_lowercase();
        let port = match authority.as_str().strip_prefix(raw_host) {
            Some("") => default_port,
            Some(_) => authority.port_u16().filter(|&port| port != 0).ok_or_else(bad)?,
            None => return Err(bad()),
        };
        let ip = host.trim_start_matches('[').trim_end_matches(']').parse::<IpAddr>();
        if let Ok(ip) = ip {
            host = match ip {
                IpAddr::V4(_) => ip.to_string(),
                IpAddr::V6(_) => format!("[{ip}]"),
            };
        } else if host.is_empty()
            || !host
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-'))
        {
            return Err(bad());
        }
        // Reject non-loopback HTTP; IpAddr parsing also rejects IPv4-mapped IPv6 and shorthand IPs.
        if scheme == "http" && host != "localhost" && !ip.is_ok_and(|ip| ip.is_loopback()) {
            return Err("HTTP is only allowed on loopback".into());
        }
        let suffix = if port == default_port {
            String::new()
        } else {
            format!(":{port}")
        };
        Ok(Self(format!("{scheme}://{host}{suffix}")))
    }

    pub(super) fn url(&self, path: &str) -> String {
        format!("{}{path}", self.0)
    }
}

pub(super) fn redact_token(text: &str, token: &str) -> String {
    if token.is_empty() {
        text.to_owned()
    } else {
        text.replace(token, "[redacted]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_api_origins() {
        for url in [
            "http://localhost",
            "http://127.0.0.2:3000",
            "http://[::1]",
            "https://api.example.test:443/",
        ] {
            assert!(Endpoint::parse(url).is_ok(), "{url}");
        }
        for url in [
            "http://localhost.example.test",
            "http://127.1",
            "http://[::ffff:127.0.0.1]",
            "http://127.0.0.1:99999",
            "https://user@api.example.test",
            "https://api.example.test/path",
            "https://api.example.test/?query",
            "https://api.example.test/#fragment",
            "file:///tmp/api",
        ] {
            assert!(Endpoint::parse(url).is_err(), "{url}");
        }
        assert!(
            Endpoint::parse("https://api.example.test:443/").unwrap()
                == Endpoint::parse("https://api.example.test").unwrap()
        );
    }

    #[test]
    fn redacts_node_token_only_when_non_empty() {
        assert_eq!(redact_token("err pcn1.node.1.sig here", "pcn1.node.1.sig"), "err [redacted] here");
        assert_eq!(redact_token("plain", ""), "plain");
    }
}
