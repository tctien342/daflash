//! API-07: the operator Panel listener. One packaged, self-contained document
//! and one authenticated status route on their own loopback socket.
//!
//! The listener never shares the inference binding: it accepts only the exact
//! host and port it bound, an optional exactly matching Origin, and no CORS
//! header. Authentication is one operator bearer token resolved at startup; the
//! token, its environment reference and its value never appear in a response,
//! status body, error or `Debug` output.

use super::http::{Connection, HttpError, MAX_HEADERS, ReadFailure, one_header};
use crate::config::StartupOptions;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fmt;
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;

/// The packaged document compiled into the binary. It declares the same API
/// version this listener implements.
const HTML: &str = include_str!("../../web/panel/panel.html");
/// The management API version this release serves.
pub(super) const API: &str = "1.0";
const HTML_MEDIA: &str = "text/html; charset=utf-8";
const DOCUMENT_PATH: &str = "/panel/";
const STATUS_PATH: &str = "/panel/api/status";

/// A validated operator credential. Only the environment reference is read at
/// startup; the value stays in this array and is compared without an early exit.
#[derive(Clone)]
pub(super) struct PanelToken([u8; 64]);

impl PanelToken {
    fn parse(text: &str) -> Option<Self> {
        let bytes = text.as_bytes();
        if bytes.len() != 64 || !bytes.iter().all(lower_hex) {
            return None;
        }
        let mut token = [0; 64];
        token.copy_from_slice(bytes);
        Some(Self(token))
    }

    fn matches(&self, presented: &[u8]) -> bool {
        if presented.len() != self.0.len() || !presented.iter().all(lower_hex) {
            return false;
        }
        let mut difference = 0;
        for (expected, actual) in self.0.iter().zip(presented) {
            difference |= expected ^ actual;
        }
        difference == 0
    }
}

impl fmt::Debug for PanelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PanelToken([redacted])")
    }
}

fn lower_hex(byte: &u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')
}

/// The optional Panel listener settings. `resolve` is the only constructor: it
/// enforces the loopback address, the required configuration file and the
/// operator bearer policy, and it reads the environment only when the Panel is
/// enabled.
pub struct PanelConfig {
    addr: SocketAddr,
    token: PanelToken,
}

impl PanelConfig {
    /// The production entry point: the environment supplies the credential.
    pub fn resolve(
        addr: Option<SocketAddr>,
        config: Option<&StartupOptions>,
    ) -> Result<Option<Self>, String> {
        Self::resolve_with(addr, config, |name| std::env::var(name).ok())
    }

    /// The shared credential lookup seam. Production passes `std::env::var`; a
    /// fixture passes a fake environment and observes the lookup count. The
    /// lookup runs only when the Panel is enabled and the reference is
    /// qualified, and its value is never retained outside the token.
    pub(super) fn resolve_with(
        addr: Option<SocketAddr>,
        config: Option<&StartupOptions>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, String> {
        let Some(addr) = addr else {
            return Ok(None);
        };
        if !addr.ip().is_loopback() {
            return Err("--panel-listen must name a loopback address".into());
        }
        let config = config.ok_or("--panel-listen requires --config")?;
        let reference = config
            .auth_ref()
            .ok_or("panel.operator_token_ref is required when the Panel is enabled")?;
        let value = lookup(reference.env_name())
            .ok_or("the operator token is not set in the environment")?;
        let token = PanelToken::parse(&value)
            .ok_or("the operator token must be 64 lowercase hex characters")?;
        Ok(Some(Self { addr, token }))
    }

    pub(super) fn into_parts(self) -> (SocketAddr, PanelToken) {
        (self.addr, self.token)
    }
}

impl fmt::Debug for PanelConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PanelConfig")
            .field("addr", &self.addr)
            .field("token", &"[redacted]")
            .finish()
    }
}

/// The redacted startup values the status route reports. The boot owner fills
/// it from the same merged settings the engine factory received.
pub(super) struct PanelStatus {
    pub revision: u64,
    pub context_limit: usize,
    pub slot_limit: usize,
    pub state_budget_mib: usize,
}

/// A bound Panel socket. The boot owner binds it beside the inference listener
/// and serves both under the same shutdown.
pub(super) struct PanelServer {
    listener: TcpListener,
    authority: String,
    token: PanelToken,
    status: String,
    csp: String,
}

impl PanelServer {
    pub(super) fn bind(
        addr: SocketAddr,
        token: PanelToken,
        status: PanelStatus,
    ) -> io::Result<Self> {
        if !addr.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the Panel must bind a loopback address",
            ));
        }
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            authority: authority(listener.local_addr()?),
            listener,
            token,
            status: status_body(&status),
            csp: content_policy(),
        })
    }

    pub(super) fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    pub(super) fn serve(self, shutdown: &AtomicBool, local_stop: &AtomicBool) -> io::Result<()> {
        let Self {
            listener,
            authority,
            token,
            status,
            csp,
        } = self;
        super::accept_loop(
            listener,
            shutdown,
            Some(local_stop),
            "daflash-panel-http",
            move |socket, stop| serve_connection(socket, &token, &authority, &status, &csp, stop),
        )
    }
}

fn authority(addr: SocketAddr) -> String {
    match addr {
        SocketAddr::V4(addr) => format!("{}:{}", addr.ip(), addr.port()),
        SocketAddr::V6(addr) => format!("[{}]:{}", addr.ip(), addr.port()),
    }
}

/// One redacted status snapshot. It reports the effective startup values and the
/// packaged document identity; it never includes the token or its reference.
fn status_body(status: &PanelStatus) -> String {
    json!({
        "api": API,
        "source": "builtin",
        "ui_sha256": hex(&Sha256::digest(HTML.as_bytes())),
        "revision": status.revision,
        "effective": {
            "profiles.context_limit": status.context_limit,
            "slots.limit": status.slot_limit,
            "scheduler.state_budget_mib": status.state_budget_mib,
        },
    })
    .to_string()
}

/// A policy that authorizes exactly the packaged document's inline style and
/// script blocks by their SHA-256 hashes, with no other source and no CORS.
fn content_policy() -> String {
    let (scripts, styles) = inline_hashes(HTML.as_bytes());
    let mut policy = String::from(
        "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; connect-src 'self'; ",
    );
    policy.push_str(&directive("style-src", &styles));
    policy.push_str(&directive("script-src", &scripts));
    policy
}

fn directive(name: &str, hashes: &[String]) -> String {
    match hashes {
        [] => format!("{name} 'none'; "),
        hashes => format!("{name} {}; ", hashes.join(" ")),
    }
}

fn inline_hashes(html: &[u8]) -> (Vec<String>, Vec<String>) {
    (
        hashes(html, b"<script>", b"</script>"),
        hashes(html, b"<style>", b"</style>"),
    )
}

fn hashes(html: &[u8], open: &[u8], close: &[u8]) -> Vec<String> {
    let mut hashes = Vec::new();
    let mut rest = html;
    while let Some(start) = find(rest, open) {
        let body = &rest[start + open.len()..];
        let Some(end) = find(body, close) else {
            break;
        };
        hashes.push(format!(
            "'sha256-{}'",
            base64(&Sha256::digest(&body[..end]))
        ));
        rest = &body[end + close.len()..];
    }
    hashes
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Document,
    Status,
}

struct Request<'a> {
    route: Route,
    bearer: Option<&'a [u8]>,
}

fn serve_connection(
    socket: TcpStream,
    token: &PanelToken,
    authority: &str,
    status: &str,
    csp: &str,
    stop: &AtomicBool,
) -> io::Result<()> {
    let mut conn = Connection::new(socket, stop)?;
    let head = match conn.read_head() {
        Ok(head) => head,
        Err(ReadFailure::Closed) => return Ok(()),
        Err(ReadFailure::Http(error)) => return conn.reject(&error),
    };
    let request = match parse(&head, authority) {
        Ok(request) => request,
        Err(error) if error.status() == 405 => {
            return conn.reject_with(&error, &[("Allow", "GET")]);
        }
        Err(error) => return conn.reject(&error),
    };
    match request.route {
        Route::Document => conn.respond(
            200,
            HTML_MEDIA,
            HTML.as_bytes(),
            &[
                ("Content-Security-Policy", csp),
                ("Referrer-Policy", "no-referrer"),
                ("X-Frame-Options", "DENY"),
            ],
        ),
        Route::Status
            if request
                .bearer
                .is_some_and(|presented| token.matches(presented)) =>
        {
            conn.respond(200, "application/json", status.as_bytes(), &[])
        }
        Route::Status => conn.reject(&HttpError::new(
            401,
            "a valid Bearer token is required",
            "unauthorized",
        )),
    }
}

fn parse<'a>(head: &'a [u8], authority: &str) -> Result<Request<'a>, HttpError> {
    if head.starts_with(b"\r\n")
        || head
            .iter()
            .enumerate()
            .any(|(i, b)| *b == b'\n' && (i == 0 || head[i - 1] != b'\r'))
    {
        return Err(HttpError::invalid("expected CRLF HTTP request lines"));
    }
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut req = httparse::Request::new(&mut headers);
    match req.parse(head) {
        Ok(httparse::Status::Complete(n)) if n == head.len() => {}
        Err(httparse::Error::TooManyHeaders) => {
            return Err(HttpError::new(
                431,
                "request headers exceed the wire limit",
                "headers_too_large",
            ));
        }
        _ => return Err(HttpError::invalid("malformed HTTP request headers")),
    }
    if req.version != Some(1) {
        return Err(HttpError::new(
            505,
            "only HTTP/1.1 is supported",
            "unsupported_http_version",
        ));
    }
    if !one_header(req.headers, "host")?.is_some_and(|host| host == authority.as_bytes()) {
        return Err(HttpError::new(
            403,
            "Host must be the Panel listener's exact address",
            "invalid_host",
        ));
    }
    if let Some(origin) = one_header(req.headers, "origin")? {
        if origin != format!("http://{authority}").as_bytes() {
            return Err(HttpError::new(
                403,
                "browser-origin requests must match the Panel origin",
                "unsupported_origin",
            ));
        }
    }
    if one_header(req.headers, "transfer-encoding")?.is_some() {
        return Err(HttpError::invalid("Transfer-Encoding is not supported"));
    }
    if one_header(req.headers, "content-length")?.is_some_and(|value| value != b"0") {
        return Err(HttpError::invalid("this route takes no request body"));
    }
    let route = match req.path.unwrap_or_default() {
        DOCUMENT_PATH => Route::Document,
        STATUS_PATH => Route::Status,
        _ => return Err(HttpError::new(404, "route not found", "not_found")),
    };
    if req.method != Some("GET") {
        return Err(HttpError::new(
            405,
            "this route requires GET",
            "method_not_allowed",
        ));
    }
    let bearer = match route {
        Route::Status => bearer(req.headers),
        Route::Document => None,
    };
    Ok(Request { route, bearer })
}

/// Exactly one `Authorization: Bearer <token>` header, or nothing. A duplicate,
/// another scheme or a malformed value is treated as no credential.
fn bearer<'a>(headers: &[httparse::Header<'a>]) -> Option<&'a [u8]> {
    let mut values = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("authorization"));
    let value = values.next()?.value;
    if values.next().is_some() {
        return None;
    }
    let (scheme, token) = std::str::from_utf8(value).ok()?.split_once(' ')?;
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty()).then(|| token.as_bytes())
}
