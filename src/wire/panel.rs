//! API-07: the operator Panel listener. One packaged, self-contained document
//! and authenticated status, statistics and one-field apply on its own socket.
//!
//! The listener never shares the inference binding: it accepts only the exact
//! host and port it bound, an optional exactly matching Origin, and no CORS
//! header. Authentication is one operator bearer token resolved at startup; the
//! token, its environment reference and its value never appear in a response,
//! status body, error or `Debug` output.

use super::http::{Connection, HttpError, MAX_HEADERS, ReadFailure, json_body_length, one_header};
use crate::config::{ApplyError, ApplyOutcome, ApplyStore, StartupOptions};
use crate::request::ChatEngine;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::fmt;
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// The packaged document compiled into the binary. It declares the same API
/// version this listener implements.
const HTML: &str = include_str!("../../web/panel/panel.html");
/// The management API version this release serves; apply requires this exact
/// version. OPS-02 versions its statistics envelope independently.
pub(super) const API: &str = "1.2";
/// The one OPS-02 envelope version this listener forwards unchanged.
const STATS_VERSION: u64 = 1;
const HTML_MEDIA: &str = "text/html; charset=utf-8";
const DOCUMENT_PATH: &str = "/panel/";
const STATUS_PATH: &str = "/panel/api/status";
const STATS_PATH: &str = "/panel/api/stats";
const APPLY_PATH: &str = "/panel/api/apply";
const MAX_APPLY_BODY: usize = 1024;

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
    store: Option<ApplyStore>,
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
        Ok(Some(Self {
            addr,
            token,
            store: ApplyStore::from_startup(config),
        }))
    }

    #[cfg(test)]
    pub(super) fn fail_next_apply_at_rename(&self) {
        self.store.as_ref().unwrap().fail_before_rename();
    }

    pub(super) fn into_parts(self) -> (SocketAddr, PanelToken, Option<ApplyStore>) {
        (self.addr, self.token, self.store)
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
    pub default_max_tokens: usize,
    pub models: Arc<super::models::ModelRoutes>,
}

/// A bound Panel socket. The boot owner binds it beside the inference listener
/// and serves both under the same shutdown. The statistics route reads the same
/// engine the inference listener serves from, through `ChatEngine::engine_stats`,
/// so one publication feeds both routes without a second collector.
pub(super) struct PanelServer {
    listener: TcpListener,
    authority: String,
    token: PanelToken,
    status: PanelStatus,
    store: Option<ApplyStore>,
    engine: Arc<dyn ChatEngine>,
    csp: String,
}

impl PanelServer {
    pub(super) fn bind(
        addr: SocketAddr,
        token: PanelToken,
        status: PanelStatus,
        store: Option<ApplyStore>,
        engine: Arc<dyn ChatEngine>,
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
            status,
            store,
            engine,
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
            store,
            engine,
            csp,
        } = self;
        let ui_hash = hex(&Sha256::digest(HTML.as_bytes()));
        // An old tab may outlive a restart that loaded an external edit with
        // the same YAML revision. Tie its apply request to this boot as well.
        let edit_epoch = super::next_id("panel_");
        let panel = PanelView {
            token: &token,
            authority: &authority,
            status: &status,
            store: store.as_ref(),
            csp: &csp,
            ui_hash: &ui_hash,
            edit_epoch: &edit_epoch,
        };
        super::accept_loop(
            listener,
            shutdown,
            Some(local_stop),
            "daflash-panel-http",
            |socket, stop| serve_connection(socket, &panel, engine.as_ref(), stop),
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
fn status_body(panel: &PanelView<'_>) -> Value {
    let status = panel.status;
    let (revision, cap) = panel.store.map_or(
        (status.revision, status.default_max_tokens),
        ApplyStore::snapshot,
    );
    json!({
        "api": API,
        "source": "builtin",
        "ui_sha256": panel.ui_hash,
        "revision": revision,
        "base_revision": revision.to_string(),
        "edit_epoch": panel.edit_epoch,
        "apply_enabled": panel.store.is_some(),
        "looped_adapters": status.models.operator_status(),
        "effective": {
            "profiles.context_limit": status.context_limit,
            "slots.limit": status.slot_limit,
            "scheduler.state_budget_mib": status.state_budget_mib,
            "wire.default_max_tokens": cap,
        },
    })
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
    Stats,
    Apply,
}

struct PanelView<'a> {
    token: &'a PanelToken,
    authority: &'a str,
    status: &'a PanelStatus,
    store: Option<&'a ApplyStore>,
    csp: &'a str,
    ui_hash: &'a str,
    edit_epoch: &'a str,
}

fn serve_connection(
    socket: TcpStream,
    panel: &PanelView<'_>,
    engine: &dyn ChatEngine,
    stop: &AtomicBool,
) -> io::Result<()> {
    let mut conn = Connection::new(socket, stop)?;
    let (route, body) = match conn.read_panel(|head| parse(head, panel.authority, panel.token)) {
        Ok(request) => request,
        Err(ReadFailure::Closed) => return Ok(()),
        Err(ReadFailure::Http(error)) => return conn.reject(&error),
    };
    match route {
        Route::Document => conn.respond(
            200,
            HTML_MEDIA,
            HTML.as_bytes(),
            &[
                ("Content-Security-Policy", panel.csp),
                ("Referrer-Policy", "no-referrer"),
                ("X-Frame-Options", "DENY"),
            ],
        ),
        Route::Status => conn.json(200, &status_body(panel)),
        Route::Stats => match stats_body(engine.engine_stats()) {
            Ok(body) => conn.respond(200, "application/json", body.as_bytes(), &[]),
            Err(error) => conn.reject(&error),
        },
        Route::Apply => match apply(panel, &body) {
            Ok(result) => conn.json(200, &result),
            Err(error) => conn.reject(&error),
        },
    }
}

/// Decode each member with the existing JSON codec. Parsing the entire object
/// as a Map first would silently discard duplicate keys on this write route.
fn apply_fields(body: &[u8]) -> Result<Map<String, Value>, HttpError> {
    fn trim(bytes: &[u8]) -> &[u8] {
        let spaces = bytes
            .iter()
            .take_while(|&&byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
            .count();
        &bytes[spaces..]
    }

    fn token(bytes: &mut &[u8]) -> Option<Value> {
        let mut tokens = serde_json::Deserializer::from_slice(bytes).into_iter::<Value>();
        let value = tokens.next()?.ok()?;
        *bytes = trim(&bytes[tokens.byte_offset()..]);
        Some(value)
    }

    fn parse(body: &[u8]) -> Option<Map<String, Value>> {
        let mut bytes = trim(trim(body).strip_prefix(b"{")?);
        let mut fields = Map::new();
        loop {
            let Value::String(key) = token(&mut bytes)? else {
                return None;
            };
            if !matches!(
                key.as_str(),
                "api" | "edit_epoch" | "base_revision" | "default_max_tokens"
            ) {
                return None;
            }
            bytes = trim(bytes.strip_prefix(b":")?);
            let value = token(&mut bytes)?;
            if fields.insert(key, value).is_some() {
                return None;
            }
            if let Some(tail) = bytes.strip_prefix(b"}") {
                return (trim(tail).is_empty() && fields.len() == 4).then_some(fields);
            }
            bytes = trim(bytes.strip_prefix(b",")?);
        }
    }

    parse(body).ok_or_else(|| {
        HttpError::invalid(
            "expected api, edit_epoch, base_revision and default_max_tokens once each",
        )
    })
}

fn config_conflict() -> HttpError {
    HttpError::new(
        409,
        "the Panel boot, YAML revision or file changed; review before applying again",
        "config_conflict",
    )
}

fn apply(panel: &PanelView<'_>, body: &[u8]) -> Result<Value, HttpError> {
    let input = apply_fields(body)?;
    let api = input["api"]
        .as_str()
        .ok_or_else(|| HttpError::invalid("api must be a string"))?;
    if api != API {
        return Err(HttpError::new(
            409,
            "reload the Panel before applying",
            "panel_api_mismatch",
        ));
    }
    // Decimal string: browsers must not round a YAML u64 revision.
    let base = input["base_revision"]
        .as_str()
        .and_then(|text| {
            text.parse::<u64>()
                .ok()
                .filter(|base| base.to_string() == text)
        })
        .ok_or_else(|| HttpError::invalid("base_revision must be a canonical decimal string"))?;
    let epoch = input["edit_epoch"]
        .as_str()
        .ok_or_else(|| HttpError::invalid("edit_epoch must be a string"))?;
    if epoch != panel.edit_epoch {
        return Err(config_conflict());
    }
    let store = panel.store.ok_or_else(|| {
        HttpError::new(
            503,
            "no writable startup file is attached",
            "apply_unavailable",
        )
    })?;
    let cap = input["default_max_tokens"]
        .as_u64()
        .and_then(|cap| usize::try_from(cap).ok())
        .ok_or_else(|| {
            HttpError::invalid("default_max_tokens must be an integer from 1 to 4096")
        })?;
    let result = store.apply(base, cap).map_err(|error| match error {
        ApplyError::Invalid => {
            HttpError::invalid("invalid default_max_tokens or revision exhausted")
        }
        ApplyError::Conflict => config_conflict(),
        ApplyError::Write => HttpError::new(
            500,
            "the configuration could not be saved",
            "config_write_failed",
        ),
    })?;
    let (outcome, revision, cap, durable) = match result {
        ApplyOutcome::Applied {
            revision,
            default_max_tokens,
            durable,
        } => ("applied", revision, default_max_tokens, Some(durable)),
        ApplyOutcome::Unchanged {
            revision,
            default_max_tokens,
            // No sync was attempted, so this is not a new durability assertion.
        } => ("unchanged", revision, default_max_tokens, None),
    };
    Ok(
        json!({"outcome": outcome, "base_revision": revision.to_string(), "default_max_tokens": cap, "durable": durable}),
    )
}

/// The OPS-02 v1 envelope this route forwards, unchanged: the producer's states
/// and values are preserved, including a numeric zero and an explicitly unknown
/// `null`. A producer that reports another version, an unknown state or a shape
/// v1 does not describe answers one static error, so the Panel never relays a
/// payload it cannot interpret and never discloses it in the rejection.
fn stats_body(value: Value) -> Result<String, HttpError> {
    let supported = matches!(
        value.get("version").and_then(Value::as_u64),
        Some(STATS_VERSION)
    ) && value.get("dropped_events").is_some_and(Value::is_u64)
        && match value.get("status").and_then(Value::as_str) {
            // `ok` names a measurement, so it carries an image; the other two
            // states may legitimately have none.
            Some("ok") => value.get("snapshot").is_some_and(Value::is_object),
            Some("stale" | "unavailable") => value
                .get("snapshot")
                .is_some_and(|snapshot| snapshot.is_object() || snapshot.is_null()),
            _ => false,
        };
    if !supported {
        return Err(HttpError::new(
            500,
            "the engine statistics envelope is not a supported v1 snapshot",
            "unsupported_stats_version",
        ));
    }
    Ok(value.to_string())
}

fn parse(head: &[u8], authority: &str, token: &PanelToken) -> Result<(Route, usize), HttpError> {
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
    if one_header(req.headers, "expect")?.is_some() {
        return Err(HttpError::new(
            417,
            "Expect is not supported",
            "unsupported_expectation",
        ));
    }
    let route = match req.path.unwrap_or_default() {
        DOCUMENT_PATH => Route::Document,
        STATUS_PATH => Route::Status,
        STATS_PATH => Route::Stats,
        APPLY_PATH => Route::Apply,
        _ => return Err(HttpError::new(404, "route not found", "not_found")),
    };
    let method = if route == Route::Apply { "POST" } else { "GET" };
    if req.method != Some(method) {
        return Err(HttpError::new(
            405,
            "method not allowed on this route",
            "method_not_allowed",
        )
        .allowing(method));
    }
    let length = if route == Route::Apply {
        json_body_length(req.headers, MAX_APPLY_BODY, "apply body exceeds 1 KiB")?
    } else {
        if one_header(req.headers, "content-length")?.is_some_and(|value| value != b"0") {
            return Err(HttpError::invalid("this route takes no request body"));
        }
        0
    };
    if route != Route::Document
        && !bearer(req.headers).is_some_and(|presented| token.matches(presented))
    {
        return Err(HttpError::new(
            401,
            "a valid Bearer token is required",
            "unauthorized",
        ));
    }
    Ok((route, length))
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
