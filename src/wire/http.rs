//! API-01/API-02/API-03: bounded, single-request HTTP transport for selected local targets.
use super::messages::Version;
use super::next_request_id;
use crate::profiles::{LoopedError, ProfileError};
use crate::request::{Preflight, Quality, Readiness, StartError};
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub(super) const POLL: Duration = Duration::from_millis(10);
const READ_BUDGET: Duration = Duration::from_secs(10);
const WRITE_BUDGET: Duration = Duration::from_secs(5);
const MAX_HEAD: usize = 16 * 1024;
pub(super) const MAX_HEADERS: usize = 64;
const MAX_BODY: usize = 1024 * 1024;
const REJECT_DRAIN_BUDGET: Duration = Duration::from_millis(50);
const MAX_REJECT_DRAIN: usize = 64 * 1024;

#[derive(Debug)]
pub(super) struct HttpError {
    status: u16,
    message: String,
    code: &'static str,
    /// The method a 405 allows. `None` keeps the binding's default, `POST`.
    allow: Option<&'static str>,
}

impl HttpError {
    pub(super) fn new(status: u16, message: impl Into<String>, code: &'static str) -> Self {
        Self {
            status,
            message: message.into(),
            code,
            allow: None,
        }
    }

    /// Name the method a 405 on this route allows.
    pub(super) fn allowing(mut self, method: &'static str) -> Self {
        self.allow = Some(method);
        self
    }

    pub(super) fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, message, "invalid_request")
    }

    /// The local code stays on the HTTP error envelope; a provider-shaped
    /// terminal reports its own code.
    #[cfg(test)]
    pub(super) fn code(&self) -> &str {
        self.code
    }

    pub(super) fn message(&self) -> &str {
        &self.message
    }

    pub(super) fn status(&self) -> u16 {
        self.status
    }

    pub(super) fn value(&self) -> Value {
        let kind = match self.status {
            401 => "authentication_error",
            429 => "rate_limit_error",
            500..=599 => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error": {"message": self.message, "type": kind, "code": self.code}})
    }

    /// The Anthropic error envelope. Stream error frames omit `request_id`.
    pub(super) fn provider(&self, request_id: Option<&str>) -> Value {
        let kind = match self.status {
            400 | 405 | 408 | 411 | 415 | 417 | 431 | 505 => "invalid_request_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            500..=599 => "api_error",
            _ => "invalid_request_error",
        };
        let error = json!({"type": kind, "message": self.message});
        match request_id {
            Some(id) => json!({"type": "error", "error": error, "request_id": id}),
            None => json!({"type": "error", "error": error}),
        }
    }
}

/// Map an engine preflight failure onto this binding's local status and message.
pub(super) fn start_error(error: StartError) -> HttpError {
    match error {
        StartError::Invalid(message) => HttpError::invalid(message),
        StartError::Profile(error) => profile_error(error),
        StartError::Deadline => HttpError::new(
            408,
            "the request deadline passed before admission",
            "request_timeout",
        ),
        StartError::UnknownModel => HttpError::new(404, "unknown model", "model_not_found"),
        StartError::StateTooLarge(msg) => HttpError::new(400, msg, "state_capacity_exceeded"),
        StartError::StateBusy(msg) => HttpError::new(429, msg, "state_capacity_busy"),
        StartError::Full => HttpError::new(429, "the inference slot is busy", "slot_full"),
        StartError::Unavailable(message) => HttpError::new(503, message, "model_unavailable"),
    }
}

/// The route's status and code for one resolver rejection. The variant decides
/// both; its message is only the human-readable part of the body.
fn profile_error(error: ProfileError) -> HttpError {
    match error {
        ProfileError::UnknownModel | ProfileError::UnqualifiedAlias { .. } => {
            HttpError::new(404, "unknown model", "model_not_found")
        }
        ProfileError::UnsupportedRopeScale { .. } => {
            HttpError::new(503, error.to_string(), "model_unavailable")
        }
        ProfileError::InvalidContextLimit
        | ProfileError::ContextLimitExceeded { .. }
        | ProfileError::UnsupportedQuality
        | ProfileError::ZeroOutput
        | ProfileError::TokenCountOverflow
        | ProfileError::TokenBudgetExceeded { .. } => HttpError::invalid(error.to_string()),
    }
}

/// Map typed selector failures without echoing filenames or request model IDs.
pub(super) fn looped_error(error: LoopedError) -> HttpError {
    match error {
        LoopedError::Profile(error) => profile_error(error),
        LoopedError::UnknownAdapter => HttpError::new(404, "unknown adapter", "unknown_adapter"),
        LoopedError::InvalidSelector => {
            HttpError::new(400, "invalid adapter selector", "invalid_adapter_selector")
        }
        LoopedError::PassesOutOfRange { .. } => HttpError::new(
            400,
            "adapter passes out of range",
            "adapter_passes_out_of_range",
        ),
        LoopedError::UnqualifiedPasses { .. } => HttpError::new(
            400,
            "adapter passes not qualified",
            "adapter_passes_unqualified",
        ),
    }
}

#[derive(Debug)]
pub(super) enum ReadFailure {
    Closed,
    Http(HttpError),
}

impl From<HttpError> for ReadFailure {
    fn from(error: HttpError) -> Self {
        Self::Http(error)
    }
}

/// The body `GET /healthz` returns: liveness and the two readiness stages, with
/// no field left to guess at. Nothing about the route that is being built appears
/// here.
pub(super) fn readiness(readiness: Readiness) -> Value {
    json!({
        "live": readiness.live,
        "count_ready": readiness.count_ready,
        "text_ready": readiness.text_ready,
    })
}

/// A target path served by the bound protocol, before header validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    Health,
    EngineStats,
    Models,
    Chat,
    Messages,
    MessagesCount,
    Responses,
    ResponsesInputTokens,
}

/// A resolved request: its target and, for Messages, the pinned version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    Health,
    EngineStats,
    Models,
    Chat,
    Messages(Version),
    MessagesCount,
    Responses,
    ResponsesInputTokens,
}

/// The request state a recognized inference target fixes before any further
/// validation, so every rejection and response for that request carries it.
#[derive(Default)]
struct Recognized {
    /// The identifier every response for this request echoes.
    request_id: Option<String>,
    /// Anthropic targets echo it in the error envelope body and send it as
    /// `request-id`; the OpenAI-shaped routes send `x-request-id` and keep their
    /// own envelope.
    provider_body: bool,
    /// The quality the client named, once normalized. Only lossless is served.
    quality: Option<Quality>,
}

pub(super) struct Connection<'a> {
    socket: TcpStream,
    shutdown: &'a AtomicBool,
    recognized: Recognized,
    /// Absolute deadline the head and body of this connection's request share.
    /// The engine preflight rejects a request that outlives it.
    deadline: Instant,
}

impl<'a> Connection<'a> {
    pub(super) fn new(socket: TcpStream, shutdown: &'a AtomicBool) -> io::Result<Self> {
        socket.set_nonblocking(true)?;
        socket.set_nodelay(true)?;
        Ok(Self {
            socket,
            shutdown,
            recognized: Recognized::default(),
            deadline: Instant::now() + READ_BUDGET,
        })
    }

    /// The controls an inference target hands its engine: this request's absolute
    /// ingress deadline and the normalized quality extension.
    pub(super) fn preflight(&self) -> Preflight {
        Preflight {
            deadline: Some(self.deadline),
            quality: self.recognized.quality,
        }
    }

    fn stopping(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// Hold this request's ingress deadline still by the time the engine actually
    /// spent queuing it, so a wait does not spend the preflight's remaining
    /// budget. The deadline is shifted, never reset: the engine still receives the
    /// absolute instant its read began with, moved past the queue.
    pub(super) fn defer_deadline(&mut self, queued: Duration) {
        if !queued.is_zero() {
            self.deadline += queued;
        }
    }

    /// M1 accepts one request and requires the client's write side to stay open.
    /// WouldBlock means there is neither EOF nor an unsupported second request.
    pub(super) fn is_live(&self) -> bool {
        !self.stopping()
            && matches!(self.socket.peek(&mut [0]), Err(e)
                if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted))
    }

    pub(super) fn read_body(
        &mut self,
        select: impl Fn(&str) -> Option<Target>,
    ) -> Result<(Route, Vec<u8>), ReadFailure> {
        let deadline = self.deadline;
        let mut buf = Vec::with_capacity(4096);
        let head_end = self.read_head_into(&mut buf, deadline)?;
        let (route, length) = parse_head(&buf[..head_end], select, &mut self.recognized)?;
        let body = self.read_body_tail(buf.split_off(head_end), length)?;
        Ok((route, body))
    }

    fn read_body_tail(&mut self, mut body: Vec<u8>, length: usize) -> Result<Vec<u8>, ReadFailure> {
        if body.len() > length {
            return Err(HttpError::invalid("unexpected bytes after the request body").into());
        }
        let already = body.len();
        body.resize(length, 0);
        let mut rest = &mut body[already..];
        while !rest.is_empty() {
            let n = self.read(rest, self.deadline)?;
            rest = &mut rest[n..];
        }
        Ok(body)
    }

    /// Read one bounded request head into `buf`, keeping any bytes that follow
    /// the terminator for the body reader. Returns the head's end offset.
    fn read_head_into(
        &mut self,
        buf: &mut Vec<u8>,
        deadline: Instant,
    ) -> Result<usize, ReadFailure> {
        let mut block = [0; 4096];
        loop {
            let remaining = MAX_HEAD - buf.len();
            if remaining == 0 {
                return Err(large_head().into());
            }
            let n = self.read(&mut block[..remaining.min(4096)], deadline)?;
            let scan_from = buf.len().saturating_sub(3);
            buf.extend_from_slice(&block[..n]);
            if let Some(offset) = buf[scan_from..].windows(4).position(|w| w == b"\r\n\r\n") {
                return Ok(scan_from + offset + 4);
            }
        }
    }

    /// The Panel selects the route and authenticates from the head before
    /// reading its bounded body. Body-free routes select a length of zero.
    pub(super) fn read_panel<T>(
        &mut self,
        parse: impl FnOnce(&[u8]) -> Result<(T, usize), HttpError>,
    ) -> Result<(T, Vec<u8>), ReadFailure> {
        let mut buf = Vec::with_capacity(4096);
        let end = self.read_head_into(&mut buf, self.deadline)?;
        let (route, length) = parse(&buf[..end])?;
        let body = self.read_body_tail(buf.split_off(end), length)?;
        Ok((route, body))
    }

    fn read(&mut self, dst: &mut [u8], deadline: Instant) -> Result<usize, ReadFailure> {
        loop {
            if self.stopping() {
                return Err(ReadFailure::Closed);
            }
            if Instant::now() >= deadline {
                return Err(HttpError::new(
                    408,
                    "request read deadline exceeded",
                    "request_timeout",
                )
                .into());
            }
            match self.socket.read(dst) {
                Ok(0) => return Err(ReadFailure::Closed),
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Err(ReadFailure::Closed),
            }
        }
    }

    pub(super) fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        let deadline = Instant::now() + WRITE_BUDGET;
        while !bytes.is_empty() {
            if self.stopping() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "server stopping",
                ));
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "response write deadline exceeded",
                ));
            }
            match self.socket.write(bytes) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if !self.is_live() {
                        return Err(io::ErrorKind::BrokenPipe.into());
                    }
                    thread::sleep(POLL);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Header errors can leave unread inbound bytes. Send FIN before a bounded
    /// drain so closing the socket does not immediately reset the error reply.
    pub(super) fn reject(&mut self, error: &HttpError) -> io::Result<()> {
        match error.allow {
            Some(allow) => self.reject_with(error, &[("Allow", allow)]),
            None => {
                self.error(error)?;
                self.finish_reject()
            }
        }
    }

    /// The same bounded rejection with extra response headers, for a listener
    /// whose allowed method differs from the protocol routes.
    pub(super) fn reject_with(
        &mut self,
        error: &HttpError,
        extra: &[(&str, &str)],
    ) -> io::Result<()> {
        let value = self.envelope(error).to_string();
        self.respond(error.status(), "application/json", value.as_bytes(), extra)?;
        self.finish_reject()
    }

    /// The rejection body this request's binding owns: the Anthropic-shaped routes
    /// keep their own envelope, and Chat, Responses and the health route use the
    /// local one.
    fn envelope(&self, error: &HttpError) -> Value {
        match (&self.recognized.request_id, self.recognized.provider_body) {
            (Some(id), true) => error.provider(Some(id)),
            _ => error.value(),
        }
    }

    fn finish_reject(&mut self) -> io::Result<()> {
        self.socket.shutdown(Shutdown::Write)?;
        let deadline = Instant::now() + REJECT_DRAIN_BUDGET;
        let mut block = [0; 4096];
        let mut remaining = MAX_REJECT_DRAIN;
        while remaining > 0 && !self.stopping() && Instant::now() < deadline {
            let limit = remaining.min(block.len());
            match self.socket.read(&mut block[..limit]) {
                Ok(0) => break,
                Ok(n) => remaining -= n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        Ok(())
    }

    pub(super) fn error(&mut self, error: &HttpError) -> io::Result<()> {
        let value = self.envelope(error);
        self.json(error.status, &value)
    }

    /// Append one named SSE frame.
    pub(super) fn event(&mut self, name: &str, value: &Value) -> io::Result<()> {
        self.write(format!("event: {name}\ndata: {value}\n\n").as_bytes())
    }

    pub(super) fn json(&mut self, status: u16, value: &Value) -> io::Result<()> {
        self.write_json(status, &value.to_string())
    }

    pub(super) fn write_json(&mut self, status: u16, body: &str) -> io::Result<()> {
        self.headers(status, "application/json", Some(body.len()))?;
        self.write(body.as_bytes())
    }

    /// Write one bounded response body with caller-owned headers.
    pub(super) fn respond(
        &mut self,
        status: u16,
        media: &str,
        body: &[u8],
        extra: &[(&str, &str)],
    ) -> io::Result<()> {
        self.headers_with(status, media, Some(body.len()), extra)?;
        self.write(body)
    }

    pub(super) fn start_sse(&mut self) -> io::Result<()> {
        self.headers(200, "text/event-stream", None)
    }

    fn headers(&mut self, status: u16, media: &str, length: Option<usize>) -> io::Result<()> {
        self.headers_with(status, media, length, &[])
    }

    pub(super) fn headers_with(
        &mut self,
        status: u16,
        media: &str,
        length: Option<usize>,
        extra: &[(&str, &str)],
    ) -> io::Result<()> {
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            409 => "Conflict",
            411 => "Length Required",
            413 => "Payload Too Large",
            415 => "Unsupported Media Type",
            417 => "Expectation Failed",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            504 => "Gateway Timeout",
            505 => "HTTP Version Not Supported",
            _ => "Error",
        };
        let mut headers = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: {media}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
        );
        if let Some(length) = length {
            headers.push_str(&format!("Content-Length: {length}\r\n"));
        }
        if status == 405
            && !extra
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case("allow"))
        {
            headers.push_str("Allow: POST\r\n");
        }
        for (name, value) in extra {
            headers.push_str(&format!("{name}: {value}\r\n"));
        }
        if let Some(id) = &self.recognized.request_id {
            let name = if self.recognized.provider_body {
                "request-id"
            } else {
                "x-request-id"
            };
            headers.push_str(&format!("{name}: {id}\r\n"));
        }
        headers.push_str("\r\n");
        self.write(headers.as_bytes())
    }
}

fn large_head() -> HttpError {
    HttpError::new(
        431,
        "request headers exceed the wire limit",
        "headers_too_large",
    )
}

/// The health route takes no body at all, so a framed, encoded or body-bearing GET
/// is refused instead of being read as an empty request. Only an absent or exact
/// zero `Content-Length` is accepted, and `Expect` never applies.
fn body_free_framing(headers: &[httparse::Header<'_>]) -> Result<(), HttpError> {
    if one_header(headers, "transfer-encoding")?.is_some() {
        return Err(HttpError::invalid(
            "Transfer-Encoding is not supported; this route takes no body",
        ));
    }
    if one_header(headers, "expect")?.is_some() {
        return Err(HttpError::new(
            417,
            "Expect is not supported",
            "unsupported_expectation",
        ));
    }
    if let Some(raw) = one_header(headers, "content-length")? {
        if raw.is_empty() || !raw.iter().all(u8::is_ascii_digit) {
            return Err(HttpError::invalid("invalid Content-Length"));
        }
        if raw.iter().any(|digit| *digit != b'0') {
            return Err(HttpError::invalid("this route takes no request body"));
        }
    }
    Ok(())
}

fn parse_head(
    bytes: &[u8],
    select: impl Fn(&str) -> Option<Target>,
    recognized: &mut Recognized,
) -> Result<(Route, usize), HttpError> {
    if bytes.starts_with(b"\r\n")
        || bytes
            .iter()
            .enumerate()
            .any(|(i, b)| *b == b'\n' && (i == 0 || bytes[i - 1] != b'\r'))
    {
        return Err(HttpError::invalid("expected CRLF HTTP request lines"));
    }
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut req = httparse::Request::new(&mut headers);
    match req.parse(bytes) {
        Ok(httparse::Status::Complete(n)) if n == bytes.len() => {}
        Err(httparse::Error::TooManyHeaders) => return Err(large_head()),
        _ => return Err(HttpError::invalid("malformed HTTP request headers")),
    }
    if req.version != Some(1) {
        return Err(HttpError::new(
            505,
            "only HTTP/1.1 is supported",
            "unsupported_http_version",
        ));
    }
    if !one_header(req.headers, "host")?.is_some_and(loopback_host) {
        return Err(HttpError::new(
            403,
            "Host must name a loopback address or localhost",
            "invalid_host",
        ));
    }
    if one_header(req.headers, "origin")?.is_some() {
        return Err(HttpError::new(
            403,
            "browser-origin requests are not supported",
            "unsupported_origin",
        ));
    }
    let path = req.path.unwrap_or_default();
    let Some(target) = select(path) else {
        return Err(HttpError::new(404, "route not found", "not_found"));
    };
    // Read-only local routes take no body and fix no inference request ID.
    if matches!(
        target,
        Target::Health | Target::EngineStats | Target::Models
    ) {
        if req.method != Some("GET") {
            return Err(
                HttpError::new(405, "this route requires GET", "method_not_allowed")
                    .allowing("GET"),
            );
        }
        body_free_framing(req.headers)?;
        let route = match target {
            Target::Health => Route::Health,
            Target::EngineStats => Route::EngineStats,
            Target::Models => Route::Models,
            _ => unreachable!(),
        };
        return Ok((route, 0));
    }
    // Fix the provider identifier as soon as the exact target is recognized, so
    // every rejection from here on, including 405, carries it. Only an
    // Anthropic-shaped target repeats it in the body envelope.
    recognized.request_id = Some(next_request_id());
    recognized.provider_body = matches!(target, Target::Messages | Target::MessagesCount);
    if req.method != Some("POST") {
        return Err(HttpError::new(
            405,
            "this route requires POST",
            "method_not_allowed",
        ));
    }
    let route = match target {
        Target::Health | Target::EngineStats | Target::Models => unreachable!(),
        Target::Chat => Route::Chat,
        Target::Responses => Route::Responses,
        Target::ResponsesInputTokens => Route::ResponsesInputTokens,
        Target::Messages | Target::MessagesCount => {
            let version = one_header(req.headers, "anthropic-version")?
                .and_then(Version::parse)
                .ok_or_else(|| {
                    HttpError::invalid(
                        "anthropic-version must be exactly one 2023-06-01 or 2026-10-21 value",
                    )
                })?;
            if one_header(req.headers, "anthropic-beta")?.is_some() {
                return Err(HttpError::invalid("anthropic-beta is not supported"));
            }
            match target {
                Target::Messages => Route::Messages(version),
                _ => Route::MessagesCount,
            }
        }
    };
    if one_header(req.headers, "transfer-encoding")?.is_some() {
        return Err(HttpError::invalid(
            "Transfer-Encoding is not supported; send Content-Length",
        ));
    }
    if one_header(req.headers, "expect")?.is_some() {
        return Err(HttpError::new(
            417,
            "Expect is not supported",
            "unsupported_expectation",
        ));
    }
    recognized.quality = match one_header(req.headers, "x-engine-quality")? {
        None => None,
        Some(b"lossless") => Some(Quality::Lossless),
        Some(_) => {
            return Err(HttpError::invalid(
                "only X-Engine-Quality: lossless is supported",
            ));
        }
    };
    let length = json_body_length(req.headers, MAX_BODY, "request body exceeds 1 MiB")?;
    Ok((route, length))
}

/// Validate the common JSON framing before allocating the selected body size.
pub(super) fn json_body_length(
    headers: &[httparse::Header<'_>],
    limit: usize,
    too_large: &'static str,
) -> Result<usize, HttpError> {
    if one_header(headers, "content-encoding")?.is_some()
        || !one_header(headers, "content-type")?.is_some_and(json_media)
    {
        return Err(HttpError::new(
            415,
            "expected uncompressed application/json",
            "unsupported_media_type",
        ));
    }
    let raw = one_header(headers, "content-length")?
        .ok_or_else(|| HttpError::new(411, "Content-Length is required", "length_required"))?;
    if raw.is_empty() || !raw.iter().all(u8::is_ascii_digit) {
        return Err(HttpError::invalid("invalid Content-Length"));
    }
    let mut length = 0;
    for &b in raw {
        length = length * 10 + usize::from(b - b'0');
        if length > limit {
            return Err(HttpError::new(413, too_large, "body_too_large"));
        }
    }
    Ok(length)
}

pub(super) fn one_header<'a>(
    headers: &[httparse::Header<'a>],
    name: &str,
) -> Result<Option<&'a [u8]>, HttpError> {
    let mut values = headers.iter().filter(|h| h.name.eq_ignore_ascii_case(name));
    let first = values.next().map(|h| h.value);
    if values.next().is_some() {
        return Err(HttpError::invalid(format!("duplicate {name} header")));
    }
    Ok(first)
}

fn valid_port(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

fn loopback_host(value: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(value) else {
        return false;
    };
    if let Some(ipv6) = s.strip_prefix('[') {
        return ipv6.split_once(']').is_some_and(|(host, suffix)| {
            host.parse::<Ipv6Addr>().is_ok_and(|ip| ip.is_loopback())
                && (suffix.is_empty() || suffix.strip_prefix(':').is_some_and(valid_port))
        });
    }
    let host = match s.split_once(':') {
        Some((host, port)) if valid_port(port) => host,
        Some(_) => return false,
        None => s,
    };
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
}

fn json_media(value: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(value) else {
        return false;
    };
    let (media, parameters) = s.split_once(';').map_or((s, None), |(m, p)| (m, Some(p)));
    media.trim().eq_ignore_ascii_case("application/json")
        && parameters.is_none_or(|p| {
            p.split_once('=').is_some_and(|(key, value)| {
                key.trim().eq_ignore_ascii_case("charset")
                    && ["utf-8", "\"utf-8\""]
                        .iter()
                        .any(|encoding| value.trim().eq_ignore_ascii_case(encoding))
            })
        })
}
