//! API-01/API-02: bounded, single-request HTTP transport for a selected local target.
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
const MAX_BODY: usize = 1024 * 1024;
const REJECT_DRAIN_BUDGET: Duration = Duration::from_millis(50);
const MAX_REJECT_DRAIN: usize = 64 * 1024;

#[derive(Debug)]
pub(super) struct HttpError {
    status: u16,
    message: String,
    code: &'static str,
}

impl HttpError {
    pub(super) fn new(status: u16, message: impl Into<String>, code: &'static str) -> Self {
        Self {
            status,
            message: message.into(),
            code,
        }
    }

    pub(super) fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, message, "invalid_request")
    }

    pub(super) fn value(&self) -> Value {
        let kind = match self.status {
            429 => "rate_limit_error",
            500..=599 => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error": {"message": self.message, "type": kind, "code": self.code}})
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

pub(super) enum RequestTarget {
    Chat,
    #[cfg(test)]
    ResponsesInputTokens,
}

impl RequestTarget {
    fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            #[cfg(test)]
            Self::ResponsesInputTokens => "/v1/responses/input_tokens",
        }
    }
}

pub(super) struct Connection<'a> {
    socket: TcpStream,
    shutdown: &'a AtomicBool,
}

impl<'a> Connection<'a> {
    pub(super) fn new(socket: TcpStream, shutdown: &'a AtomicBool) -> io::Result<Self> {
        socket.set_nonblocking(true)?;
        socket.set_nodelay(true)?;
        Ok(Self { socket, shutdown })
    }

    fn stopping(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// M1 accepts one request and requires the client's write side to stay open.
    /// WouldBlock means there is neither EOF nor an unsupported second request.
    pub(super) fn is_live(&self) -> bool {
        !self.stopping()
            && matches!(self.socket.peek(&mut [0]), Err(e)
                if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted))
    }

    pub(super) fn read_body(&mut self, target: RequestTarget) -> Result<Vec<u8>, ReadFailure> {
        let deadline = Instant::now() + READ_BUDGET;
        let mut buf = Vec::with_capacity(4096);
        let mut block = [0; 4096];
        let head_end = loop {
            let remaining = MAX_HEAD - buf.len();
            if remaining == 0 {
                return Err(large_head().into());
            }
            let n = self.read(&mut block[..remaining.min(4096)], deadline)?;
            let scan_from = buf.len().saturating_sub(3);
            buf.extend_from_slice(&block[..n]);
            if let Some(offset) = buf[scan_from..].windows(4).position(|w| w == b"\r\n\r\n") {
                break scan_from + offset + 4;
            }
        };
        let length = parse_head(&buf[..head_end], target)?;
        let mut body = buf.split_off(head_end);
        if body.len() > length {
            return Err(HttpError::invalid("unexpected bytes after the request body").into());
        }
        let already = body.len();
        body.resize(length, 0);
        let mut rest = &mut body[already..];
        while !rest.is_empty() {
            let n = self.read(rest, deadline)?;
            rest = &mut rest[n..];
        }
        Ok(body)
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
        self.error(error)?;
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
        self.json(error.status, &error.value())
    }

    pub(super) fn json(&mut self, status: u16, value: &Value) -> io::Result<()> {
        self.write_json(status, &value.to_string())
    }

    pub(super) fn write_json(&mut self, status: u16, body: &str) -> io::Result<()> {
        self.headers(status, "application/json", Some(body.len()))?;
        self.write(body.as_bytes())
    }

    pub(super) fn start_sse(&mut self) -> io::Result<()> {
        self.headers(200, "text/event-stream", None)
    }

    fn headers(&mut self, status: u16, media: &str, length: Option<usize>) -> io::Result<()> {
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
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
        if status == 405 {
            headers.push_str("Allow: POST\r\n");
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

fn parse_head(bytes: &[u8], target: RequestTarget) -> Result<usize, HttpError> {
    if bytes.starts_with(b"\r\n")
        || bytes
            .iter()
            .enumerate()
            .any(|(i, b)| *b == b'\n' && (i == 0 || bytes[i - 1] != b'\r'))
    {
        return Err(HttpError::invalid("expected CRLF HTTP request lines"));
    }
    let mut headers = [httparse::EMPTY_HEADER; 64];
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
    if req.path != Some(target.path()) {
        return Err(HttpError::new(404, "route not found", "not_found"));
    }
    if req.method != Some("POST") {
        return Err(HttpError::new(
            405,
            "this route requires POST",
            "method_not_allowed",
        ));
    }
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
    if one_header(req.headers, "x-engine-quality")?.is_some_and(|v| v != b"lossless") {
        return Err(HttpError::invalid(
            "only X-Engine-Quality: lossless is supported",
        ));
    }
    if one_header(req.headers, "content-encoding")?.is_some()
        || !one_header(req.headers, "content-type")?.is_some_and(json_media)
    {
        return Err(HttpError::new(
            415,
            "expected uncompressed application/json",
            "unsupported_media_type",
        ));
    }
    let raw = one_header(req.headers, "content-length")?
        .ok_or_else(|| HttpError::new(411, "Content-Length is required", "length_required"))?;
    if raw.is_empty() || !raw.iter().all(u8::is_ascii_digit) {
        return Err(HttpError::invalid("invalid Content-Length"));
    }
    let mut length = 0;
    for &b in raw {
        length = length * 10 + usize::from(b - b'0');
        if length > MAX_BODY {
            return Err(HttpError::new(
                413,
                "request body exceeds 1 MiB",
                "body_too_large",
            ));
        }
    }
    Ok(length)
}

fn one_header<'a>(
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
