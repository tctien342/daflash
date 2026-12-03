//! API-01/API-02/API-03/API-04: the local loopback Chat, Messages and Responses binding.
mod body;
mod boot;
mod chat;
mod http;
mod image;
mod messages;
mod models;
mod panel;
mod pump;
mod responses;

pub use boot::{Boot, CliSettings, EffectiveSettings};
pub use panel::PanelConfig;

// The provider-count candidate is compiled only by the library test target.
#[cfg(test)]
mod provider_count;

use crate::request::{ChatEngine, StartError};
use http::{Connection, POLL, ReadFailure, Route, Target};
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_CONNECTIONS: usize = 8;

/// A response, item or request identifier unique within this process. Providers
/// distinguish ids only by this prefix plus the timestamp and counter suffix.
pub(super) fn next_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "{prefix}df_{:x}_{:x}",
        since_epoch.as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

/// The identifier every response for one recognized inference request echoes:
/// `request-id` on the Anthropic-shaped routes, `x-request-id` on the OpenAI ones.
pub(super) fn next_request_id() -> String {
    next_id("req_")
}

/// An unauthenticated, loopback-only HTTP listener. The caller supplies the engine.
pub struct Server {
    listener: BoundChat,
    engine: Arc<dyn ChatEngine>,
}

impl Server {
    /// Bind an explicit loopback address. Port zero selects a free local port.
    pub fn bind(addr: SocketAddr, engine: Arc<dyn ChatEngine>) -> io::Result<Self> {
        let listener = BoundChat::bind(addr)?;
        Ok(Self { listener, engine })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Stop accepting when `shutdown` becomes true, close active sockets, and join
    /// the transport workers. Engine jobs drain independently after receiver drop.
    /// `ChatEngine::start` must return promptly; inference runs behind its receiver.
    pub fn serve(self, shutdown: &AtomicBool) -> io::Result<()> {
        let Self { listener, engine } = self;
        listener.serve(engine.as_ref(), &boot::WireDefaults::default(), shutdown)
    }
}

/// A bound protocol socket that does not own an engine.
pub(crate) struct BoundChat {
    listener: TcpListener,
}

/// The target one exact path names. Everything else is 404, so a request only
/// ever reaches the decoder of the route it addressed.
fn target(path: &str) -> Option<Target> {
    match path {
        "/healthz" => Some(Target::Health),
        "/v1/engine/stats" => Some(Target::EngineStats),
        "/v1/models" => Some(Target::Models),
        "/v1/chat/completions" => Some(Target::Chat),
        "/v1/messages" => Some(Target::Messages),
        "/v1/messages/count_tokens" => Some(Target::MessagesCount),
        "/v1/responses" => Some(Target::Responses),
        "/v1/responses/input_tokens" => Some(Target::ResponsesInputTokens),
        _ => None,
    }
}

impl BoundChat {
    pub(crate) fn bind(addr: SocketAddr) -> io::Result<Self> {
        if !addr.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Chat must bind a loopback address",
            ));
        }
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self { listener })
    }

    pub(crate) fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    fn serve(
        self,
        engine: &dyn ChatEngine,
        defaults: &boot::WireDefaults,
        shutdown: &AtomicBool,
    ) -> io::Result<()> {
        let Self { listener } = self;
        accept_loop(listener, shutdown, None, "daflash-http", |socket, stop| {
            serve_connection(socket, engine, defaults, stop)
        })
    }
}

/// One bounded accept loop shared by the protocol and Panel listeners. It owns
/// the listener, spawns at most `MAX_CONNECTIONS` workers, and on shutdown or a
/// fatal accept/worker-spawn error closes the listener, signals connection stop
/// and joins every worker before returning.
fn accept_loop<F>(
    listener: TcpListener,
    shutdown: &AtomicBool,
    fatal: Option<&AtomicBool>,
    worker_name: &'static str,
    handle: F,
) -> io::Result<()>
where
    F: Fn(TcpStream, &AtomicBool) -> io::Result<()> + Sync,
{
    let stop_connections = AtomicBool::new(false);
    let stopping = || {
        shutdown.load(Ordering::Acquire) || fatal.is_some_and(|fatal| fatal.load(Ordering::Acquire))
    };
    thread::scope(|scope| {
        let mut workers: Vec<thread::ScopedJoinHandle<'_, ()>> =
            Vec::with_capacity(MAX_CONNECTIONS);
        let result = loop {
            if stopping() {
                break Ok(());
            }
            let mut i = 0;
            while i < workers.len() {
                if workers[i].is_finished() {
                    let _ = workers.swap_remove(i).join();
                } else {
                    i += 1;
                }
            }
            if workers.len() == MAX_CONNECTIONS {
                thread::sleep(POLL);
                continue;
            }
            match listener.accept() {
                Ok((socket, peer)) if peer.ip().is_loopback() => {
                    let stop = &stop_connections;
                    let handle = &handle;
                    match thread::Builder::new()
                        .name(worker_name.into())
                        .spawn_scoped(scope, move || {
                            let _ = handle(socket, stop);
                        }) {
                        Ok(worker) => workers.push(worker),
                        Err(error) => break Err(error),
                    }
                }
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        drop(listener);
        stop_connections.store(true, Ordering::Release);
        for worker in workers {
            let _ = worker.join();
        }
        result
    })
}

fn serve_connection(
    socket: TcpStream,
    engine: &dyn ChatEngine,
    defaults: &boot::WireDefaults,
    stop: &AtomicBool,
) -> io::Result<()> {
    let mut conn = Connection::new(socket, stop)?;
    let (route, body) = match conn.read_body(target) {
        Ok(received) => received,
        Err(ReadFailure::Closed) => return Ok(()),
        Err(ReadFailure::Http(error)) => return conn.reject(&error),
    };
    match route {
        Route::Health => {
            if !conn.is_live() {
                return Ok(());
            }
            conn.json(200, &http::readiness(engine.readiness()))
        }
        Route::EngineStats => {
            if !conn.is_live() {
                return Ok(());
            }
            conn.json(200, &engine.engine_stats())
        }
        Route::Models => conn.json(200, &models::ModelRoutes::discovery()),
        Route::Chat => {
            let chat = match chat::decode(&body, defaults.max_tokens()) {
                Ok(chat) => chat,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            let (model, context_limit) = chat.model_selector();
            if let Err(error) = defaults.models.require_loaded(model, context_limit) {
                return conn.error(&error);
            }
            if !await_startup(&mut conn, engine)? {
                return Ok(());
            }
            chat::complete(&mut conn, engine, chat)
        }
        Route::Messages(version) => {
            let create = match messages::decode_create(version, &body) {
                Ok(create) => create,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            if let Err(error) = defaults.models.require_loaded(create.request.model(), None) {
                return conn.error(&error);
            }
            if !await_startup(&mut conn, engine)? {
                return Ok(());
            }
            messages::create(&mut conn, engine, create.request, create.stream)
        }
        Route::MessagesCount => {
            let count = match messages::decode_count(&body) {
                Ok(count) => count,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            if let Err(error) = defaults.models.require_loaded(count.model(), None) {
                return conn.error(&error);
            }
            messages::count(&mut conn, engine, count)
        }
        Route::Responses => {
            let create = match responses::decode_create(&body, defaults.max_tokens()) {
                Ok(create) => create,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            if let Err(error) = defaults.models.require_loaded(create.model(), None) {
                return conn.error(&error);
            }
            if !await_startup(&mut conn, engine)? {
                return Ok(());
            }
            responses::create(&mut conn, engine, create)
        }
        Route::ResponsesInputTokens => {
            let count = match responses::decode_count(&body) {
                Ok(count) => count,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            if let Err(error) = defaults.models.require_loaded(&count.model, None) {
                return conn.error(&error);
            }
            responses::count(&mut conn, engine, count)
        }
    }
}

#[cfg(test)]
mod panel_tests;
#[cfg(test)]
mod tests;

/// The one message a startup refusal answers: no stage, cause or timeline of the
/// build reaches a client.
const STARTUP_OVERLOAD: &str = "the model is not ready for a request";

/// Hold a decoded generation request in the engine's one bounded startup wait
/// before dispatch. Only the time it actually spent queued is held still on its
/// ingress deadline, a full or expired wait answers overload with `Retry-After`,
/// a failed startup answers a generic unavailability, and a client that left while
/// queued gets no response at all. `false` means nothing more may be written.
fn await_startup(conn: &mut Connection<'_>, engine: &dyn ChatEngine) -> io::Result<bool> {
    let queued = match engine.wait_for_startup(&|| conn.is_live()) {
        Ok(queued) => queued,
        Err(error) => {
            if !conn.is_live() {
                return Ok(false);
            }
            let (error, extra) = match error {
                StartError::Full => (
                    http::HttpError::new(429, STARTUP_OVERLOAD, "startup_overload"),
                    &[("Retry-After", "1")][..],
                ),
                _ => (
                    http::HttpError::new(503, STARTUP_OVERLOAD, "model_unavailable"),
                    &[][..],
                ),
            };
            conn.reject_with(&error, extra)?;
            return Ok(false);
        }
    };
    if !conn.is_live() {
        return Ok(false);
    }
    conn.defer_deadline(queued);
    Ok(true)
}
