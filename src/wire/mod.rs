//! API-01/API-04: the M1 loopback Chat Completions binding.
mod chat;
mod http;

// Provider candidates are compiled only by the library test target.
#[cfg(test)]
mod provider_count;
#[cfg(test)]
mod responses_count;

use crate::request::ChatEngine;
use http::{Connection, POLL, ReadFailure, RequestTarget};
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const MAX_CONNECTIONS: usize = 8;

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
        listener.serve(engine.as_ref(), shutdown)
    }
}

/// A bound Chat socket that does not own an engine.
pub(crate) struct BoundChat {
    listener: TcpListener,
}

#[derive(Clone, Copy)]
enum Binding<'a> {
    Chat(&'a dyn ChatEngine),
    #[cfg(test)]
    Count(&'a responses_count::SelectedTextCount),
}

impl Binding<'_> {
    fn target(self) -> RequestTarget {
        match self {
            Self::Chat(_) => RequestTarget::Chat,
            #[cfg(test)]
            Self::Count(_) => RequestTarget::ResponsesInputTokens,
        }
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

    pub(crate) fn serve(self, engine: &dyn ChatEngine, shutdown: &AtomicBool) -> io::Result<()> {
        self.serve_bound(Binding::Chat(engine), shutdown)
    }

    fn serve_bound(self, binding: Binding<'_>, shutdown: &AtomicBool) -> io::Result<()> {
        let Self { listener } = self;
        let stop_connections = AtomicBool::new(false);
        thread::scope(|scope| {
            let mut workers: Vec<thread::ScopedJoinHandle<'_, ()>> =
                Vec::with_capacity(MAX_CONNECTIONS);
            let result = loop {
                if shutdown.load(Ordering::Acquire) {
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
                        match thread::Builder::new()
                            .name("daflash-http".into())
                            .spawn_scoped(scope, move || {
                                let _ = serve_connection(socket, binding, stop);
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
}

fn serve_connection(
    socket: TcpStream,
    binding: Binding<'_>,
    stop: &AtomicBool,
) -> io::Result<()> {
    let mut conn = Connection::new(socket, stop)?;
    let body = match conn.read_body(binding.target()) {
        Ok(body) => body,
        Err(ReadFailure::Closed) => return Ok(()),
        Err(ReadFailure::Http(error)) => return conn.reject(&error),
    };
    match binding {
        Binding::Chat(engine) => {
            let chat = match chat::decode(&body) {
                Ok(chat) => chat,
                Err(error) => return conn.error(&error),
            };
            if !conn.is_live() {
                return Ok(());
            }
            chat::complete(&mut conn, engine, chat)
        }
        #[cfg(test)]
        Binding::Count(selected) => selected.complete(&mut conn, &body),
    }
}

#[cfg(test)]
mod tests;
