# M1 wire binding

`Server::bind(SocketAddr, Arc<dyn ChatEngine>)` starts with an explicit loopback listener; use `local_addr()` to discover a port and `serve(&AtomicBool)` to accept until shutdown. The caller owns the concrete engine and must finish synchronous preflight promptly. The binding uses `httparse`, `serde_json`, the standard library, and the crate's request and slot contracts. See [API-01 and API-04](../../modules/protocols/README.md) for the supported wire subset and status codes.

- `http.rs` reads one bounded HTTP request, checks framing and writes responses.
- `chat.rs` validates the text-only Chat schema, starts a request, and projects committed events into JSON or SSE. Before reporting success it checks that `length` exhausted the requested token budget, `stop` stayed within it, and nonempty content or reasoning has at least one committed token. A zero-token immediate stop is valid.
- `mod.rs` owns the listener and bounded transport workers. A worker alone reads/writes its socket and consumes its request-owned slot receiver. An event retains credit through delivery. On a failed write, peer FIN or shutdown, dropping the receiver cancels and wakes the engine; the slot, not the wire thread, drains CPU work before reuse.

Run `cargo test --offline --locked --lib wire`. The fixtures use real loopback sockets and the real slot lifetime/credit implementation, with deterministic test-only generation instead of a loaded model.
