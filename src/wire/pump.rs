//! API-04: one committed-event delivery path for every wire projection.
use super::http::{Connection, HttpError, POLL};
use crate::request::{ChatEnd, Delta, FinishReason};
use crate::slots::{SlotEvent, SlotReceiver};
use std::io;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const GENERATION_BUDGET: Duration = Duration::from_secs(30 * 60);

/// Projects one request's committed events onto its protocol's response shape.
/// Each method is called from the single delivery loop below, so a projection
/// never owns credit, cancellation or the output bound itself.
pub(super) trait Delivery {
    /// Publish the response framing an admitted request earns.
    fn begin(&mut self, conn: &mut Connection<'_>) -> io::Result<()>;
    fn delta(&mut self, conn: &mut Connection<'_>, delta: Delta) -> io::Result<()>;
    /// Publish the validated success terminal.
    fn finish(
        self,
        conn: &mut Connection<'_>,
        reason: FinishReason,
        completion_tokens: usize,
    ) -> io::Result<()>;
    /// Publish a failure, with usage only when the engine has a validated count.
    fn fail(
        self,
        conn: &mut Connection<'_>,
        error: &HttpError,
        completion_tokens: Option<usize>,
    ) -> io::Result<()>;
}

/// Receive committed events until one terminal, enforcing the shared text bound,
/// generation deadline and liveness check. A dropped receiver cancels the job.
pub(super) fn pump(
    conn: &mut Connection<'_>,
    mut events: SlotReceiver<Delta, ChatEnd>,
    max_tokens: usize,
    mut delivery: impl Delivery,
) -> io::Result<()> {
    delivery.begin(conn)?;
    let deadline = Instant::now() + GENERATION_BUDGET;
    let mut bytes = 0usize;
    loop {
        if !conn.is_live() {
            return Ok(());
        }
        let time_left = deadline.saturating_duration_since(Instant::now());
        if time_left.is_zero() {
            drop(events);
            return delivery.fail(
                conn,
                &HttpError::new(
                    504,
                    "engine did not finish within the generation deadline",
                    "generation_timeout",
                ),
                None,
            );
        }
        let event = match events.recv_timeout(time_left.min(POLL)) {
            Ok(event) => event,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                drop(events);
                return delivery.fail(
                    conn,
                    &HttpError::new(
                        500,
                        "engine closed without a terminal event",
                        "missing_terminal",
                    ),
                    None,
                );
            }
        };
        if !conn.is_live() {
            return Ok(());
        }
        match event {
            SlotEvent::Delta(delta) => {
                bytes = bytes.saturating_add(delta_bytes(&delta));
                if bytes > MAX_OUTPUT_BYTES {
                    drop(events);
                    return delivery.fail(
                        conn,
                        &HttpError::new(
                            500,
                            "engine output exceeds the 8 MiB wire limit",
                            "output_too_large",
                        ),
                        None,
                    );
                }
                delivery.delta(conn, delta)?;
                events.ack();
            }
            SlotEvent::End(ChatEnd::Failed(message)) => {
                delivery.fail(
                    conn,
                    &HttpError::new(500, message, "generation_failed"),
                    None,
                )?;
                events.ack();
                return Ok(());
            }
            SlotEvent::End(ChatEnd::FailedWithUsage {
                message,
                completion_tokens,
            }) => {
                if completion_tokens > max_tokens || (bytes > 0 && completion_tokens == 0) {
                    delivery.fail(conn, &invalid_usage(), None)?;
                } else {
                    delivery.fail(
                        conn,
                        &HttpError::new(500, message, "generation_failed"),
                        Some(completion_tokens),
                    )?;
                }
                events.ack();
                return Ok(());
            }
            SlotEvent::End(ChatEnd::Finished {
                reason,
                completion_tokens,
            }) => {
                let count_matches_finish = match reason {
                    FinishReason::Length => completion_tokens == max_tokens,
                    FinishReason::Stop => completion_tokens <= max_tokens,
                };
                if !count_matches_finish || (bytes > 0 && completion_tokens == 0) {
                    drop(events);
                    return delivery.fail(conn, &invalid_usage(), None);
                }
                // Hold the slot through the terminal frame: a reused slot must
                // not publish anything this client could still see.
                delivery.finish(conn, reason, completion_tokens)?;
                events.ack();
                return Ok(());
            }
        }
    }
}

fn delta_bytes(delta: &Delta) -> usize {
    match delta {
        Delta::Content(text) | Delta::Reasoning(text) => text.len(),
        // A call is bounded by its frame; its name and argument text count toward
        // the same aggregate output bound as committed text.
        Delta::ToolCall(call) => call.name.len() + call.arguments_json().len(),
    }
}

/// A projection whose own usage arithmetic overflows reports the same failure.
pub(super) fn invalid_usage() -> HttpError {
    HttpError::new(500, "engine returned invalid token counts", "invalid_usage")
}
