//! DEV-01/DEV-05/KER-01: the process's private owner of routed expert projections.
//!
//! `ExpertBackend::open` loads the caller's aggregate cubin once and keeps one
//! context, one module and six fixed plane slots per accepted device. The
//! accepted set is one cached driver snapshot: each SM120 device is described
//! once, `Inventory::scan` deduplicates identities, only a UUID the caller
//! lists is kept, and that UUID is read again before the first resource
//! exists. Nothing is registered, routed or retried, and cubin content is the
//! caller's check.
//!
//! The backend serves one exact packed variant per advertised dtype: gate/up
//! IQ2_S, IQ3_XXS and IQ4_XS over 2,560 inputs and 640 rows, and down Q2_0,
//! IQ4_NL and Q5_0 over 640 inputs and 2,560 rows. The caller names the dtype
//! and supplies the plane; this module schedules no layer, rank or token, and
//! the expert index is only the caller's key into a slot. That index must be
//! unique per dtype within the backend's lifetime: the same index under
//! another dtype is a different plane, and a repeated (dtype, expert) key is
//! refused.
//!
//! One thread owns the backend: every entry point enters a private context and
//! leaves a null current context behind, and a foreign current context is
//! refused. A projection guards every request before any device state changes,
//! uploads each activation into one reusable maximum-width scratch, poisons
//! each maximum-row output, launches every entry with its variant's actual
//! width, row count and grid, and only then synchronizes and reads back, so a
//! readback never observes a pending launch. The ordered f32 accumulation is
//! one common path for every entry: only the variant's shape, packed row
//! layout and grid differ. Six immutable slots per device are keyed by
//! (dtype, expert): a resident plane is never rewritten and is never evicted,
//! and each slot is one fixed allocation of the largest advertised plane, so a
//! variant copies its exact bytes into the leading span it owns.
//!
//! `moe_ffn` streams the caller's layer-0 planes through that same context for
//! one FFN row: the routed and shared experts, the shared router and the chain
//! that combines them all run on the device, on spans the call allocates and
//! frees itself. It keeps no residency, resolves its entries on its first call
//! and leaves this module's variants, slots and projection path unchanged.
//!
//! `ffn_device` is the layer-0 residency owner for one card. It opens exactly
//! one approved UUID through this backend and borrows that device's driver,
//! context, module and entries, so ordinal discovery, context creation and
//! driver unloading stay this module's. What it owns is the FFN side: one eager
//! scratch set, the chain's entries, exact packed slabs for admitted experts and
//! the memory it reports. It admits against a budget that keeps a fixed 1 GiB of
//! the card free, replays a row from resident slabs or from the caller's
//! streamed bytes, and charges every byte it uploads; the backend's slots, its
//! projection path and its call-owned FFN path are untouched.
//!
//! `PROJECTIONS` is the one statement of every packed projection this image
//! serves, in both directions: each row names the dtype, the shape, the grid and
//! the module entry. The M5 variants address six of those rows by dtype alone
//! (`VARIANTS`), the layer-0 chain resolves the shared gate/up and down rows
//! (`moe_ffn::Entries`), and `ffn_device`'s typed path binds a row per admitted
//! plane. A row is resolved on the device that first needs it, so an image that
//! serves only part of the table is refused for that format instead of failing
//! `open`; `discover` reads the same snapshot without creating a context.
//!
//! A refused request leaves the backend usable; a driver step that fails after
//! staging retires it immediately, while the borrowed input and the readback
//! are still alive, and the primary error carries the retire error when a
//! destroy was not confirmed. `close` and `Drop` share that one idempotent
//! retirement, which unloads `libcuda.so.1` only when every context is gone.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

// The process's QFN core is one file shared with the standalone `q5_down`
// integration target, which splices it into the same module name: the target
// exercises this exact production body, so nothing is forked to test it.
include!("q5_plane_core.rs");
#[path = "qwen4_kv.rs"]
pub(crate) mod qwen4_kv;
// MOD-05/LOD-02 first-split residency: one streamed, digest-checked upload into
// two owned arenas. The eval wires it after M2. Library-only: it reads the
// shard through the crate-private O_DIRECT file, which no external target sees.
#[allow(dead_code)]
#[path = "qwen4_upload.rs"]
mod qwen4_upload;
#[cfg(test)]
#[path = "qwen4_session.rs"]
mod qwen4_session;
#[cfg(test)]
pub(crate) use qwen4_session::Qwen4Session;
// The ignored SM120 witness for the streamed first-split upload (QA-owned file).
#[cfg(test)]
#[path = "qwen4_upload_test.rs"]
mod qwen4_upload_test;
