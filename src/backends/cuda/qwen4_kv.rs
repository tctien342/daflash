//! CAC-07 / XFR-05: bounded device staging of one QSA layer's selected K/V.
//!
//! A decode step's indexer names up to 2,048 tokens of one layer. This module
//! turns that naming into bytes on the card that owns the layer: the host block
//! store packs the K and V of the selection into one pinned bounce, one stream
//! copy moves it into the card's working ring, and the call returns the ring
//! span once the copy settled. Nothing is interpreted, quantized or reordered:
//! the ring holds the store's bytes for exactly the caller's selection.
//!
//! Each card owns, in its own context and for the session's lifetime:
//!
//! - one pinned 4 MiB bounce: one layer's `[selected][2][256]` BF16 K plane
//!   followed by its V plane, both at 1,024 B per selected token;
//! - one 4 MiB working ring of the same extent, the only span a consumer reads;
//! - one non-blocking stream, on which every copy for that card is ordered;
//! - the indexer keys of its own layers, BF16 `[pool/4][128]` each: 64 MiB at
//!   the initial 1,048,576-token pool, 320 MiB per card for five layers.
//!
//! The supplied split decides placement: a QSA layer below the cut belongs to
//! card 0, one at or above it to card 1. The latest route's ten QSA layers
//! (3, 7, … 39, `docs/qwen4.md`) reach the two cards as five each at cut 22, and
//! the caller supplies both the layer list and the cut, so no second copy of
//! the model's placement lives here. That list is also the seam to the host
//! store: a layer's store ordinal is its position in the list, because the store
//! carries the ten layers of one pool as ordinals `0..10`, not model layer
//! numbers.
//!
//! # The device boundary
//!
//! [`Staging::stage`] is unsafe because the ring is a single-reused span, not a
//! pool: its bytes belong to the last staged layer until the next `stage` on
//! that card overwrites them. This module settles the **copy** — the ring holds
//! the selection when `stage` returns, and a failed copy is reported, never
//! hidden — but it does not own the **consumer**. A caller that hands the view
//! to its own work must finish that read, or fence the stream it was enqueued
//! on, before it stages that card again or drops the staging: a read still
//! pending on another stream when the ring is rewritten reads the next layer's
//! bytes, and one pending at retirement reads freed memory. Enqueues on this
//! card's own stream after `stage` returns are already ordered behind the copy,
//! so only a foreign stream needs a fence of its own.
//!
//! # Lifecycle
//!
//! One fence covers the submit and the settle: a rejected enqueue may still have
//! queued the copy, so the card is fenced once through the same context before
//! it is refused, and no pinned scratch or ring is retired under work that might
//! still touch it. A copy that fails under a good fence refuses the card alone; a
//! fence that does not confirm is unknown to every device sharing the context,
//! so the shared owner is poisoned and the card takes no further request.
//! Retirement fences, then frees the bounce, the ring, the key arena and the
//! stream while the context is current; a step that fails there frees nothing
//! further, poisons the owner and keeps the context alive instead of destroying
//! state a queued copy may still use.
//!
//! # Not here
//!
//! No NVMe tier, block reuse across steps, overlapped staging, indexer scoring,
//! CPU model or kernel execution, and no timing claim beyond the host wall
//! [`Wall`] records. The resolved driver surface has no elapsed-time query, so a
//! copy is not event-timed.
//!
//! Provenance: the pinned-and-staged ownership, the split between a reusable
//! host bounce and a device working span, and the fence-before-retire order
//! follow Basalt 8471072850205167958f474f5898f1a5fb8d8902
//! `src/core/staged_copy.cpp`, `src/core/pinned.cu` and
//! `src/models/qwen4exp/decode/kv_arena.cpp`. No Basalt source is copied: those
//! files are CUDA virtual-memory management, peer staging between two cards and
//! an elastic arena for checkpoint chains, none of which is this seam.

#![allow(dead_code)] // Crate-internal: the eval binds it, its fixture runs it.

use super::qsa_context::MixerContext;
use super::*;
use crate::cache::qsa_kv::{self, Slot, Store};
use std::{
    ffi::c_void,
    mem::size_of,
    ptr,
    rc::Rc,
    time::{Duration, Instant},
};

/// BF16 K or V of one selected token in one layer: 2 heads × 256 values.
const PLANE: usize = qsa_kv::PLANE_BYTES;
/// One layer's widest staged selection: its K plane, then its V plane.
const BOUNCE_BYTES: usize = 2 * qsa_kv::MAX_SELECTED * PLANE;
/// Indexer keys of one layer: BF16 [pool/4][128] at the initial pool.
const KEYS_BYTES: usize = 64 << 20;
/// Cards this staging writes to, addressed by the supplied cut.
const CARDS: usize = 2;
/// `CU_STREAM_NON_BLOCKING`: no copy is ordered against the legacy default
/// stream another owner may use.
const NON_BLOCKING: c_uint = 1;

/// Host wall of one staged layer. `pack` is the store's bounded pack, `enqueue`
/// the submit call, and `settle` the fence that makes the ring readable. The
/// driver surface this module resolves exposes no elapsed-time query, so no
/// device-side figure is claimed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Wall {
    pub(crate) pack: Duration,
    pub(crate) enqueue: Duration,
    pub(crate) settle: Duration,
}

impl Wall {
    pub(crate) fn total(&self) -> Duration {
        self.pack + self.enqueue + self.settle
    }
}

/// One layer's staged selection, readable until the card stages again. Both
/// spans are BF16 `[selected][2][256]` planes, so a consumer's head stride is
/// 256 values and its layer stride is `selected × 512`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Staged {
    pub(crate) k: CUdeviceptr,
    pub(crate) v: CUdeviceptr,
    pub(crate) selected: usize,
    pub(crate) wall: Wall,
}

/// One card's staging: its stream, bounce, ring and key arena, all inside the
/// caller's mixer context.
struct Card {
    driver: Driver,
    context: CUcontext,
    /// This card's lease on the context every span below lives in. Retirement
    /// leaks it, rather than dropping it, when quiescence is unproven.
    mixer: Option<Rc<MixerContext>>,
    stream: *mut c_void,
    bounce: *mut c_void,
    ring: CUdeviceptr,
    keys: CUdeviceptr,
    /// The QSA layers this card owns, from the supplied split.
    layers: Vec<usize>,
    free_before: usize,
    free_after: usize,
    /// An enqueue or fence failed: the stream's state is unknown, so the card
    /// takes no further request.
    poisoned: bool,
}

impl Card {
    /// Opens one card's staging and admits it against the card's free bytes,
    /// before a single byte of payload is copied.
    fn open(mixer: &Rc<MixerContext>, layers: Vec<usize>) -> Result<Self, String> {
        if !mixer.is_live() {
            return Err("QSA K/V staging was handed a poisoned mixer context".into());
        }
        let driver = mixer.driver();
        let mut card = Self {
            driver,
            context: mixer.raw(),
            mixer: Some(Rc::clone(mixer)),
            stream: ptr::null_mut(),
            bounce: ptr::null_mut(),
            ring: 0,
            keys: 0,
            layers,
            free_before: 0,
            free_after: 0,
            poisoned: false,
        };
        let keys = card.layers.len() * KEYS_BYTES;
        // SAFETY: the lease keeps this card's context alive and it is not
        // current on this thread, so admission owns the boundary. Every handle
        // the body writes belongs to this card and is released by `Drop`.
        let admitted = unsafe {
            scoped(&driver, card.context, || {
                // SAFETY: as above, with this card's context current, which this
                // lexical block keeps in force for the whole body.
                let before = free_bytes(&driver)?;
                let need = HEADROOM + BOUNCE_BYTES + keys;
                if before < need {
                    return Err(format!("QSA K/V staging needs {need} bytes, {before} free"));
                }
                check(
                    (driver.stream_create)(&mut card.stream, NON_BLOCKING),
                    "create K/V staging stream",
                )?;
                if card.stream.is_null() {
                    return Err("K/V staging stream was not created".into());
                }
                card.ring = allocate(&driver, BOUNCE_BYTES)?;
                card.keys = allocate(&driver, keys)?;
                // Flags 0: only the owning card copies into this bounce.
                check(
                    (driver.mem_host_alloc)(&mut card.bounce, BOUNCE_BYTES, 0),
                    "pin K/V staging bounce",
                )?;
                if card.bounce.is_null() {
                    return Err("K/V staging bounce was not pinned".into());
                }
                // `cuMemHostAlloc` promises no initial contents, so zero the
                // backing once through the raw pointer, before any shared slice
                // is formed over the span.
                ptr::write_bytes(card.bounce.cast::<u8>(), 0, BOUNCE_BYTES);
                let after = free_bytes(&driver)?;
                if after < HEADROOM {
                    return Err(format!(
                        "QSA K/V staging leaves {after} bytes free, under {HEADROOM}"
                    ));
                }
                card.free_before = before;
                card.free_after = after;
                Ok(())
            })
        };
        match admitted {
            Ok(()) => Ok(card),
            Err(error) => Err(error),
        }
    }

    /// The pinned bounce of this card. A request packs and copies only its
    /// leading `2 × selected × PLANE` bytes.
    fn bounce_bytes(&mut self) -> &mut [u8] {
        // SAFETY: the bounce is one live pinned allocation of exactly
        // `BOUNCE_BYTES`, owned by this staging for as long as this borrow.
        unsafe { std::slice::from_raw_parts_mut(self.bounce.cast::<u8>(), BOUNCE_BYTES) }
    }

    /// Whether the context these spans live in is still usable. A sibling device
    /// that poisoned the shared owner first makes it unusable here too.
    fn is_live(&self) -> bool {
        self.mixer.as_ref().is_some_and(|lease| lease.is_live())
    }

    /// Settles everything this card's stream has queued.
    fn fence(&self) -> Result<(), String> {
        // SAFETY: the stream belongs to this card's current context.
        check(
            unsafe { (self.driver.stream_sync)(self.stream) },
            "settle K/V staging stream",
        )
    }

    /// Packs one layer's selection into this card's bounce, copies it into the
    /// card's ring and returns the ring span once the copy settled.
    ///
    /// SAFETY: as [`Staging::stage`] — the ring is reused by the next call.
    unsafe fn stage(
        &mut self,
        store: &Store,
        slot: Slot,
        ordinal: u8,
        layer: usize,
        ids: &[u32],
    ) -> Result<Staged, String> {
        if self.poisoned {
            return Err("QSA K/V staging card failed an earlier enqueue or fence".into());
        }
        if !self.is_live() {
            return Err("QSA K/V staging shares a poisoned mixer context".into());
        }
        if !self.layers.contains(&layer) {
            return Err(format!("layer {layer} does not belong to this card"));
        }
        if ids.len() > qsa_kv::MAX_SELECTED {
            return Err(format!(
                "selection of {} tokens exceeds the {} per-layer budget",
                ids.len(),
                qsa_kv::MAX_SELECTED
            ));
        }
        let start = Instant::now();
        let need = 2 * ids.len() * PLANE;
        let plane = store
            .pack_selected(slot, ordinal, ids, &mut self.bounce_bytes()[..need])
            .map_err(|error| format!("pack layer {layer} selection: {error:?}"))?;
        let packed = Instant::now();
        let bytes = 2 * plane;
        let (driver, context, stream, bounce, ring) = (
            self.driver,
            self.context,
            self.stream,
            self.bounce,
            self.ring,
        );
        let mut enqueued = packed;
        let mut settled = packed;
        let mut enqueue_failed = false;
        // SAFETY: this thread holds the card's lease, the source is its own
        // pinned bounce and the destination its own ring; the copy covers a
        // checked prefix of both. One fence settles it, and that same fence
        // covers a rejected submit, which can still have queued the copy.
        let submitted = unsafe {
            scoped(&driver, context, || {
                // SAFETY: this card's own context is current, and the spans and
                // the stream are this card's live objects.
                let copy = check(
                    (driver.memcpy_h_to_d_async)(ring, bounce.cast_const(), bytes, stream),
                    "stage selected K/V",
                );
                enqueued = Instant::now();
                let fence = check((driver.stream_sync)(stream), "settle K/V staging stream");
                settled = Instant::now();
                match (copy, fence) {
                    (Ok(()), Ok(())) => Ok(()),
                    (Err(copy), Ok(())) => {
                        enqueue_failed = true;
                        Err(copy)
                    }
                    (_, Err(fence)) => Err(fence),
                }
            })
        };
        if let Err(error) = submitted {
            // The card takes no further request. A fence that did not confirm is
            // also unknown to every device sharing this context, so the owner
            // takes that mark; a copy that failed under a good fence leaves the
            // context itself usable.
            self.poisoned = true;
            if !enqueue_failed {
                self.poison_owner();
            }
            return Err(error);
        }
        Ok(Staged {
            k: ring,
            v: ring + plane as u64,
            selected: ids.len(),
            wall: Wall {
                pack: packed - start,
                enqueue: enqueued - packed,
                settle: settled - enqueued,
            },
        })
    }

    /// A stream whose fence failed is unknown to every device that shares this
    /// context, so the shared owner takes that mark before this card refuses
    /// further work.
    fn poison_owner(&self) {
        if let Some(lease) = &self.mixer {
            lease.poison();
        }
    }

    /// Fences, then gives up the spans and the stream, each once.
    fn release(&mut self) -> Result<(), String> {
        let d = self.driver;
        // SAFETY: every span and the stream belong to this card's current
        // context, and the caller fenced the stream first, so nothing this
        // staging submitted can still address them.
        unsafe {
            if !self.bounce.is_null() {
                check((d.mem_free_host)(self.bounce), "unpin K/V staging bounce")?;
                self.bounce = ptr::null_mut();
            }
            if self.ring != 0 {
                check((d.mem_free)(self.ring), "free QSA K/V working ring")?;
                self.ring = 0;
            }
            if self.keys != 0 {
                check((d.mem_free)(self.keys), "free QSA indexer keys")?;
                self.keys = 0;
            }
            if !self.stream.is_null() {
                check(
                    (d.stream_destroy)(self.stream),
                    "destroy K/V staging stream",
                )?;
                self.stream = ptr::null_mut();
            }
        }
        Ok(())
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        let (driver, context) = (self.driver, self.context);
        // SAFETY: retirement is this card's own, and its context is current for
        // the fence and the frees. Nothing else reads these spans.
        let retired = unsafe {
            scoped(&driver, context, || {
                // A partial admission may own no stream at all, and fencing the
                // legacy default stream is not this card's to settle.
                if !self.stream.is_null() {
                    self.fence()?;
                }
                self.release()
            })
        };
        if retired.is_err() {
            // No confirmed quiescence: free nothing more and keep the context
            // alive, so a copy that may still be queued never addresses memory
            // this staging gave up or a context it destroyed.
            self.poison_owner();
            if let Some(lease) = self.mixer.take() {
                std::mem::forget(lease);
            }
        }
    }
}

/// Both cards' staging for the supplied QSA layers.
pub(crate) struct Staging {
    cards: [Card; CARDS],
    cut: usize,
    /// The supplied QSA layers in model order. A layer's host-store ordinal is
    /// its place here, so an absolute model layer never reaches the store.
    layers: Vec<usize>,
}

impl Staging {
    /// Opens both cards' staging over the caller's contexts and places each
    /// supplied layer: below `cut` on card 0, at or above it on card 1.
    ///
    /// The layer list is the whole QSA set of the route, in model order, so the
    /// store ordinal of each layer is the position it arrives at.
    pub(crate) fn open(
        owners: [&Rc<MixerContext>; CARDS],
        layers: &[usize],
        cut: usize,
    ) -> Result<Self, String> {
        if layers.len() != usize::from(qsa_kv::LAYERS)
            || !layers.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(format!(
                "QSA staging needs the {} distinct route layers in order, got {}",
                qsa_kv::LAYERS,
                layers.len()
            ));
        }
        let mut split: [Vec<usize>; CARDS] = std::array::from_fn(|_| Vec::new());
        for &layer in layers {
            split[usize::from(layer >= cut)].push(layer);
        }
        if split.iter().any(Vec::is_empty) {
            return Err(format!("cut {cut} gives a card no QSA layer"));
        }
        let cards = [
            Card::open(owners[0], std::mem::take(&mut split[0]))?,
            Card::open(owners[1], std::mem::take(&mut split[1]))?,
        ];
        for (index, card) in cards.iter().enumerate() {
            let layers: Vec<String> = card.layers.iter().map(usize::to_string).collect();
            println!(
                "gpu_qwen4_kv card={index} layers={} ring_bytes={BOUNCE_BYTES} bounce_bytes={BOUNCE_BYTES} keys_bytes={} free_before={} free_after={}",
                layers.join(","),
                card.layers.len() * KEYS_BYTES,
                card.free_before,
                card.free_after,
            );
        }
        Ok(Self {
            cards,
            cut,
            layers: layers.to_vec(),
        })
    }

    /// One layer's whole indexer-key span on its card, checked against `words`.
    fn keys_span(
        &self,
        layer: usize,
        words: usize,
    ) -> Result<(Driver, CUcontext, CUdeviceptr), String> {
        let (card, index) = self.owner(layer)?;
        let card = &self.cards[card];
        if !card.is_live() {
            return Err(format!(
                "indexer keys of layer {layer}: the mixer context is poisoned"
            ));
        }
        let bytes = words * size_of::<u16>();
        if bytes != KEYS_BYTES {
            return Err(format!(
                "indexer keys of layer {layer} take {KEYS_BYTES} bytes, got {bytes}"
            ));
        }
        Ok((
            card.driver,
            card.context,
            card.keys + (index * KEYS_BYTES) as u64,
        ))
    }

    /// The card that owns `layer`, and the layer's place among that card's own.
    fn owner(&self, layer: usize) -> Result<(usize, usize), String> {
        let card = usize::from(layer >= self.cut);
        self.cards[card]
            .layers
            .iter()
            .position(|&owned| owned == layer)
            .map(|index| (card, index))
            .ok_or_else(|| format!("layer {layer} is not a supplied QSA layer"))
    }

    /// The host store's layer ordinal of a model layer.
    fn ordinal(&self, layer: usize) -> Result<u8, String> {
        self.layers
            .iter()
            .position(|&supplied| supplied == layer)
            .and_then(|index| u8::try_from(index).ok())
            .ok_or_else(|| format!("layer {layer} has no host store ordinal"))
    }

    /// Write one layer's indexer keys once. They stay resident on that layer's
    /// card for as long as this staging lives, and are never read back by this
    /// module's own path.
    pub(crate) fn upload_keys(&self, layer: usize, words: &[u16]) -> Result<(), String> {
        let (driver, context, dest) = self.keys_span(layer, words.len())?;
        let bytes = size_of_val(words);
        // SAFETY: this thread holds the card's lease, the span is that card's
        // own key arena at a checked offset, and the source lives through the
        // synchronous copy.
        unsafe {
            scoped(&driver, context, || {
                // SAFETY: as above, with that card's context current.
                check(
                    (driver.memcpy_h_to_d)(dest, words.as_ptr().cast(), bytes),
                    "upload indexer keys",
                )
            })
        }
    }

    /// Copy one layer's keys back for an independent check. This is not the
    /// serving path and is never timed, so it exists only for the fixture.
    #[cfg(test)]
    pub(crate) fn download_keys(&self, layer: usize, words: &mut [u16]) -> Result<(), String> {
        let (driver, context, src) = self.keys_span(layer, words.len())?;
        let bytes = size_of_val(words);
        // SAFETY: as for `upload_keys`, in the other direction.
        unsafe {
            scoped(&driver, context, || {
                // SAFETY: as above, with that card's context current.
                check(
                    (driver.memcpy_d_to_h)(words.as_mut_ptr().cast(), src, bytes),
                    "read back indexer keys",
                )
            })
        }
    }

    /// Stage one layer's selected tokens on the card that owns it.
    ///
    /// SAFETY: the returned spans alias a ring the next `stage` on that card
    /// overwrites, so the caller must finish every device read of this one —
    /// including reads it only enqueued — before staging that card again.
    pub(crate) unsafe fn stage(
        &mut self,
        store: &Store,
        slot: Slot,
        layer: usize,
        ids: &[u32],
    ) -> Result<Staged, String> {
        let ordinal = self.ordinal(layer)?;
        let (card, _) = self.owner(layer)?;
        // SAFETY: the caller upholds the ring's single-consumer rule.
        unsafe { self.cards[card].stage(store, slot, ordinal, layer, ids) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::qsa_kv::{
        BYTES_PER_TOKEN_PER_LAYER, Config, DEFAULT_POOL_TOKENS, Key, LAYERS, MAX_SLOT_TOKENS,
        TOKENS_PER_BLOCK,
    };

    /// The route's ten sparse-attention layers, every fourth layer of the 40.
    const ROUTE_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    /// The split the upload plan measured for this model: below it card 0.
    const CUT: usize = 22;
    /// The whole initial pool payload: 1,048,576 tokens × 10 layers × 2,048 B.
    /// The pool is a whole number of four-token blocks, so no block is short and
    /// the store's budget is exactly the payload: every block is resident.
    const STORE_BYTES: u64 =
        DEFAULT_POOL_TOKENS as u64 * LAYERS as u64 * BYTES_PER_TOKEN_PER_LAYER as u64;

    /// One 16-byte tile of a token's plane, nonzero and distinct per store
    /// ordinal, token, plane and head.
    fn tile(ordinal: usize, token: u32, plane: usize, head: usize) -> [u8; 16] {
        let seed = (ordinal as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (token as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (plane as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ (head as u64).wrapping_mul(0x27D4_EB2F_1656_67C5);
        let mut out = [0u8; 16];
        for (index, pair) in out.chunks_exact_mut(2).enumerate() {
            pair.copy_from_slice(&((seed.rotate_right(index as u32 * 7) as u16) | 1).to_le_bytes());
        }
        out
    }

    /// One token's K (plane 0) or V (plane 1) plane of one store layer: two
    /// heads of 256 BF16 values, filled from `tile` alone.
    fn plane_bytes(ordinal: usize, token: u32, plane: usize, out: &mut [u8]) {
        let tiles_per_head = PLANE / 2 / 16;
        for (index, chunk) in out.chunks_exact_mut(16).enumerate() {
            chunk.copy_from_slice(&tile(ordinal, token, plane, index / tiles_per_head));
        }
    }

    /// One stored block: four tokens of one layer as the host store carries them,
    /// K then V inside each token.
    fn block_bytes(ordinal: usize, block: u32, out: &mut [u8]) {
        for (index, token) in out.chunks_exact_mut(BYTES_PER_TOKEN_PER_LAYER).enumerate() {
            let id = block * TOKENS_PER_BLOCK + index as u32;
            let (k, v) = token.split_at_mut(PLANE);
            plane_bytes(ordinal, id, 0, k);
            plane_bytes(ordinal, id, 1, v);
        }
    }

    /// The fixture's selection for one layer: the indexer's whole budget, both
    /// ends of the slot, one repeat and one reversed run, so an off-by-one, a
    /// sort, a deduplicate or a reversal cannot match the recipe.
    fn selection(ordinal: usize, tokens: u32) -> Vec<u32> {
        let span = 65_536u32;
        let base = (ordinal as u32).wrapping_mul(97_531) % (tokens - span - 1);
        let mut ids: Vec<u32> = (2..qsa_kv::MAX_SELECTED as u32)
            .map(|index| base + index.wrapping_mul(2_654_435_761) % span)
            .collect();
        ids[30] = ids[31];
        ids[14..26].reverse();
        ids.insert(0, tokens - 1);
        ids.insert(0, 0);
        assert_eq!(ids.len(), qsa_kv::MAX_SELECTED);
        ids
    }

    /// The expected K plane followed by the expected V plane of one selection.
    fn expect_planes(ordinal: usize, ids: &[u32], out: &mut [u8]) {
        let plane = ids.len() * PLANE;
        let (k, v) = out.split_at_mut(plane);
        for (index, &id) in ids.iter().enumerate() {
            plane_bytes(ordinal, id, 0, &mut k[index * PLANE..][..PLANE]);
            plane_bytes(ordinal, id, 1, &mut v[index * PLANE..][..PLANE]);
        }
    }

    /// The indexer-key word of one pool slot: nonzero and distinct per layer and
    /// position, so a swapped, shifted or truncated layer cannot match.
    fn key_word(ordinal: usize, index: usize) -> u16 {
        let mixed = (ordinal as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (index as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        ((mixed >> 40) as u16) | 1
    }

    fn keys(ordinal: usize, words: &mut [u16]) {
        for (index, word) in words.iter_mut().enumerate() {
            *word = key_word(ordinal, index);
        }
    }

    /// FNV-1a 64 over the bytes a check compared.
    fn digest(bytes: impl IntoIterator<Item = u8>) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in bytes {
            hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    fn word_digest(words: &[u16]) -> u64 {
        digest(words.iter().flat_map(|word| word.to_le_bytes()))
    }

    /// The process's locked-memory allowance and its own locked total, so a
    /// refused `mlock` is diagnosable from the log alone.
    fn limits() {
        // SAFETY: `getrlimit` writes both fields of one live `rlimit`.
        let mut lock = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let status = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lock) };
        let locked = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                status
                    .lines()
                    .find(|line| line.starts_with("VmLck:"))
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<u64>().ok())
            })
            .unwrap_or(0);
        println!(
            "gpu_qwen4_kv limits memlock_soft={} memlock_hard={} vmlck_bytes={} getrlimit={}",
            lock.rlim_cur,
            lock.rlim_max,
            locked << 10,
            if status == 0 { 0 } else { status },
        );
    }

    /// Fill every layer of the slot with the recipe, block by block.
    fn fill(store: &mut Store, slot: Slot) {
        let mut source = vec![0u8; TOKENS_PER_BLOCK as usize * BYTES_PER_TOKEN_PER_LAYER];
        let blocks = MAX_SLOT_TOKENS / TOKENS_PER_BLOCK;
        for ordinal in 0..LAYERS as usize {
            for block in 0..blocks {
                block_bytes(ordinal, block, &mut source);
                store
                    .write(
                        Key {
                            slot,
                            layer: ordinal as u8,
                            block,
                        },
                        &source,
                    )
                    .expect("publish a block of the pool");
            }
        }
    }

    #[test]
    #[ignore = "synthetic SM120 staging: 20 GiB pinned host store (RLIMIT_MEMLOCK >= 20 GiB) and both cards, run under the guest GPU lease"]
    fn staged_selections_match_the_host_store_on_two_cards() {
        let uuids = discover().expect("the driver reports no device");
        assert_eq!(uuids.len(), CARDS, "QSA K/V staging needs both cards");
        let owners: Vec<Rc<MixerContext>> = uuids
            .iter()
            .map(|&uuid| MixerContext::open(uuid).expect("open a mixer context"))
            .collect();
        let mut staging =
            Staging::open([&owners[0], &owners[1]], &ROUTE_LAYERS, CUT).expect("open staging");

        // The whole payload: the entire 1,048,576-token pool, all ten layers.
        let mut store = Store::new(Config {
            pool_tokens: DEFAULT_POOL_TOKENS,
            ram_budget: STORE_BYTES,
        })
        .expect("open the host store");
        let slot = store.admit(MAX_SLOT_TOKENS).expect("admit the context");
        limits();
        let started = Instant::now();
        fill(&mut store, slot);
        let stats = store.stats();
        assert_eq!(
            stats.locked_bytes, STORE_BYTES,
            "the whole payload is resident and locked"
        );
        println!(
            "gpu_qwen4_kv store pool_tokens={} admitted={} locked_bytes={} budget_bytes={} layers={} fill_ms={}",
            stats.pool_tokens,
            stats.admitted_tokens,
            stats.locked_bytes,
            stats.ram_budget,
            LAYERS,
            started.elapsed().as_millis(),
        );

        // The indexer keys: 64 MiB per layer, persistent on the layer's card.
        // Every upload happens before any readback, so a read proves the span
        // stayed resident at its own offset rather than echoing a fresh copy.
        let mut words = vec![0u16; KEYS_BYTES / size_of::<u16>()];
        let mut readback = vec![0u16; words.len()];
        for (ordinal, &layer) in ROUTE_LAYERS.iter().enumerate() {
            keys(ordinal, &mut words);
            assert!(words.iter().all(|&word| word != 0), "the keys are nonzero");
            staging.upload_keys(layer, &words).expect("upload keys");
            println!(
                "gpu_qwen4_kv keys layer={layer} ordinal={ordinal} card={} bytes={} source={:016x}",
                usize::from(layer >= CUT),
                KEYS_BYTES,
                word_digest(&words),
            );
        }
        for (ordinal, &layer) in ROUTE_LAYERS.iter().enumerate() {
            keys(ordinal, &mut words);
            let source = word_digest(&words);
            staging
                .download_keys(layer, &mut readback)
                .expect("read keys back");
            assert_eq!(
                readback, words,
                "layer {layer} indexer keys after every upload"
            );
            let (card, slot_in_card) = staging.owner(layer).expect("an owned layer");
            println!(
                "gpu_qwen4_kv keys_check layer={layer} ordinal={ordinal} card={card} device={:016x} offset_bytes={} nonzero={} source_untouched={}",
                word_digest(&readback),
                slot_in_card * KEYS_BYTES,
                u8::from(readback.iter().all(|&word| word != 0)),
                u8::from(word_digest(&words) == source),
            );
        }

        // Ten layers gathered one after another, each read back synchronously
        // outside the measured interval and compared with the recipe and with
        // the store's own packed planes. `gather_us` is the sum of the ten
        // `stage` intervals only: no readback, reference or print time enters it.
        let mut expected = vec![0u8; BOUNCE_BYTES];
        let mut packed = vec![0u8; BOUNCE_BYTES];
        let mut observed = vec![0u8; BOUNCE_BYTES];
        let (mut per_card, mut gather) = ([Duration::ZERO; CARDS], Duration::ZERO);
        let mut gathered_bytes = 0usize;
        for (ordinal, &layer) in ROUTE_LAYERS.iter().enumerate() {
            let card = usize::from(layer >= CUT);
            let ids = selection(ordinal, MAX_SLOT_TOKENS);
            let plane = ids.len() * PLANE;
            expect_planes(ordinal, &ids, &mut expected[..2 * plane]);
            assert_eq!(
                store.pack_selected(slot, ordinal as u8, &ids, &mut packed[..2 * plane]),
                Ok(plane),
                "layer {layer} store pack"
            );
            assert_eq!(
                packed[..2 * plane],
                expected[..2 * plane],
                "layer {layer} store bytes"
            );
            // SAFETY: this loop consumes a card's ring before it stages that card
            // again, and nothing else reads the ring.
            let staged = unsafe { staging.stage(&store, slot, layer, &ids) }.expect("stage");
            assert_eq!(staged.selected, ids.len());
            assert_eq!(staged.k, staging.cards[card].ring);
            assert_eq!(staged.v, staged.k + plane as u64);
            per_card[card] += staged.wall.total();
            gather += staged.wall.total();
            gathered_bytes += 2 * plane;
            let (driver, context) = (staging.cards[card].driver, staging.cards[card].context);
            // SAFETY: the card's context is alive, its stream settled, and the
            // copy covers only the packed prefix of the ring.
            unsafe {
                scoped(&driver, context, || {
                    check(
                        (driver.memcpy_d_to_h)(observed.as_mut_ptr().cast(), staged.k, 2 * plane),
                        "read back the staged ring",
                    )
                })
            }
            .expect("read back the staged ring");
            assert_eq!(
                observed[..2 * plane],
                expected[..2 * plane],
                "layer {layer} device bytes"
            );
            println!(
                "gpu_qwen4_kv stage layer={layer} ordinal={ordinal} card={card} selected={} bytes={} pack_us={} enqueue_us={} settle_us={} total_us={} expected={:016x} store={:016x} device={:016x}",
                ids.len(),
                2 * plane,
                staged.wall.pack.as_micros(),
                staged.wall.enqueue.as_micros(),
                staged.wall.settle.as_micros(),
                staged.wall.total().as_micros(),
                digest(expected[..2 * plane].iter().copied()),
                digest(packed[..2 * plane].iter().copied()),
                digest(observed[..2 * plane].iter().copied()),
            );
        }
        println!(
            "gpu_qwen4_kv gather layers={} cut={CUT} per_layer_bytes={} bytes={gathered_bytes} gather_us={} card0_us={} card1_us={} readback_timed=0 event_h2d=unsupported",
            ROUTE_LAYERS.len(),
            2 * qsa_kv::MAX_SELECTED * PLANE,
            gather.as_micros(),
            per_card[0].as_micros(),
            per_card[1].as_micros(),
        );

        drop(staging);
        for owner in owners {
            MixerContext::release(owner).expect("release the mixer context");
        }
    }
}
