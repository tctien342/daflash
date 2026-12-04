//! Pinned host block store for streaming QSA K/V (CAC-07, milestone M1).
//!
//! One synchronous store owns one immutable-copy block table for a K/V pool. It
//! writes and returns opaque BF16 K/V bytes without interpreting them, so storing
//! a block elsewhere later cannot change which tokens attend. M1 is the host RAM
//! tier only: admission, bitwise residency, and an explicit refusal when capacity
//! or the lock is unavailable. There is no disk tier, eviction, promotion,
//! device ring (XFR-05) or scheduler here, and this is not the causal tail path.
//!
//! A block groups four tokens of one layer for storage. That grouping is the
//! store's own: it says nothing about how the indexer's selection aligns, and a
//! caller may read any set of published blocks in any order.
//!
//! Tokens are a logical reservation against [`Config::pool_tokens`]. They are
//! not pages: the lock and byte budget are separate, and neither pins a block.
//! M2 begins with the PLE work, not a spill path for this store.
//!
//! Provenance: the block/cell accounting follows the elastic KV arena in Basalt
//! 8471072850205167958f474f5898f1a5fb8d8902
//! `src/models/qwen4exp/decode/kv_arena.cpp` (`page_bytes`, `page_cells`,
//! `need`). No Basalt source is copied: that file and the `pinned.cu`,
//! `staged_copy.cpp` and `vmm.cpp` behind it are CUDA virtual-memory management,
//! pinned registration and peer staging, none of which is this tier. See the
//! module README for the boundary and its limits.
#![allow(dead_code)] // M1 store: no caller until the runtime binds it.

mod ram;
#[cfg(test)]
mod tests;

use ram::Arena;
use std::collections::HashMap;

/// Sparse-attention layers that keep streamed K/V on the Qwen4 route.
pub const LAYERS: u8 = 10;
/// BF16 K and V of one token in one layer: 2 heads × 256 values × 2 bytes × K,V.
pub const BYTES_PER_TOKEN_PER_LAYER: usize = 2_048;
/// BF16 K or V alone of one token in one layer: 2 heads × 256 values × 2 bytes.
/// A packed selection keeps them as two contiguous planes of this stride.
pub const PLANE_BYTES: usize = BYTES_PER_TOKEN_PER_LAYER / 2;
/// Widest selection one layer's staging request may name: the indexer's top-K
/// budget, which is also the per-device working ring this store feeds.
pub const MAX_SELECTED: usize = 2_048;
/// Tokens in one stored block.
pub const TOKENS_PER_BLOCK: u32 = 4;
/// Block cell: four tokens of one layer. A partial last block is padded to it.
pub const BLOCK_BYTES: usize = TOKENS_PER_BLOCK as usize * BYTES_PER_TOKEN_PER_LAYER;
/// Native context of the route, also the widest admitted slot.
pub const MAX_SLOT_TOKENS: u32 = 1_048_576;
/// Ceiling the configured pool may grow to after measurement.
pub const MAX_POOL_TOKENS: u32 = 4_194_304;
/// First measured pool size, and the default.
pub const DEFAULT_POOL_TOKENS: u32 = 1_048_576;
/// Default pinned host allowance. It holds the whole initial pool.
pub const DEFAULT_RAM_BUDGET: u64 = 32 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Tokens admitted across all live slots, at most [`MAX_POOL_TOKENS`].
    pub pool_tokens: u32,
    /// Locked slab ceiling in bytes. It is never exceeded, and may be zero.
    pub ram_budget: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            pool_tokens: DEFAULT_POOL_TOKENS,
            ram_budget: DEFAULT_RAM_BUDGET,
        }
    }
}

/// An admitted slot. A handle is valid only in the store that minted it, and is
/// never reissued there, so a released handle stays rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub slot: Slot,
    pub layer: u8,
    pub block: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub pool_tokens: u32,
    /// Tokens reserved by live slots.
    pub admitted_tokens: u32,
    pub ram_budget: u64,
    /// Slab bytes mapped and locked, inside `ram_budget`.
    pub locked_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The requested pool size is outside `1..=MAX_POOL_TOKENS`.
    PoolTokens(u32),
    /// A slot request exceeded its own limit or the tokens still free.
    Tokens {
        requested: u32,
        available: u32,
    },
    /// The handle was never admitted here, or its slot was released.
    UnadmittedSlot,
    Layer(u8),
    Block(u32),
    /// A write must cover exactly this block's tokens, and a read exactly its
    /// published bytes.
    Length {
        expected: usize,
        got: usize,
    },
    /// A selection named more tokens than [`MAX_SELECTED`].
    Selected(usize),
    /// A selected token is outside the slot's admitted tokens.
    Token(u32),
    /// Blocks are write-once. `write` never updates a published block.
    Published,
    /// No block is published under this key.
    Missing,
    /// The locked slab ceiling cannot cover another block.
    Capacity {
        needed: u64,
        available: u64,
    },
    /// The mapping or its lock failed, so no slab was taken and no block was
    /// published.
    Locked {
        bytes: u64,
    },
    /// Slot handles are exhausted; a fresh store is required.
    Exhausted,
}

struct SlotState {
    tokens: u32,
    blocks: HashMap<(u8, u32), ram::Cell>,
}

impl SlotState {
    fn blocks_per_layer(&self) -> u32 {
        self.tokens.div_ceil(TOKENS_PER_BLOCK)
    }

    /// Bytes one block of this slot holds. Only the last block is short; the
    /// padding that fills its cell is not block data.
    fn block_len(&self, block: u32) -> usize {
        let tokens = self.tokens - block * TOKENS_PER_BLOCK;
        BYTES_PER_TOKEN_PER_LAYER * tokens.min(TOKENS_PER_BLOCK) as usize
    }

    fn len_of(&self, key: Key) -> Result<usize, Error> {
        if key.layer >= LAYERS {
            return Err(Error::Layer(key.layer));
        }
        if key.block >= self.blocks_per_layer() {
            return Err(Error::Block(key.block));
        }
        Ok(self.block_len(key.block))
    }
}

/// Pinned host block store for one K/V pool. One owner has `&mut` access, so a
/// fill never overlaps a read of the same cell.
pub struct Store {
    config: Config,
    arena: Arena,
    next_slot: u64,
    admitted_tokens: u32,
    slots: HashMap<Slot, SlotState>,
}

impl Store {
    pub fn new(config: Config) -> Result<Self, Error> {
        if config.pool_tokens == 0 || config.pool_tokens > MAX_POOL_TOKENS {
            return Err(Error::PoolTokens(config.pool_tokens));
        }
        Ok(Self {
            arena: Arena::new(config.ram_budget),
            config,
            next_slot: 1,
            admitted_tokens: 0,
            slots: HashMap::new(),
        })
    }

    /// Reserve pool tokens for one slot and mint its handle. Admission is the
    /// token reservation only: it maps and locks nothing.
    pub fn admit(&mut self, tokens: u32) -> Result<Slot, Error> {
        let available = (self.config.pool_tokens - self.admitted_tokens).min(MAX_SLOT_TOKENS);
        if tokens == 0 || tokens > available {
            return Err(Error::Tokens {
                requested: tokens,
                available,
            });
        }
        let slot = Slot(self.next_slot);
        self.next_slot = self.next_slot.checked_add(1).ok_or(Error::Exhausted)?;
        self.admitted_tokens += tokens;
        self.slots.insert(
            slot,
            SlotState {
                tokens,
                blocks: HashMap::new(),
            },
        );
        Ok(slot)
    }

    /// Purge every block the slot published, recycle their cells and refund its
    /// tokens. The handle is not reissued.
    pub fn release(&mut self, slot: Slot) -> Result<(), Error> {
        let state = self.slots.remove(&slot).ok_or(Error::UnadmittedSlot)?;
        self.admitted_tokens -= state.tokens;
        for &cell in state.blocks.values() {
            self.arena.recycle(cell);
        }
        Ok(())
    }

    /// Publish one block. Bytes are copied verbatim, so the stored block is
    /// bitwise what the caller wrote, NaN payloads and signed zeros included. A
    /// short block keeps its own byte length; only its cell is padded.
    pub fn write(&mut self, key: Key, bytes: &[u8]) -> Result<(), Error> {
        let state = self.slots.get_mut(&key.slot).ok_or(Error::UnadmittedSlot)?;
        let expected = state.len_of(key)?;
        if bytes.len() != expected {
            return Err(Error::Length {
                expected,
                got: bytes.len(),
            });
        }
        if state.blocks.contains_key(&(key.layer, key.block)) {
            return Err(Error::Published);
        }
        // The cell, and any slab it needs, is taken before anything is
        // published, so a capacity or lock failure leaves the table as it was.
        let cell = self.arena.acquire()?;
        let cell_bytes = self.arena.block_mut(cell);
        cell_bytes[..expected].copy_from_slice(bytes);
        cell_bytes[expected..].fill(0);
        state.blocks.insert((key.layer, key.block), cell);
        Ok(())
    }

    /// Copy one published block into `dst`, which must be exactly block-sized.
    /// An unpublished key copies nothing, and `dst` is left untouched.
    pub fn read(&mut self, key: Key, dst: &mut [u8]) -> Result<(), Error> {
        let state = self.slots.get(&key.slot).ok_or(Error::UnadmittedSlot)?;
        let expected = state.len_of(key)?;
        if dst.len() != expected {
            return Err(Error::Length {
                expected,
                got: dst.len(),
            });
        }
        let Some(cell) = state.blocks.get(&(key.layer, key.block)) else {
            return Err(Error::Missing);
        };
        dst.copy_from_slice(&self.arena.block(*cell)[..expected]);
        Ok(())
    }

    /// Pack one layer's selected tokens into `dst`: the K plane first, then the
    /// V plane, each [`PLANE_BYTES`] per token as `[selected][2][256]` BF16.
    ///
    /// `ids` are absolute token indices of the slot, in the caller's order and
    /// with duplicates kept, so the packed planes carry exactly that sequence.
    /// Bytes are copied verbatim from the published blocks, and the cell padding
    /// of a short last block is never returned. Every id resolves before a byte
    /// is copied, so a refused selection leaves `dst` untouched. Returns the
    /// bytes of one packed plane.
    pub fn pack_selected(
        &self,
        slot: Slot,
        layer: u8,
        ids: &[u32],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        let state = self.slots.get(&slot).ok_or(Error::UnadmittedSlot)?;
        if layer >= LAYERS {
            return Err(Error::Layer(layer));
        }
        if ids.len() > MAX_SELECTED {
            return Err(Error::Selected(ids.len()));
        }
        let plane = ids.len() * PLANE_BYTES;
        if dst.len() != 2 * plane {
            return Err(Error::Length {
                expected: 2 * plane,
                got: dst.len(),
            });
        }
        let blocks = ids
            .iter()
            .map(|&id| {
                if id >= state.tokens {
                    return Err(Error::Token(id));
                }
                let block = id / TOKENS_PER_BLOCK;
                state
                    .blocks
                    .get(&(layer, block))
                    .map(|cell| (id, *cell))
                    .ok_or(Error::Missing)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (k, v) = dst.split_at_mut(plane);
        for (index, (id, cell)) in blocks.into_iter().enumerate() {
            let at = index * PLANE_BYTES;
            let token = &self.arena.block(cell)
                [(id % TOKENS_PER_BLOCK) as usize * BYTES_PER_TOKEN_PER_LAYER..]
                [..BYTES_PER_TOKEN_PER_LAYER];
            k[at..at + PLANE_BYTES].copy_from_slice(&token[..PLANE_BYTES]);
            v[at..at + PLANE_BYTES].copy_from_slice(&token[PLANE_BYTES..]);
        }
        Ok(plane)
    }

    pub fn stats(&self) -> Stats {
        Stats {
            pool_tokens: self.config.pool_tokens,
            admitted_tokens: self.admitted_tokens,
            ram_budget: self.config.ram_budget,
            locked_bytes: self.arena.locked(),
        }
    }
}
