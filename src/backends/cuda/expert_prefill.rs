//! M24 opt-in long expert prefill: one weight upload per (layer, expert) key.
//!
//! One layer of a long prompt hands this module every route slot it will run:
//! ten routed ranks per row and the layer's shared expert, in the original
//! `(row, rank)` order. The stock prepared-prefill path admits ranks
//! chronologically into one wide wave per card, so a key that recurs across a
//! wave boundary is staged, uploaded and launched again, and a wave holds one
//! phase at a time. This module keeps that 32-slot grouped arithmetic and the
//! host's exact SiLU/Q8 down preparation, and changes only the dataflow around
//! them:
//!
//!   * [`Plan`] buckets the layer's slots by expert id, shared included. Every
//!     key belongs to exactly one card and is uploaded exactly once; its slots
//!     keep their original order, so the subgroup that carries a slot writes the
//!     row and rank that slot came from.
//!   * A key packs into one bounded window beside other whole keys. A key wider
//!     than one 32-slot subgroup keeps its one device range across every subgroup
//!     of its window, which the grouped prefill entries already guarantee: all
//!     bands of a cold triple wait for its single upload.
//!   * Each card owns two independent windows ([`Windows`], one `Batch` each).
//!     [`run`] issues the next window of both cards before it collects the
//!     current one, so the next window's weight DMA and gate wave overlap the
//!     current window's down compute.
//!
//! Nothing here decodes, serves or changes a default. The caller's eval session
//! opts in, and every failure is whole-layer: [`run`] aborts both windows of both
//! cards and returns no rows at all, so no partially applied layer can be
//! mistaken for a result.

use super::super::residency::expert_key;
use super::expert_batch::RANKS;
use super::ffn_device::{BatchRequest, ExpertInput};
use super::moe_ffn::{self, FfnExpert};
use crate::manifest::DType;
use std::collections::BTreeMap;

/// Physical slots: the two cards an eval session drives.
pub(crate) const SLOTS: usize = 2;

/// Prepared activation slots one grouped descriptor covers. The prefill ABI
/// validates this width, so a key wider than one subgroup spans several of them.
pub(crate) const SUBGROUP: usize = 32;

/// The narrowest window the pipeline opens: the largest layer the stock bounded
/// workspace admits. A key holds at most one slot per row, so one window holds
/// any single key of a prompt group up to this many rows; a wider prompt splits
/// into more windows instead of one unbounded wave.
pub(crate) const WINDOW_SLOTS: usize = RANKS * 512;

/// The packed weight bytes one window stages before it is full.
pub(crate) const WINDOW_BYTES: usize = 96 << 20;

/// The widest prompt group one layer may resolve. It is the eval's own prompt
/// bound; the pipeline splits whatever it is handed into bounded windows.
pub(crate) const MAX_ROWS: usize = 4096;

/// The staging a window is sized and filled by.
///
/// `slots` is the prepared activation capacity and the job count of one wave, so
/// a window never holds more; `bytes` is the packed weight bytes it stages at
/// once. Both are fixed when the session opens its windows, and the plan fills
/// them whole so one window's fixed costs are amortized over many keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Caps {
    pub(crate) slots: usize,
    pub(crate) bytes: usize,
}

impl Caps {
    /// The caps a prompt group of `rows` rows needs.
    ///
    /// A window is at least `rows` slots wide, because one key holds at most one
    /// slot per row and a key is never split, and at most [`WINDOW_SLOTS`] wide, so
    /// a long prompt splits into more windows rather than one unbounded wave. A
    /// short prompt therefore reserves only the slots it can fill.
    pub(crate) fn for_rows(rows: usize) -> Self {
        Self {
            slots: rows.max(RANKS * rows).min(WINDOW_SLOTS),
            bytes: WINDOW_BYTES,
        }
    }
}

/// One route slot of one prompt row, in the order the layer produced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) row: usize,
    pub(crate) rank: usize,
}

/// One expert key of this layer: every slot it serves, and the one upload that
/// backs all of them.
pub(crate) struct Key<'a> {
    /// The routed expert id, or the shared id for the layer's shared key.
    pub(crate) expert: usize,
    /// The session's stable key for that expert in this layer, which the resident
    /// cache and the batch entries address.
    pub(crate) key: usize,
    /// The stored formats the admission charges and the batch entries bind.
    pub(crate) gate_up: DType,
    pub(crate) down: DType,
    /// The three packed planes the upload copies, in the arena's order.
    pub(crate) planes: FfnExpert<'a>,
    /// What that upload copies: gate and up, then down.
    pub(crate) bytes: usize,
    /// The same triple as the arena stages it: each of the three planes may be
    /// padded to its own alignment, which the window must budget for.
    pub(crate) staged: usize,
    /// Every slot of this key, in original `(row, rank)` order. Its 32-slot
    /// subgroups are consecutive slices of this list.
    pub(crate) slots: Vec<Slot>,
}

impl Key<'_> {
    /// The 32-slot subgroups this key's one wave walks, in original order. Each
    /// subgroup is one descriptor group of the grouped prefill entries: slot `s`
    /// of a subgroup reads prepared slot `s` and writes its own row and rank.
    pub(crate) fn subgroups(&self) -> impl Iterator<Item = &[Slot]> {
        self.slots.chunks(SUBGROUP)
    }
}

/// The whole keys one window stages, computes and settles together.
pub(crate) struct Window<'a> {
    pub(crate) keys: Vec<Key<'a>>,
    pub(crate) bytes: usize,
    pub(crate) staged: usize,
    pub(crate) slots: usize,
}

impl Window<'_> {
    fn empty() -> Self {
        Self {
            keys: Vec::new(),
            bytes: 0,
            staged: 0,
            slots: 0,
        }
    }

    /// Whether one more key still fits this window whole.
    ///
    /// A key is never split across windows: its upload is one device range, so
    /// every subgroup that reads it must be in the same window.
    fn admits(&self, key: &Key<'_>, caps: Caps) -> bool {
        self.slots
            .checked_add(key.slots.len())
            .is_some_and(|slots| slots <= caps.slots)
            && self
                .staged
                .checked_add(key.staged)
                .is_some_and(|staged| staged <= caps.bytes)
    }
}

/// One card's windows, in issue order. Window `w` runs on staging slot `w % 2`,
/// so consecutive windows never share a staging slot.
#[derive(Default)]
pub(crate) struct Card<'a> {
    pub(crate) windows: Vec<Window<'a>>,
}

impl Card<'_> {
    pub(crate) fn bytes(&self) -> usize {
        self.windows.iter().map(|window| window.bytes).sum()
    }

    pub(crate) fn slots(&self) -> usize {
        self.windows.iter().map(|window| window.slots).sum()
    }

    pub(crate) fn keys(&self) -> usize {
        self.windows.iter().map(|window| window.keys.len()).sum()
    }
}

/// A layer's complete long-prefill plan: every slot of every input row, bucketed
/// into whole keys, packed into bounded windows and placed on one card each.
pub(crate) struct Plan<'a> {
    pub(crate) layer: usize,
    /// Routed ranks per row. The shared expert's rank index is `ranks`.
    pub(crate) ranks: usize,
    pub(crate) rows: usize,
    pub(crate) cards: [Card<'a>; SLOTS],
}

impl<'a> Plan<'a> {
    /// Buckets `inputs` by expert and places the keys.
    ///
    /// `inputs` is the layer's whole prompt group: one activation row and its
    /// already-selected routed ids in rank order per entry. `banks` names the
    /// stored formats and packed planes of one expert id, the shared id included;
    /// a missing id is a whole-layer refusal, because a key with no planes has
    /// nothing to upload.
    ///
    /// Every slot keeps its original `(row, rank)` place, every key lands on
    /// exactly one card, and the placement is deterministic: the widest key goes
    /// first, then the widest remaining, each onto the card with the fewest staged
    /// bytes, then slots, then windows. Bytes lead because the card's DMA is the
    /// long pole; slots break the tie so compute stays balanced too.
    pub(crate) fn plan(
        layer: usize,
        inputs: &[(&[f32], &[usize])],
        banks: impl Fn(usize) -> Option<(DType, DType, FfnExpert<'a>)>,
        caps: Caps,
    ) -> Result<Self, String> {
        let rows = inputs.len();
        if rows == 0 || rows > MAX_ROWS {
            return Err(format!("long prefill layer takes 1–{MAX_ROWS} rows"));
        }
        let ranks = inputs[0].1.len();
        if ranks == 0 || ranks + 1 > RANKS {
            return Err(format!(
                "long prefill layer needs 1–{} routed ranks per row",
                RANKS - 1
            ));
        }
        // Two route slots of one row are two different experts by construction;
        // a duplicate would put two slots of one row in one key and break the
        // "one slot per row per key" bound the window is sized by.
        let mut buckets: BTreeMap<usize, Vec<Slot>> = BTreeMap::new();
        for (row, (x, ids)) in inputs.iter().enumerate() {
            if x.len() != moe_ffn::WIDTH {
                return Err("long prefill row is not one FFN width".into());
            }
            if ids.len() != ranks {
                return Err("long prefill rows disagree on rank count".into());
            }
            for (rank, &expert) in ids.iter().enumerate() {
                if expert >= moe_ffn::EXPERTS {
                    return Err(format!("expert {expert} is not a routed id"));
                }
                if ids[..rank].contains(&expert) {
                    return Err(format!("row {row} routes expert {expert} twice"));
                }
                buckets.entry(expert).or_default().push(Slot { row, rank });
            }
            // The shared expert is every row's last slot, as in the stock route.
            buckets
                .entry(moe_ffn::EXPERTS)
                .or_default()
                .push(Slot { row, rank: ranks });
        }
        let mut keys: Vec<Key<'a>> = Vec::with_capacity(buckets.len());
        for (expert, slots) in buckets {
            let (gate_up, down, planes) =
                banks(expert).ok_or_else(|| format!("missing planes for expert {expert}"))?;
            // What the key's one upload copies: its gate and up planes, then down.
            let bytes = planes
                .gate
                .len()
                .checked_mul(2)
                .and_then(|n| n.checked_add(planes.down.len()))
                .ok_or_else(|| format!("expert {expert} plane bytes overflow"))?;
            if slots.len() > caps.slots {
                return Err(format!(
                    "expert {expert} carries {} slots, more than one window's {}",
                    slots.len(),
                    caps.slots
                ));
            }
            keys.push(Key {
                expert,
                key: expert_key(layer, expert),
                gate_up,
                down,
                planes,
                bytes,
                // Three planes, each up to one alignment tail: the bound the
                // grouped entries check before they stage a window.
                staged: bytes.saturating_add(3 * 255),
                slots,
            });
        }
        keys.sort_by(|a, b| {
            b.slots
                .len()
                .cmp(&a.slots.len())
                .then(b.bytes.cmp(&a.bytes))
                .then(a.expert.cmp(&b.expert))
        });
        let mut cards: [Card<'a>; SLOTS] = std::array::from_fn(|_| Card::default());
        // Staged bytes, staged slots and window count per card, kept beside the
        // windows so placement never rescans them.
        let mut load = [(0usize, 0usize, 0usize); SLOTS];
        for key in keys {
            let card = (0..SLOTS)
                .min_by_key(|&index| (load[index].0, load[index].1, load[index].2, index))
                .expect("two cards");
            let fits = cards[card]
                .windows
                .last()
                .is_some_and(|window| window.admits(&key, caps));
            if !fits {
                cards[card].windows.push(Window::empty());
                load[card].2 += 1;
            }
            let window = cards[card]
                .windows
                .last_mut()
                .expect("a window was opened or already open");
            load[card].0 += key.bytes;
            load[card].1 += key.slots.len();
            window.bytes += key.bytes;
            window.staged += key.staged;
            window.slots += key.slots.len();
            window.keys.push(key);
        }
        Ok(Self {
            layer,
            ranks,
            rows,
            cards,
        })
    }

    pub(crate) fn uploads(&self) -> usize {
        self.cards.iter().map(Card::keys).sum()
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.cards.iter().map(Card::bytes).sum()
    }

    pub(crate) fn windows(&self) -> usize {
        self.cards.iter().map(|card| card.windows.len()).sum()
    }

    pub(crate) fn slots(&self) -> usize {
        self.cards.iter().map(Card::slots).sum()
    }

    pub(crate) fn subgroups(&self) -> usize {
        self.cards
            .iter()
            .flat_map(|card| &card.windows)
            .flat_map(|window| &window.keys)
            .map(|key| key.subgroups().count())
            .sum()
    }
}

/// One card's window operations, as the layer schedule drives them.
///
/// The device implementation is `FfnDevice` over one bounded `Batch` per window
/// index; the tests drive a recording double, so the schedule's order, its abort
/// and its counters are checked without a device.
pub(crate) trait Windows {
    /// Stages one window's activations, packs and uploads its cold keys, and
    /// launches its gate wave with the readback in flight. Returns with the gate
    /// wave unsettled: the caller issues the peer window before waiting on it.
    fn open(&mut self, window: usize, requests: &[BatchRequest<'_>]) -> Result<(), String>;

    /// Waits for that gate wave, prepares the window's down operand on the host
    /// and launches its down wave, returning before the down wave settles.
    ///
    /// Splitting the launch from the collection is what lets a caller submit every
    /// card's down wave before it waits on any of them: the host gap between them
    /// overlaps the peer card's down compute.
    fn launch(&mut self, window: usize, requests: &[BatchRequest<'_>]) -> Result<(), String>;

    /// Settles the window's down wave and returns one output row per request in
    /// request order. Only this call waits on that wave.
    fn finish(
        &mut self,
        window: usize,
        requests: &[BatchRequest<'_>],
    ) -> Result<Vec<Vec<f32>>, String>;

    fn launch_layer(
        &mut self,
        _window: usize,
        _requests: &[BatchRequest<'_>],
        _first: usize,
    ) -> Result<(), String> {
        Err("expert staging does not support a device layer destination".into())
    }

    fn settle_layer(&mut self, _window: usize, _slots: usize) -> Result<(), String> {
        Err("expert staging does not own a device layer destination".into())
    }

    /// Settles a window whose wave may be in flight and publishes nothing.
    fn abort(&mut self, window: usize) -> Result<(), String>;
}

/// The two cards a plan runs on, and the admission the pipeline needs from them.
///
/// The eval session's residency owns both devices and their arena, so it decides
/// where a key lives; the pipeline only says which key a window needs and when
/// that key's range is free again.
pub(crate) trait Cards {
    /// Runs `work` against one card's windows.
    fn with<R>(
        &mut self,
        card: usize,
        work: impl FnOnce(&mut dyn Windows) -> Result<R, String>,
    ) -> Result<R, String>;

    /// Reserves one whole key's range on `card` before any of its slots runs.
    /// `Ok(false)` means the card has no room, which refuses the layer: the
    /// pipeline never evicts a key by itself.
    fn reserve(&mut self, card: usize, key: &Key<'_>) -> Result<bool, String>;

    /// A whole key's last consumer has settled and its rows were copied out.
    /// A configured cache may keep the filled range; a transient cache frees it.
    fn complete(&mut self, card: usize, key: &Key<'_>) -> Result<(), String> {
        self.release(card, key)
    }

    /// Early route rows never escape the device-layer sink.
    fn fold(&mut self, _map: &FoldMap<'_>) -> Result<Vec<Vec<f32>>, String> {
        Err("expert pair does not support an ordered device fold".into())
    }

    /// A failed drain does not return buffer or context reuse rights.
    fn quarantine_unsettled(&mut self) {}

    /// Cancels an unpublished reservation, only before enqueue or after abort
    /// established that all readers settled. Never publishes a retained key.
    fn release(&mut self, card: usize, key: &Key<'_>) -> Result<(), String>;
}

/// What one layer cost, and what proves the dataflow: one upload per key, one
/// window per bounded group, and how many windows were issued while their card
/// still held an unsettled window on its other staging slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) keys: usize,
    pub(crate) upload_bytes: usize,
    pub(crate) windows: usize,
    pub(crate) subgroups: usize,
    /// Route slots, which is also the number of per-rank requests the layer made.
    pub(crate) requests: usize,
    pub(crate) overlapped: usize,
}

/// A bijection from logical routed ranks (shared last) to compact down slots.
pub(crate) struct FoldMap<'a> {
    pub(crate) refs: Vec<i32>,
    pub(crate) weights: &'a [f32],
    pub(crate) rows: usize,
    pub(crate) ranks: usize,
    pub(crate) counts: [usize; SLOTS],
    starts: [Vec<usize>; SLOTS],
}

impl<'a> FoldMap<'a> {
    fn new(
        plan: &Plan<'_>,
        weights: &'a [f32],
        spots: &[Vec<Vec<Slot>>; SLOTS],
    ) -> Result<Self, String> {
        let (rows, ranks) = (plan.rows, plan.ranks + 1);
        if rows.checked_mul(ranks) != Some(weights.len()) || weights.iter().any(|w| !w.is_finite())
        {
            return Err(
                "expert fold needs finite coefficients for every routed and shared slot".into(),
            );
        }
        let mut refs = vec![i32::MIN; weights.len()];
        let mut counts = [0; SLOTS];
        let mut starts = std::array::from_fn(|_| Vec::new());
        for (card, list) in spots.iter().enumerate() {
            for window in list {
                starts[card].push(counts[card]);
                for spot in window {
                    if spot.row >= rows || spot.rank >= ranks {
                        return Err("expert fold route slot out of range".into());
                    }
                    let cell = &mut refs[spot.row * ranks + spot.rank];
                    if *cell != i32::MIN {
                        return Err("expert fold route slot written twice".into());
                    }
                    let index =
                        i32::try_from(counts[card]).map_err(|_| "expert fold index overflow")?;
                    *cell = if card == 0 { index } else { !index };
                    counts[card] += 1;
                }
            }
        }
        if refs.contains(&i32::MIN) {
            return Err("expert fold is missing a route slot".into());
        }
        Ok(Self {
            refs,
            weights,
            rows,
            ranks,
            counts,
            starts,
        })
    }
}

pub(crate) enum Output {
    Ranked(Vec<Vec<Option<Vec<f32>>>>),
    Folded(Vec<Vec<f32>>),
}

/// Runs one layer's plan on both cards and returns one output slot list per row.
///
/// `operand` names the prepared activation of one row for one bank: `(row,
/// shared)`, where `shared` selects the layer's shared expert. Every request is
/// built here, so a key's first slot carries its one upload and its later slots
/// reuse the range it filled.
///
/// The schedule is per card, one window ahead:
///
/// ```text
/// open card0 w0, open card1 w0
/// open card0 w1, open card1 w1      <- DMA and gate of w1 overlap w0's compute
/// close card0 w0, close card1 w0
/// open card0 w2, open card1 w2
/// close card0 w1, close card1 w1
/// ...
/// ```
///
/// After a window's last readback, its keys can be retained or reclaimed.
/// Any failure aborts every window of both cards and returns `Err`: no row
/// is published at all.
pub(crate) fn run<'a, C: Cards>(
    cards: &mut C,
    plan: &Plan<'a>,
    operand: impl Fn(usize, bool) -> Option<ExpertInput<'a>>,
) -> Result<(Vec<Vec<Option<Vec<f32>>>>, Stats), String> {
    match run_output(cards, plan, operand, None)? {
        (Output::Ranked(rows), stats) => Ok((rows, stats)),
        _ => unreachable!("ranked output was requested"),
    }
}

pub(crate) fn run_output<'a, C: Cards>(
    cards: &mut C,
    plan: &Plan<'a>,
    operand: impl Fn(usize, bool) -> Option<ExpertInput<'a>>,
    weights: Option<&[f32]>,
) -> Result<(Output, Stats), String> {
    let mut rows = weights
        .is_none()
        .then(|| vec![vec![None; plan.ranks + 1]; plan.rows]);
    let mut stats = Stats {
        keys: plan.uploads(),
        upload_bytes: plan.upload_bytes(),
        windows: plan.windows(),
        subgroups: plan.subgroups(),
        requests: plan.slots(),
        overlapped: 0,
    };
    // One request list and its matching `(row, rank)` list per window, in key
    // order, so a window's outputs scatter back to the slots that asked for them.
    let mut requests: [Vec<Vec<BatchRequest<'a>>>; SLOTS] =
        std::array::from_fn(|card| vec![Vec::new(); plan.cards[card].windows.len()]);
    let mut spots: [Vec<Vec<Slot>>; SLOTS] =
        std::array::from_fn(|card| vec![Vec::new(); plan.cards[card].windows.len()]);
    for card in 0..SLOTS {
        for (index, window) in plan.cards[card].windows.iter().enumerate() {
            for key in &window.keys {
                let shared = key.expert == moe_ffn::EXPERTS;
                for (position, slot) in key.slots.iter().enumerate() {
                    let input = operand(slot.row, shared).ok_or_else(|| {
                        format!(
                            "no prepared operand for expert {} at row {}",
                            key.expert, slot.row
                        )
                    })?;
                    requests[card][index].push(BatchRequest {
                        key: key.key,
                        input,
                        // Only the key's first slot supplies its one upload; the
                        // grouped entries keep that range live for every subgroup.
                        cold: (position == 0).then_some(key.planes),
                    });
                    spots[card][index].push(*slot);
                }
            }
        }
    }
    let fold = weights
        .map(|weights| FoldMap::new(plan, weights, &spots))
        .transpose()?;
    let outcome = (|| -> Result<(), String> {
        let depth = plan
            .cards
            .iter()
            .map(|card| card.windows.len())
            .max()
            .unwrap_or(0);
        // Reserves one window's keys, then issues it on its card's staging slot.
        let issue = |cards: &mut C,
                     card: usize,
                     step: usize,
                     in_flight: &mut usize,
                     stats: &mut Stats|
         -> Result<(), String> {
            let keys = &plan.cards[card].windows[step].keys;
            for (index, key) in keys.iter().enumerate() {
                if !cards.reserve(card, key)? {
                    for done in &keys[..index] {
                        let _ = cards.release(card, done);
                    }
                    return Err(format!(
                        "long prefill cannot admit expert {} on card {card}",
                        key.expert
                    ));
                }
            }
            if *in_flight > 0 {
                stats.overlapped += 1;
            }
            let slot = step % SLOTS;
            cards.with(card, |stage| stage.open(slot, &requests[card][step]))?;
            *in_flight += 1;
            Ok(())
        };
        let mut in_flight = [0usize; SLOTS];
        // Prime both cards: each card's first window is in flight before anything
        // is collected, so the two cards never wait on each other's staging.
        for card in 0..SLOTS {
            if plan.cards[card].windows.is_empty() {
                continue;
            }
            issue(cards, card, 0, &mut in_flight[card], &mut stats)?;
        }
        for step in 0..depth {
            // Issue the next window of both cards, then submit both cards' down
            // waves, and only then wait: the next window's weight DMA and gate wave
            // overlap this window's down compute, and neither card's wait blocks
            // the other's launch.
            for card in 0..SLOTS {
                if plan.cards[card].windows.len() > step + 1 {
                    issue(cards, card, step + 1, &mut in_flight[card], &mut stats)?;
                }
            }
            for card in 0..SLOTS {
                if plan.cards[card].windows.len() <= step {
                    continue;
                }
                let slot = step % SLOTS;
                let window = &requests[card][step];
                if let Some(fold) = fold.as_ref() {
                    cards.with(card, |stage| {
                        stage.launch_layer(slot, window, fold.starts[card][step])
                    })?;
                } else {
                    cards.with(card, |stage| stage.launch(slot, window))?;
                }
            }
            for card in 0..SLOTS {
                if plan.cards[card].windows.len() <= step {
                    continue;
                }
                let slot = step % SLOTS;
                let window = &requests[card][step];
                if let Some(rows) = &mut rows {
                    let output = cards.with(card, |stage| stage.finish(slot, window))?;
                    if output.len() != window.len() {
                        return Err("long prefill output cardinality".into());
                    }
                    for (&spot, row) in spots[card][step].iter().zip(output) {
                        if !row.iter().all(|value| value.is_finite()) {
                            return Err(format!(
                                "long prefill expert row is not finite at ({}, {})",
                                spot.row, spot.rank
                            ));
                        }
                        rows[spot.row][spot.rank] = Some(row);
                    }
                } else {
                    cards.with(card, |stage| stage.settle_layer(slot, window.len()))?;
                }
                in_flight[card] -= 1;
                // All subgroups of each key belong to this same window. Only
                // after their last readback can the cache retain or reclaim it.
                for key in &plan.cards[card].windows[step].keys {
                    cards.complete(card, key)?;
                }
            }
        }
        Ok(())
    })();
    match outcome {
        Ok(()) => {
            let output = match fold {
                Some(fold) => Output::Folded(cards.fold(&fold)?),
                None => Output::Ranked(rows.expect("host slots were requested")),
            };
            Ok((output, stats))
        }
        Err(error) => {
            let mut all_settled = true;
            for card in 0..SLOTS {
                let mut settled = true;
                for slot in 0..SLOTS {
                    settled &= cards.with(card, |stage| stage.abort(slot)).is_ok();
                }
                // A failed drain is not a fence. Leave all ranges on this
                // card to the retiring context instead of making them reusable.
                all_settled &= settled;
                if settled {
                    for window in &plan.cards[card].windows {
                        for key in &window.keys {
                            let _ = cards.release(card, key);
                        }
                    }
                }
            }
            if !all_settled {
                cards.quarantine_unsettled();
            }
            Err(error)
        }
    }
}

/// Marks one more unsettled window on a card and reports whether it already held
/// one, which is the overlap the schedule is built to create.
fn windows_pending(in_flight: &mut usize) -> bool {
    let was = *in_flight > 0;
    *in_flight += 1;
    was
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc};

    /// Packed planes of the pinned layer-0 geometry, sized for a byte count and
    /// never read: these tests exercise placement, not arithmetic.
    struct Planes {
        gate: Vec<u8>,
        down: Vec<u8>,
    }

    impl Planes {
        fn new() -> Self {
            Self {
                gate: vec![0u8; 1_000],
                down: vec![0u8; 400],
            }
        }

        fn expert(&self) -> FfnExpert<'_> {
            FfnExpert {
                gate: &self.gate,
                up: &self.gate,
                down: &self.down,
            }
        }

        fn bytes(&self) -> usize {
            2 * self.gate.len() + self.down.len()
        }
    }

    fn rows(ids: &[Vec<usize>]) -> (Vec<Vec<f32>>, Vec<Vec<usize>>) {
        let x = (0..ids.len())
            .map(|_| vec![0.125f32; moe_ffn::WIDTH])
            .collect();
        (x, ids.to_vec())
    }

    fn inputs<'a>(x: &'a [Vec<f32>], ids: &'a [Vec<usize>]) -> Vec<(&'a [f32], &'a [usize])> {
        x.iter()
            .zip(ids)
            .map(|(x, ids)| (x.as_slice(), ids.as_slice()))
            .collect()
    }

    fn plan<'a>(ids: &[Vec<usize>], planes: &'a Planes) -> (Vec<Vec<f32>>, Plan<'a>) {
        let (x, ids) = rows(ids);
        let plan = Plan::plan(
            3,
            &inputs(&x, &ids),
            |_| Some((DType::IQ2S, DType::Q5_0, planes.expert())),
            Caps::for_rows(ids.len()),
        )
        .expect("the routes are valid");
        (x, plan)
    }

    #[test]
    fn device_fold_maps_window_order_to_logical_rank_order() {
        let planes = Planes::new();
        let (_, plan) = plan(&[vec![1, 2], vec![2, 3]], &planes);
        let slot = |row, rank| Slot { row, rank };
        let mut spots = [
            vec![vec![slot(1, 2), slot(0, 0)], vec![slot(1, 1)]],
            vec![vec![slot(0, 1)], vec![slot(1, 0), slot(0, 2)]],
        ];
        let weights = [0.25, 0.5, 0.75, 0.625, 0.375, 0.875];
        let map = FoldMap::new(&plan, &weights, &spots).unwrap();
        assert_eq!(map.counts, [3, 3]);
        assert_eq!(map.starts, [vec![0, 2], vec![0, 1]]);
        assert_eq!(map.refs, [1, !0, !2, !1, 2, 0]);
        assert_eq!(map.weights, &weights);
        assert!(FoldMap::new(&plan, &weights[..5], &spots).is_err());
        spots[1][1][1] = slot(0, 0);
        assert!(FoldMap::new(&plan, &weights, &spots).is_err());
        spots[1][1].pop();
        assert!(FoldMap::new(&plan, &weights, &spots).is_err());
    }

    #[test]
    fn plan_buckets_whole_keys_and_keeps_every_original_slot() {
        let planes = Planes::new();
        let (_, plan) = plan(
            &[vec![1, 2, 3], vec![1, 2, 4], vec![1, 3, 4], vec![2, 3, 4]],
            &planes,
        );
        assert_eq!(plan.ranks, 3);
        assert_eq!(plan.rows, 4);
        // Five keys: four routed ids and the shared expert every row ends with.
        assert_eq!(plan.uploads(), 5);
        assert_eq!(plan.slots(), 4 * 4);
        assert_eq!(plan.upload_bytes(), 5 * planes.bytes());
        let mut seen: Vec<(usize, usize)> = plan
            .cards
            .iter()
            .flat_map(|card| &card.windows)
            .flat_map(|window| &window.keys)
            .flat_map(|key| key.slots.iter().map(|slot| (slot.row, slot.rank)))
            .collect();
        seen.sort_unstable();
        let mut expected: Vec<_> = (0..4)
            .flat_map(|row| (0..=3).map(move |rank| (row, rank)))
            .collect();
        expected.sort_unstable();
        assert_eq!(seen, expected, "every slot is planned exactly once");
        // A key's own slots stay in the order the layer produced them, which is
        // what makes subgroup `s` write exactly that slot's row and rank.
        for card in &plan.cards {
            for window in &card.windows {
                for key in &window.keys {
                    let mut order = key.slots.clone();
                    order.sort_unstable_by_key(|slot| (slot.row, slot.rank));
                    assert_eq!(order, key.slots);
                }
            }
        }
    }

    #[test]
    fn a_key_wider_than_one_subgroup_reuses_its_slot_zero_on_the_third_window() {
        let planes = Planes::new();
        // Seventy rows, one routed rank each: one key holds seventy slots, so it
        // spans three 32-slot subgroups and the third starts the ABI at slot zero.
        let (_, plan) = plan(&vec![vec![7]; 70], &planes);
        let key = plan
            .cards
            .iter()
            .flat_map(|card| &card.windows)
            .flat_map(|window| &window.keys)
            .find(|key| key.expert == 7)
            .expect("the routed key");
        let widths: Vec<_> = key.subgroups().map(<[Slot]>::len).collect();
        assert_eq!(widths, [32, 32, 6]);
        let starts: Vec<_> = key.subgroups().map(|subgroup| subgroup[0].row).collect();
        assert_eq!(starts, [0, 32, 64], "each subgroup starts its own 32 slots");
        // The key is uploaded once for all three subgroups and lives in one
        // window, so its device range is the same range throughout.
        assert_eq!(plan.uploads(), 2, "one routed key and one shared key");
        assert_eq!(
            plan.cards
                .iter()
                .flat_map(|card| &card.windows)
                .flat_map(|window| &window.keys)
                .filter(|key| key.expert == 7)
                .count(),
            1
        );
    }

    #[test]
    fn placement_keeps_both_cards_busy_and_balanced_by_staged_bytes() {
        let planes = Planes::new();
        let ids: Vec<Vec<usize>> = (0..32).map(|row| vec![row % 6, (row + 1) % 6]).collect();
        let (_, plan) = plan(&ids, &planes);
        let bytes: Vec<_> = plan.cards.iter().map(Card::bytes).collect();
        let slots: Vec<_> = plan.cards.iter().map(Card::slots).collect();
        assert!(bytes.iter().all(|&b| b > 0), "both cards take keys");
        assert!(
            bytes.iter().max().unwrap() - bytes.iter().min().unwrap() <= planes.bytes(),
            "one key is the widest placement gap: {bytes:?}"
        );
        assert_eq!(slots.iter().sum::<usize>(), plan.slots());
        assert_eq!(plan.upload_bytes(), bytes.iter().sum::<usize>());
        // Seven keys over two cards: no card idles while the other has two
        // windows more than it.
        let windows: Vec<_> = plan.cards.iter().map(|card| card.windows.len()).collect();
        assert!(windows.iter().all(|&count| count > 0));
        assert!(windows.iter().max().unwrap() - windows.iter().min().unwrap() <= 1);
    }

    #[test]
    fn a_route_set_with_a_repeated_expert_is_refused() {
        let planes = Planes::new();
        let (x, ids) = rows(&[vec![4, 4, 5]]);
        let refused = Plan::plan(
            0,
            &inputs(&x, &ids),
            |_| Some((DType::IQ2S, DType::Q5_0, planes.expert())),
            Caps::for_rows(1),
        );
        assert!(refused.is_err(), "one row cannot route one expert twice");
    }

    #[test]
    fn a_key_without_planes_refuses_the_whole_layer() {
        let planes = Planes::new();
        let (x, ids) = rows(&[vec![4, 5]]);
        let refused = Plan::plan(
            0,
            &inputs(&x, &ids),
            |expert| (expert != 5).then(|| (DType::IQ2S, DType::Q5_0, planes.expert())),
            Caps::for_rows(1),
        );
        assert!(refused.is_err(), "a missing key leaves nothing to upload");
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Open {
            card: usize,
            slot: usize,
            jobs: usize,
            uploads: usize,
        },
        Launch {
            card: usize,
            slot: usize,
        },
        Finish {
            card: usize,
            slot: usize,
        },
        Abort {
            card: usize,
            slot: usize,
        },
        Reserve {
            card: usize,
            key: usize,
        },
    }

    /// One card's double: it records the schedule, answers one row per request,
    /// and can be told to refuse a key or fail a down launch.
    struct Stage {
        card: usize,
        log: Rc<RefCell<Vec<Event>>>,
        fail_launch: bool,
        fail_abort: bool,
        refuse: Option<usize>,
        residents: Vec<usize>,
    }

    impl Stage {
        fn new(card: usize, log: &Rc<RefCell<Vec<Event>>>) -> Self {
            Self {
                card,
                log: Rc::clone(log),
                fail_launch: false,
                fail_abort: false,
                refuse: None,
                residents: Vec::new(),
            }
        }
    }

    impl Windows for Stage {
        fn open(&mut self, slot: usize, requests: &[BatchRequest<'_>]) -> Result<(), String> {
            assert!(!requests.is_empty(), "a window always carries work");
            self.log.borrow_mut().push(Event::Open {
                card: self.card,
                slot,
                jobs: requests.len(),
                uploads: requests.iter().filter(|r| r.cold.is_some()).count(),
            });
            Ok(())
        }

        fn launch(&mut self, slot: usize, requests: &[BatchRequest<'_>]) -> Result<(), String> {
            assert!(!requests.is_empty());
            if self.fail_launch {
                return Err("expert window down launch failed".into());
            }
            self.log.borrow_mut().push(Event::Launch {
                card: self.card,
                slot,
            });
            Ok(())
        }

        fn finish(
            &mut self,
            slot: usize,
            requests: &[BatchRequest<'_>],
        ) -> Result<Vec<Vec<f32>>, String> {
            self.log.borrow_mut().push(Event::Finish {
                card: self.card,
                slot,
            });
            Ok(requests
                .iter()
                .map(|_| vec![1.0f32; moe_ffn::WIDTH])
                .collect())
        }

        fn abort(&mut self, slot: usize) -> Result<(), String> {
            self.log.borrow_mut().push(Event::Abort {
                card: self.card,
                slot,
            });
            if self.fail_abort {
                return Err("expert window drain was not confirmed".into());
            }
            Ok(())
        }
    }

    /// Both cards, split by index, so one `run` drives the real schedule.
    struct Pair<'a> {
        stages: [&'a mut Stage; SLOTS],
    }

    impl Cards for Pair<'_> {
        fn with<R>(
            &mut self,
            card: usize,
            work: impl FnOnce(&mut dyn Windows) -> Result<R, String>,
        ) -> Result<R, String> {
            work(self.stages[card])
        }

        fn reserve(&mut self, card: usize, key: &Key<'_>) -> Result<bool, String> {
            let stage = &mut self.stages[card];
            stage
                .log
                .borrow_mut()
                .push(Event::Reserve { card, key: key.key });
            if stage.refuse == Some(key.expert) {
                return Ok(false);
            }
            stage.residents.push(key.key);
            Ok(true)
        }

        fn release(&mut self, card: usize, key: &Key<'_>) -> Result<(), String> {
            let stage = &mut self.stages[card];
            if let Some(at) = stage
                .residents
                .iter()
                .position(|&resident| resident == key.key)
            {
                stage.residents.swap_remove(at);
            }
            Ok(())
        }
    }

    /// Runs one plan against the doubles. The operand is a raw row: these tests
    /// never reach a device, so the encoding the batch ABI would demand is not
    /// what they exercise.
    fn drive<'a>(
        plan: &Plan<'a>,
        x: &'a [Vec<f32>],
        stages: [&'a mut Stage; SLOTS],
    ) -> Result<(Vec<Vec<Option<Vec<f32>>>>, Stats), String> {
        run(&mut Pair { stages }, plan, |row, _shared| {
            x.get(row).map(|row| ExpertInput::Raw(row))
        })
    }

    /// A plan of many keys placed into several small windows per card, which is
    /// what the cross-window schedule only shows at more than one window.
    fn narrow<'a>(ids: &[Vec<usize>], planes: &'a Planes) -> (Vec<Vec<f32>>, Plan<'a>) {
        let (x, ids) = rows(ids);
        // Three keys per window, so nine keys make three windows a card.
        let caps = Caps {
            slots: 64,
            bytes: 3 * (planes.bytes() + 3 * 255),
        };
        let plan = Plan::plan(
            3,
            &inputs(&x, &ids),
            |_| Some((DType::IQ2S, DType::Q5_0, planes.expert())),
            caps,
        )
        .expect("the routes are valid");
        (x, plan)
    }

    #[test]
    fn every_card_opens_and_launches_before_anything_is_collected() {
        let planes = Planes::new();
        // Nine keys over at least two windows a card: the schedule's whole point.
        let (x, plan) = narrow(
            &[
                vec![1, 2],
                vec![3, 4],
                vec![5, 6],
                vec![7, 8],
                vec![1, 3],
                vec![5, 7],
            ],
            &planes,
        );
        assert!(
            plan.cards.iter().all(|card| card.windows.len() > 1),
            "both cards plan several windows: {:?}",
            plan.cards
                .iter()
                .map(|card| card.windows.len())
                .collect::<Vec<_>>()
        );
        let log = Rc::new(RefCell::new(Vec::new()));
        let [mut left, mut right] = [Stage::new(0, &log), Stage::new(1, &log)];
        let (rows, stats) = drive(&plan, &x, [&mut left, &mut right]).expect("the plan runs");
        assert_eq!(rows.len(), plan.rows);
        assert!(rows.iter().all(|row| row.iter().all(Option::is_some)));
        assert_eq!(stats.keys, plan.uploads());
        assert_eq!(stats.requests, plan.slots());
        assert_eq!(stats.upload_bytes, plan.upload_bytes());
        let events = log.borrow();
        let at = |predicate: &dyn Fn(&Event) -> bool| -> Option<usize> {
            events.iter().position(|event| predicate(event))
        };
        for card in 0..SLOTS {
            let opens: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    Event::Open { card: c, slot, .. } if *c == card => Some(*slot),
                    _ => None,
                })
                .collect();
            let finishes = events
                .iter()
                .filter(|event| matches!(event, Event::Finish { card: c, .. } if *c == card))
                .count();
            assert!(opens.len() > 1);
            assert_eq!(opens.len(), finishes);
            assert!(
                opens.windows(2).all(|pair| pair[0] != pair[1]),
                "consecutive windows never share a staging slot: {opens:?}"
            );
            // Every window is launched before it is collected.
            for (step, slot) in opens.iter().enumerate() {
                let launched = at(&|event| matches!(event, Event::Launch { card: c, slot: s } if *c == card && s == slot)).expect("launched");
                let finished = at(&|event| matches!(event, Event::Finish { card: c, slot: s } if *c == card && s == slot)).expect("finished");
                assert!(
                    launched < finished,
                    "window {step} launched before it is collected"
                );
            }
        }
        // The peer-before-wait order: the second card's down launch is submitted
        // before the first card's first collect.
        let first_finish = at(&|event| matches!(event, Event::Finish { .. })).unwrap();
        let both_launched = (0..SLOTS).all(|card| {
            at(&|event| matches!(event, Event::Launch { card: c, .. } if *c == card))
                .is_some_and(|index| index < first_finish)
        });
        assert!(
            both_launched,
            "both cards submit their down wave before either waits"
        );
        let used = plan
            .cards
            .iter()
            .filter(|card| !card.windows.is_empty())
            .count();
        assert_eq!(stats.overlapped, stats.windows - used);
        // One upload per key for the layer, whatever the window count.
        let uploads: usize = events
            .iter()
            .filter_map(|event| match event {
                Event::Open { uploads, .. } => Some(*uploads),
                _ => None,
            })
            .sum();
        assert_eq!(uploads, plan.uploads());
    }

    #[test]
    fn one_failed_window_aborts_every_window_and_publishes_no_rows() {
        let planes = Planes::new();
        let (x, plan) = narrow(&[vec![1, 2], vec![3, 4]], &planes);
        let log = Rc::new(RefCell::new(Vec::new()));
        let [mut left, mut right] = [Stage::new(0, &log), Stage::new(1, &log)];
        left.fail_launch = true;
        let outcome = drive(&plan, &x, [&mut left, &mut right]);
        assert!(outcome.is_err(), "a failed window refuses the layer");
        let events = log.borrow();
        let aborts: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::Abort { card, slot } => Some((*card, *slot)),
                _ => None,
            })
            .collect();
        assert_eq!(
            aborts,
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            "both windows of both cards are settled before the error returns"
        );
    }

    #[test]
    fn failed_drain_does_not_return_unsettled_ranges_to_the_arena() {
        let planes = Planes::new();
        let (x, plan) = narrow(&[vec![1, 2], vec![3, 4]], &planes);
        let log = Rc::new(RefCell::new(Vec::new()));
        let [mut left, mut right] = [Stage::new(0, &log), Stage::new(1, &log)];
        left.fail_launch = true;
        left.fail_abort = true;
        assert!(drive(&plan, &x, [&mut left, &mut right]).is_err());
        assert!(!left.residents.is_empty(), "uncertain ranges stay reserved");
        assert!(
            right.residents.is_empty(),
            "settled peer ranges are released"
        );
        assert_eq!(
            log.borrow()
                .iter()
                .filter(|e| matches!(e, Event::Abort { .. }))
                .count(),
            4
        );
    }

    #[test]
    fn a_card_with_no_room_refuses_the_layer_before_any_window_runs() {
        let planes = Planes::new();
        let (x, plan) = narrow(&[vec![1, 2], vec![3, 4]], &planes);
        let log = Rc::new(RefCell::new(Vec::new()));
        let [mut left, mut right] = [Stage::new(0, &log), Stage::new(1, &log)];
        // Card 0 refuses the first key it is asked for, whichever that is.
        left.refuse = plan.cards[0].windows[0].keys.first().map(|key| key.expert);
        let outcome = drive(&plan, &x, [&mut left, &mut right]);
        assert!(outcome.is_err(), "no room on one card refuses the layer");
        assert!(
            !log.borrow()
                .iter()
                .any(|event| matches!(event, Event::Launch { .. })),
            "no window of the refused layer is launched"
        );
    }
}
