//! Per-card, byte-bounded LRU for packed FFN experts.
//!
//! Cache keys distinguish layers and reserve one expert ID for the shared
//! expert. Routed experts use ID parity; shared experts use layer parity. A
//! miss can populate the next request; by default the caller computes that row
//! on the CPU, and `DAFLASH_EXPERT_MISS=device` has the card that admitted it
//! compute the row once instead. A failed device is retired without
//! invalidating the other card.
//!
//! Grouped prefill normally settles a wave when a cold rank no longer fits and
//! answers that rank with the scalar pageable projection. Opt-in
//! `DAFLASH_PREFILL_BATCH_PRESSURE=1` releases the exact LRU victim before the
//! wave reservation instead, but only where the fit is provable and no pending
//! slot names the victim; the scalar path stays the answer everywhere else.

use super::q5_plane::{BatchRequest, ExpertInput, FfnDevice, FfnExpert, FfnMemory, GatePlan};
#[cfg(test)]
use crate::kernels::dot_row;
use crate::manifest::DType;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Layer 0's FFN geometry: the operand is 2,560 wide, the activated row 640,
/// and the router selects at most ten routed experts.
const WIDTH: usize = 2_560;
#[cfg(test)]
const HIDDEN: usize = 640;
#[cfg(test)]
const ROUTED_MAX: usize = 10;
/// The routed planes layer 0 stores: an IQ3_XXS gate and up over 2,560 inputs
/// and 640 rows, and the Q5_0 down over 640 inputs and 2,560 rows.
#[cfg(test)]
const ROUTED_GATE_UP: DType = DType::IQ3XXS;
#[cfg(test)]
const ROUTED_DOWN: DType = DType::Q5_0;
/// The shared expert beside them: a Q6_K gate and up of the same shape, a
/// Q8_0 down, and one F32 router row over the operand.
#[cfg(test)]
const SHARED_GATE_UP: DType = DType::Q6K;
#[cfg(test)]
const SHARED_DOWN: DType = DType::Q8_0;
#[cfg(test)]
const SHARED_ROUTER: DType = DType::F32;
/// Physical slots: the routed expert's id parity picks one, and nothing moves
/// an expert to the other.
const SLOTS: usize = 2;
/// Routed expert count; the next ID denotes the shared expert.
pub(super) const EXPERTS: usize = 512;

/// The session-stable key of one expert of one layer: the resident cache and
/// the batch entries both address a key this way.
pub(super) fn expert_key(layer: usize, expert: usize) -> usize {
    layer * (EXPERTS + 1) + expert
}

/// One routed contribution the caller already selected: a stable layer-0
/// expert id, its router weight, and the immutable planes that id is bound to
/// for this cache's lifetime.
#[cfg(test)]
pub(super) struct Route<'a> {
    pub(super) id: usize,
    pub(super) weight: f32,
    pub(super) expert: FfnExpert<'a>,
}

#[cfg(test)]
impl Route<'_> {
    /// The planes this id is bound to, rebuilt from the borrow: one expert is
    /// three borrowed spans, so a caller's shared reference is enough to hand
    /// them to the device or the portable loop.
    fn planes(&self) -> FfnExpert<'_> {
        FfnExpert {
            gate: self.expert.gate,
            up: self.expert.up,
            down: self.expert.down,
        }
    }
}

/// Where a rank this cache does not have resident is computed.
///
/// `Cpu` is the default: admission only prepares a later hit and the caller
/// answers the miss on the portable loop. `Device` has the card that just
/// admitted the triple compute that same row once, so one cold request pays the
/// upload and a device projection instead of the host arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Miss {
    Cpu,
    Device,
}

impl Miss {
    /// Reads `DAFLASH_EXPERT_MISS`: unset or `cpu` keeps the portable miss, and
    /// `device` admits and projects. Anything else is an error rather than a
    /// silent default, so a misspelt ablation cannot silently measure the other
    /// path.
    pub(super) fn env() -> Result<Self, String> {
        match std::env::var("DAFLASH_EXPERT_MISS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("") | Ok("cpu") => Ok(Self::Cpu),
            Ok("device") => Ok(Self::Device),
            Ok(other) => Err(format!(
                "DAFLASH_EXPERT_MISS is {other:?}, not cpu or device"
            )),
            Err(std::env::VarError::NotUnicode(value)) => {
                Err(format!("DAFLASH_EXPERT_MISS is {value:?}, not UTF-8"))
            }
        }
    }

    /// The value `DAFLASH_EXPERT_MISS` spells this mode with, so a receipt names
    /// the ablation it measured.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Device => "device",
        }
    }
}

/// What one physical slot has done since `new`.
///
/// `hits` counts only ranks whose down row came from a resident triple on this
/// slot, and `requests` counts every rank placed here, so `hits + misses`
/// always equals `requests`. `unavailable` counts the ranks this slot had no
/// live device for, which are a subset of `misses`; `cold_gpu` counts the
/// misses whose row this slot computed after admitting the triple, also a
/// subset of `misses`; `evictions` counts the triples dropped to make room, and
/// `gpu_errors` the device steps that failed and removed the device. `memory`
/// is the last snapshot that device reported and survives its removal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CardStats {
    pub(super) requests: usize,
    pub(super) hits: usize,
    pub(super) misses: usize,
    pub(super) cold_gpu: usize,
    pub(super) evictions: usize,
    pub(super) gpu_errors: usize,
    pub(super) unavailable: usize,
    pub(super) memory: Option<FfnMemory>,
}

/// The routed triples one slot may hold: the caller's cap and the device's own
/// measured budget, whichever is smaller, divided by the device's exact charge
/// for one triple. Less than one triple is no room, and a zero charge — which
/// no device reports — keeps nothing rather than dividing by it.
fn fits(limit: usize, live: usize, charge: usize) -> bool {
    live.checked_add(charge).is_some_and(|total| total <= limit)
}

/// The preferred slot for a new expert or a combine: parity.
fn slot(id: usize) -> usize {
    id % SLOTS
}

/// Whether the pressure rule may release `victim` for a cold rank that does not
/// fit.
///
/// No wave may name the victim: a pending hit still reads that exact triple, and
/// a pending cold insert has only reserved its range, not uploaded it, so the
/// exact oldest is never released for a younger rank. Nothing else is pending —
/// a wave holds host-side reservations only, and every earlier wave settled
/// before planning resumed — so a window staging unrelated keys does not block
/// the release.
fn may_evict(waves: &[Wave<'_>; SLOTS], victim: usize) -> bool {
    !waves
        .iter()
        .any(|wave| wave.jobs.iter().any(|job| job.key == victim))
}

/// Keep an existing owner; otherwise exhaust spare capacity on both cards
/// before evicting anything. A closed preferred slot does not strand its IDs.
fn placement(
    preferred: usize,
    owner: Option<usize>,
    room: [bool; SLOTS],
    eligible: [bool; SLOTS],
) -> usize {
    let peer = 1 - preferred;
    owner.unwrap_or_else(|| {
        if room[preferred] {
            preferred
        } else if room[peer] || (!eligible[preferred] && eligible[peer]) {
            peer
        } else {
            preferred
        }
    })
}

fn valid_row(row: &[f32]) -> bool {
    row.len() == WIDTH && row.iter().all(|x| x.is_finite())
}

/// One plane's exact packed extent, from the dtype's own row geometry.
#[cfg(test)]
fn plane(dtype: DType, width: usize, rows: usize) -> usize {
    dtype
        .row_bytes(width as u64)
        .and_then(|stride| stride.checked_mul(rows))
        .expect("an L0 plane has an exact packed extent")
}

/// Checks one packed plane against the extent the dtype and shape require.
#[cfg(test)]
fn exact(what: &str, packed: &[u8], dtype: DType, width: usize, rows: usize) -> Result<(), String> {
    let bytes = plane(dtype, width, rows);
    if packed.len() == bytes {
        Ok(())
    } else {
        Err(format!(
            "{what} is {} of {bytes} packed bytes",
            packed.len()
        ))
    }
}

/// Every row of one packed plane dotted with `input`, in row order: the same
/// ordered f32 accumulation `src/cpu/moe.rs` performs through
/// `kernels::dot_row`.
#[cfg(test)]
fn rows(dtype: DType, packed: &[u8], count: usize, input: &[f32]) -> Result<Vec<f32>, String> {
    let stride = plane(dtype, input.len(), 1);
    packed
        .chunks_exact(stride)
        .take(count)
        .enumerate()
        .map(|(row, line)| {
            dot_row(dtype, line, input).map_err(|error| format!("row {row}: {error}"))
        })
        .collect()
}

/// Adds one contribution in the caller's order, as `src/cpu/moe.rs` does.
#[cfg(test)]
fn accumulate(output: &mut [f32], values: &[f32], weight: f32) {
    for (total, value) in output.iter_mut().zip(values) {
        *total += *value * weight;
    }
}

/// One routed expert on the portable loop: gate, up, SiLU·up and down.
///
/// This is the miss path and `cpu_layer0`'s only routed arithmetic, so both run
/// the same ordered accumulation as `src/cpu/moe.rs`.
#[cfg(test)]
fn cpu_rank(expert: &FfnExpert<'_>, x: &[f32]) -> Result<Vec<f32>, String> {
    let gate = rows(ROUTED_GATE_UP, expert.gate, HIDDEN, x)?;
    let mut up = rows(ROUTED_GATE_UP, expert.up, HIDDEN, x)?;
    for (value, gate) in up.iter_mut().zip(&gate) {
        *value *= silu(*gate);
    }
    rows(ROUTED_DOWN, expert.down, WIDTH, &up)
}

/// The shared expert's sigmoid scale and down row, both on the portable loop.
#[cfg(test)]
fn shared_contribution(
    x: &[f32],
    shared: &FfnExpert<'_>,
    router: &[u8],
) -> Result<(f32, Vec<f32>), String> {
    let gate = rows(SHARED_GATE_UP, shared.gate, HIDDEN, x)?;
    let mut up = rows(SHARED_GATE_UP, shared.up, HIDDEN, x)?;
    for (value, gate) in up.iter_mut().zip(&gate) {
        *value *= silu(*gate);
    }
    let down = rows(SHARED_DOWN, shared.down, WIDTH, &up)?;
    let logit = dot_row(SHARED_ROUTER, router, x).map_err(|error| error.to_string())?;
    Ok((sigmoid(logit), down))
}

/// `src/cpu/moe.rs`'s sigmoid, so a shared scale is the same bits.
#[cfg(test)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `src/cpu/moe.rs`'s SiLU, so an activated row is the same bits.
#[cfg(test)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Refuses a request before any card state changes: the operand, the rank
/// count, every id, every weight and every packed plane it names.
#[cfg(test)]
fn validate(
    x: &[f32],
    routed: &[Route<'_>],
    shared: &FfnExpert<'_>,
    router: &[u8],
) -> Result<(), String> {
    if x.len() != WIDTH {
        return Err(format!("operand is {} of {WIDTH} values", x.len()));
    }
    if !(1..=ROUTED_MAX).contains(&routed.len()) {
        return Err(format!(
            "{} routed ranks, not 1..={ROUTED_MAX}",
            routed.len()
        ));
    }
    for (rank, route) in routed.iter().enumerate() {
        if route.id >= EXPERTS {
            return Err(format!(
                "rank {rank} names expert {} of {EXPERTS}",
                route.id
            ));
        }
        if !route.weight.is_finite() {
            return Err(format!("rank {rank} weight {} is not finite", route.weight));
        }
        if routed[..rank].iter().any(|other| other.id == route.id) {
            return Err(format!("rank {rank} repeats expert {}", route.id));
        }
        for (what, packed) in [("gate", route.expert.gate), ("up", route.expert.up)] {
            exact(
                &format!("rank {rank} {what}"),
                packed,
                ROUTED_GATE_UP,
                WIDTH,
                HIDDEN,
            )?;
        }
        exact(
            &format!("rank {rank} down"),
            route.expert.down,
            ROUTED_DOWN,
            HIDDEN,
            WIDTH,
        )?;
    }
    for (what, packed) in [("gate", shared.gate), ("up", shared.up)] {
        exact(
            &format!("shared {what}"),
            packed,
            SHARED_GATE_UP,
            WIDTH,
            HIDDEN,
        )?;
    }
    exact("shared down", shared.down, SHARED_DOWN, HIDDEN, WIDTH)?;
    exact("shared router", router, SHARED_ROUTER, WIDTH, 1)
}

/// The whole layer-0 FFN row on the portable loop, with no device and no cache.
///
/// Every routed rank is dotted in rank order and weighted, then the shared
/// expert's gated contribution is added. This is the same accumulation a card's
/// misses run, so a fixture can compare resident hits with it without a second
/// arithmetic path.
#[cfg(test)]
pub(super) fn cpu_layer0(
    x: &[f32],
    routed: &[Route<'_>],
    shared: FfnExpert<'_>,
    router: &[u8],
) -> Result<Vec<f32>, String> {
    validate(x, routed, &shared, router)?;
    let mut output = vec![0.0f32; WIDTH];
    for route in routed {
        let down = cpu_rank(&route.planes(), x)?;
        accumulate(&mut output, &down, route.weight);
    }
    let (scale, down) = shared_contribution(x, &shared, router)?;
    accumulate(&mut output, &down, scale);
    Ok(output)
}

/// The LRU index of one slot's resident routed triples.
///
/// It owns no device state — every mutation here is the caller's decision — so
/// the placement and eviction rules are checkable without a card. `tick` is a
/// monotonic stamp per slot: a hit refreshes the stamp of the id it found, the
/// smallest stamp is the next eviction candidate, and stamps are unique, so the
/// choice is deterministic.
#[derive(Default)]
struct Resident {
    tick: u64,
    /// Last use by stable expert key. Only eviction scans the stamps.
    entries: HashMap<usize, u64>,
}

impl Resident {
    fn contains(&self, id: usize) -> bool {
        self.entries.contains_key(&id)
    }

    /// Marks `id` as just used, and reports whether it was resident at all.
    fn touch(&mut self, id: usize) -> bool {
        let Some(stamp) = self.entries.get_mut(&id) else {
            return false;
        };
        self.tick += 1;
        *stamp = self.tick;
        true
    }

    /// The least recently used resident id, or `None` when nothing is resident.
    fn victim(&self) -> Option<usize> {
        self.entries
            .iter()
            .min_by_key(|&(_, &used)| used)
            .map(|(&id, _)| id)
    }

    /// Records a successfully admitted key with the newest stamp.
    fn admit(&mut self, id: usize) {
        self.tick += 1;
        self.entries.insert(id, self.tick);
    }

    /// Forgets `id` after its device dropped the triple; not resident is an error.
    fn remove(&mut self, id: usize) -> Result<(), ()> {
        self.entries.remove(&id).map(|_| ()).ok_or(())
    }

    /// Forgets every triple, for a device that no longer holds any.
    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Settled long-prefill weights ordered by original tokenwise last use,
/// regardless of the layer/window order in which the device produced them.
struct PromptSeed {
    limit: usize,
    bytes: usize,
    keys: BTreeMap<(usize, usize, usize), (usize, usize)>,
    evictions: usize,
}

impl PromptSeed {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            bytes: 0,
            keys: BTreeMap::new(),
            evictions: 0,
        }
    }

    fn keep(&mut self, use_at: (usize, usize, usize), id: usize, bytes: usize) {
        assert!(self.keys.insert(use_at, (id, bytes)).is_none());
        self.bytes += bytes;
    }

    fn pop_oldest(&mut self) -> Option<usize> {
        let (_, (id, bytes)) = self.keys.pop_first()?;
        self.bytes -= bytes;
        self.evictions += 1;
        Some(id)
    }

    fn publish(self, resident: &mut Resident) {
        for (id, _) in self.keys.into_values() {
            resident.admit(id);
        }
    }
}

/// The opt-in pressure counters, prefill only: cold ranks an exact victim
/// release kept in the grouped wave, and cold ranks that still settled into the
/// scalar pageable projection because the victim or the fit did not allow it.
#[derive(Default)]
struct Pressure {
    grouped: usize,
    scalar: usize,
}

/// One physical slot: the device it still owns, the LRU index of what that
/// device holds, and the counters `stats` reports.
struct Card {
    device: Option<FfnDevice>,
    limit: usize,
    resident: Resident,
    /// Reservations are not decode hits until their whole window is read back.
    pending_long: HashSet<usize>,
    seed: Option<PromptSeed>,
    requests: usize,
    hits: usize,
    misses: usize,
    cold_gpu: usize,
    evictions: usize,
    gpu_errors: usize,
    unavailable: usize,
    memory: Option<FfnMemory>,
}

impl Card {
    /// Closes this slot's device once and keeps its counters and last snapshot.
    ///
    /// The device is closed because a step after staging failed and its context
    /// cannot be reused; the other slot is untouched, and the diagnostic is
    /// printed rather than returned because the failing request still falls
    /// back to the portable loop.
    fn retire(&mut self, slot: usize, reason: String) {
        if self.device.as_ref().is_some_and(FfnDevice::decode_mmvq) {
            // The opt-in scalar eval has no fallible per-rank publication
            // boundary. Never convert an indeterminate wave to CPU replay.
            eprintln!("gpu_expert_mmvq card={slot} fail_stop={reason}");
            std::process::exit(1);
        }
        self.resident.clear();
        self.pending_long.clear();
        self.seed = None;
        let Some(device) = self.device.take() else {
            return;
        };
        self.memory = Some(device.memory());
        match device.close() {
            Ok(()) => eprintln!("card {slot} removed: {reason}"),
            Err(error) => eprintln!("card {slot} removed: {reason}; close: {error}"),
        }
    }
}

pub(super) struct RankRequest<'a> {
    pub(super) expert: usize,
    pub(super) gate_up: DType,
    pub(super) down: DType,
    pub(super) planes: FfnExpert<'a>,
    pub(super) input: ExpertInput<'a>,
}

#[derive(Default)]
struct Wave<'a> {
    slots: Vec<usize>,
    jobs: Vec<BatchRequest<'a>>,
    staged_bytes: usize,
}

impl Wave<'_> {
    // Stable within each expert: the first rank, if cold, supplies its only
    // packed triple. Logical LRU decisions were already made in input order.
    fn group(&mut self) {
        let slots = std::mem::take(&mut self.slots);
        let jobs = std::mem::take(&mut self.jobs);
        let mut paired: Vec<_> = slots.into_iter().zip(jobs).collect();
        paired.sort_by_key(|(_, job)| job.key);
        (self.slots, self.jobs) = paired.into_iter().unzip();
    }
}

/// The caller's two physical slots and the routed-expert cache each one holds.
pub(super) struct Residency {
    cards: [Card; SLOTS],
    /// One switch for the session: where every slot answers a miss.
    miss: Miss,
    spill: bool,
    /// Opt-in `DAFLASH_PREFILL_BATCH_PRESSURE` accounting; `None` is the
    /// unchanged route, which never releases a victim for a pending wave.
    pressure: Option<Pressure>,
    long_decode_batch: Option<bool>,
}

impl Residency {
    /// The stand-alone residency fixtures have no configured graph owner.
    #[cfg(test)]
    pub(super) fn new(cards: [Option<FfnDevice>; SLOTS], cap: Option<usize>, miss: Miss) -> Self {
        // Literal, not `hybrid_options::PREFILL_PRESSURE_ENV`: the stand-alone
        // `q5_down` test target compiles this module without `hybrid_options`.
        let pressure =
            std::env::var_os("DAFLASH_PREFILL_BATCH_PRESSURE").is_some_and(|value| value == "1");
        Self::with_prefill_pressure(cards, cap, miss, pressure)
    }

    /// Takes cards in slot order and the caller's resolved prefill policy.
    /// An optional test cap tightens each byte budget.
    pub(super) fn with_prefill_pressure(
        cards: [Option<FfnDevice>; SLOTS],
        cap: Option<usize>,
        miss: Miss,
        pressure: bool,
    ) -> Self {
        let cards = cards.map(|device| {
            let memory = device.as_ref().map(FfnDevice::memory);
            let limit = memory.map_or(0, |m| m.budget.min(cap.unwrap_or(usize::MAX)));
            Card {
                device,
                limit,
                resident: Resident::default(),
                pending_long: HashSet::new(),
                seed: None,
                requests: 0,
                hits: 0,
                misses: 0,
                cold_gpu: 0,
                evictions: 0,
                gpu_errors: 0,
                unavailable: 0,
                memory,
            }
        });
        Self {
            cards,
            miss,
            spill: false,
            pressure: pressure.then(Pressure::default),
            long_decode_batch: None,
        }
    }

    pub(super) fn with_capacity_placement(mut self) -> Self {
        self.spill = true;
        self
    }

    /// Runs one layer-0 FFN row over the caller's routed experts.
    ///
    /// The operand, every id and weight and every packed plane are checked
    /// before any card state changes, so a refused request leaves both slots as
    /// they were; every valid one returns the 2,560-value row, whether each rank
    /// came from a resident triple or the portable loop.
    #[cfg(test)]
    pub(super) fn run(
        &mut self,
        x: &[f32],
        routed: &[Route<'_>],
        shared: FfnExpert<'_>,
        router: &[u8],
    ) -> Result<Vec<f32>, String> {
        validate(x, routed, &shared, router)?;
        let mut output = vec![0.0f32; WIDTH];
        for route in routed {
            let down = self.rank(route, x)?;
            accumulate(&mut output, &down, route.weight);
        }
        let (scale, down) = shared_contribution(x, &shared, router)?;
        accumulate(&mut output, &down, scale);
        Ok(output)
    }

    #[cfg(test)]
    fn rank(&mut self, route: &Route<'_>, x: &[f32]) -> Result<Vec<f32>, String> {
        let planes = route.planes();
        match self.project(
            0,
            route.id,
            ROUTED_GATE_UP,
            ROUTED_DOWN,
            planes,
            ExpertInput::Raw(x),
            None,
        ) {
            Some(row) => Ok(row),
            None => cpu_rank(&planes, x),
        }
    }

    /// Returns one raw, unweighted expert row, at the caller's rank position.
    ///
    /// A hit is a resident triple's down row. A miss always admits, which
    /// prepares a later hit; under `Miss::Cpu` it then lets the caller compute
    /// the current row, and under `Miss::Device` the card that admitted the
    /// triple returns that row once, counted in `cold_gpu`. A device step that
    /// fails is retired and the call returns `None`, so the caller falls back to
    /// the CPU row: cold arithmetic shares the hit path's recovery.
    pub(super) fn project(
        &mut self,
        layer: usize,
        expert: usize,
        gate_up: DType,
        down: DType,
        planes: FfnExpert<'_>,
        input: ExpertInput<'_>,
        raw: Option<&[f32]>,
    ) -> Option<Vec<f32>> {
        let preferred = slot(if expert == EXPERTS { layer } else { expert });
        let key = expert_key(layer, expert);
        let charge = FfnDevice::expert_bytes(gate_up, down).ok()?;
        let index = self.select(preferred, key, &planes, charge);
        self.project_slot(index, key, gate_up, down, planes, input, raw, charge)
    }

    fn select(&self, preferred: usize, key: usize, planes: &FfnExpert<'_>, charge: usize) -> usize {
        if self.spill && !self.cards[preferred].resident.contains(key) {
            let peer = 1 - preferred;
            let owner = self.cards[peer].resident.contains(key).then_some(peer);
            let room = self.cards.each_ref().map(|card| {
                card.device.as_ref().is_some_and(|d| {
                    fits(card.limit, d.memory().live, charge)
                        && d.has_admission_space(planes, false)
                })
            });
            let eligible = self.cards.each_ref().map(|card| {
                card.device.as_ref().is_some_and(|d| {
                    fits(card.limit, 0, charge) && d.has_admission_space(planes, true)
                })
            });
            placement(preferred, owner, room, eligible)
        } else {
            preferred
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_slot(
        &mut self,
        index: usize,
        key: usize,
        gate_up: DType,
        down: DType,
        planes: FfnExpert<'_>,
        input: ExpertInput<'_>,
        raw: Option<&[f32]>,
        charge: usize,
    ) -> Option<Vec<f32>> {
        let miss = self.miss;
        let card = &mut self.cards[index];
        card.requests += 1;
        let Some(device) = card.device.as_mut() else {
            card.misses += 1;
            card.unavailable += 1;
            return None;
        };
        let project = |device: &mut FfnDevice| {
            if device.decode_mmvq() {
                device.project_mmvq_one(key, input, raw.ok_or("missing MMVQ scalar operand")?)
            } else {
                device.project_input(key, input)
            }
        };
        if card.resident.touch(key) {
            match project(device) {
                Ok(row) if valid_row(&row) => {
                    card.hits += 1;
                    return Some(row);
                }
                outcome => {
                    card.gpu_errors += 1;
                    card.misses += 1;
                    let error = outcome.err().unwrap_or_else(|| "invalid GPU row".into());
                    card.retire(index, format!("resident expert {key}: {error}"));
                    return None;
                }
            }
        }
        card.misses += 1;
        if !fits(card.limit, 0, charge) || !device.has_admission_space(&planes, true) {
            return None;
        }
        loop {
            if fits(card.limit, device.memory().live, charge)
                && device.has_admission_space(&planes, false)
            {
                match device.admit_expert(key, gate_up, down, planes, None) {
                    Ok(true) => {
                        card.resident.admit(key);
                        card.memory = Some(device.memory());
                        if miss == Miss::Cpu {
                            return None;
                        }
                        match project(device) {
                            Ok(row) if valid_row(&row) => {
                                card.cold_gpu += 1;
                                return Some(row);
                            }
                            outcome => {
                                card.gpu_errors += 1;
                                let error =
                                    outcome.err().unwrap_or_else(|| "invalid GPU row".into());
                                card.retire(index, format!("cold expert {key}: {error}"));
                                return None;
                            }
                        }
                    }
                    // The Driver's physical free-memory gate is stricter than
                    // the sum of packed plane lengths. Evict and try again.
                    Ok(false) => card.memory = Some(device.memory()),
                    Err(error) => {
                        card.gpu_errors += 1;
                        card.memory = Some(device.memory());
                        if device.usable() {
                            eprintln!(
                                "gpu_experts card={index} cannot admit expert {key}: {error}"
                            );
                        } else {
                            card.retire(index, format!("admit expert {key}: {error}"));
                        }
                        return None;
                    }
                }
            }
            let victim = card.resident.victim()?;
            if let Err(error) = device.evict_expert(victim) {
                card.gpu_errors += 1;
                card.retire(index, format!("evict expert {victim}: {error}"));
                return None;
            }
            card.evictions += 1;
            card.resident
                .remove(victim)
                .expect("the victim was resident");
            card.memory = Some(device.memory());
        }
    }

    /// Batch disjoint cache ranges in route order. A pending hit or cold
    /// admission is not externally visible before its card's wave completes.
    pub(super) fn project_many<'a>(
        &mut self,
        layer: usize,
        raw: &[f32],
        ranks: impl ExactSizeIterator<Item = Option<RankRequest<'a>>>,
    ) -> Vec<Option<Vec<f32>>> {
        if self.miss != Miss::Device
            || ranks.len() > FfnDevice::BATCH_RANKS
            || !self
                .cards
                .iter()
                .any(|c| c.device.as_ref().is_some_and(FfnDevice::batch_enabled))
        {
            return ranks
                .map(|rank| {
                    let RankRequest {
                        expert,
                        gate_up,
                        down,
                        planes,
                        input,
                    } = rank?;
                    self.project(layer, expert, gate_up, down, planes, input, Some(raw))
                })
                .collect();
        }
        let candidate = self
            .cards
            .iter()
            .any(|card| card.device.as_ref().is_some_and(FfnDevice::decode_mmvq));
        let rows = self.project_waves(layer, ranks, false, Some(raw));
        if candidate && rows.iter().any(Option::is_none) {
            eprintln!("gpu_expert_mmvq layer={layer} fail_stop=incomplete decode ranks");
            std::process::exit(1);
        }
        rows
    }

    /// The opt-in long prefill's window, but only when every physical slot is
    /// open and has opened its pair of windows: a single card refuses the layer.
    pub(super) fn long_prefill_limits(&self) -> Option<(usize, usize)> {
        let mut limits = None;
        for card in &self.cards {
            limits = Some(card.device.as_ref()?.long_prefill_limits()?);
        }
        limits
    }

    pub(super) fn prefill_enabled(&self) -> bool {
        self.miss == Miss::Device
            && self.cards.iter().any(|card| {
                card.device
                    .as_ref()
                    .and_then(FfnDevice::prefill_limits)
                    .is_some()
            })
    }

    pub(super) fn project_prefill<'a>(
        &mut self,
        layer: usize,
        ranks: impl ExactSizeIterator<Item = Option<RankRequest<'a>>>,
    ) -> Vec<Option<Vec<f32>>> {
        self.project_waves(layer, ranks, true, None)
    }

    /// Promotes every open card from grouped prefill to tokenwise decode.
    ///
    /// The prompt boundary has settled each card's waves, so the grouped pinned
    /// and device workspace is released with its streams and events and the card
    /// takes the stock decode workspace. Resident keys, the arena and every
    /// counter stay as they were. A card that cannot switch is retired the way a
    /// failed step is, and the other card keeps serving; the retired card's slots
    /// fall back to the portable loop.
    pub(super) fn promote_experts(&mut self) {
        for (index, card) in self.cards.iter_mut().enumerate() {
            let Some(device) = card.device.as_mut() else {
                continue;
            };
            match device.promote_experts() {
                Ok(Some(promoted)) => println!(
                    "gpu_expert_promote card={index} released_pinned_bytes={} released_device_bytes={} kept_pinned_bytes={} kept_device_bytes={}",
                    promoted.released_pinned,
                    promoted.released_device,
                    promoted.kept_pinned,
                    promoted.kept_device
                ),
                Ok(None) => {}
                Err(error) => card.retire(index, format!("promote experts: {error}")),
            }
        }
    }

    /// Keep room for two unsettled windows in the one arena. The cap is
    /// conservative (the staging bound includes per-plane alignment).
    pub(super) fn enable_long_decode(&mut self, batch: bool) -> Result<(), String> {
        let (_, bytes) = self
            .long_prefill_limits()
            .ok_or("long expert pair is not open")?;
        if self.long_decode_batch.is_some()
            || self.cards.iter().any(|card| {
                !card.pending_long.is_empty()
                    || !card.resident.entries.is_empty()
                    || card.requests != 0
            })
        {
            return Err("long decode retention requires a fresh pair".into());
        }
        for card in &mut self.cards {
            let arena = card
                .device
                .as_ref()
                .expect("open long pair")
                .memory()
                .budget;
            card.seed = Some(PromptSeed::new(
                card.limit.min(arena.saturating_sub(2 * bytes)),
            ));
        }
        self.long_decode_batch = Some(batch);
        Ok(())
    }

    /// Called by consuming prompt admission. On error the caller retires the
    /// whole session; no half-promoted pair or partially seeded cache escapes.
    pub(super) fn promote_long(&mut self) -> Result<(), String> {
        let batch = self
            .long_decode_batch
            .ok_or("long decode retention is not open")?;
        if self.cards.iter().any(|card| !card.pending_long.is_empty()) {
            return Err("long expert reservations are not settled".into());
        }
        if self.long_prefill_limits().is_none() {
            return Err("long expert pair is not open".into());
        }
        let [left, right] = &mut self.cards;
        let promote = |card: &mut Card, index| {
            card.device
                .as_mut()
                .expect("open long pair")
                .promote_long(batch)
                .map_err(|err| format!("card {index}: {err}"))
        };
        let footprints = [promote(left, 0)?, promote(right, 1)?];
        for (index, (card, promoted)) in self.cards.iter_mut().zip(footprints).enumerate() {
            let seed = card.seed.take().expect("configured long decode seed");
            let stats = card.device.as_ref().expect("promoted device").memory();
            println!(
                "gpu_expert_long_promote card={index} seed_keys={} seed_bytes={} seed_cap={} seed_evictions={} arena_bytes={} released_pinned_bytes={} released_device_bytes={} kept_pinned_bytes={} kept_device_bytes={}",
                seed.keys.len(),
                stats.live,
                seed.limit,
                seed.evictions,
                card.limit,
                promoted.released_pinned,
                promoted.released_device,
                promoted.kept_pinned,
                promoted.kept_device,
            );
            seed.publish(&mut card.resident);
            card.memory = Some(stats);
        }
        self.long_decode_batch = None;
        Ok(())
    }

    fn project_waves<'a>(
        &mut self,
        layer: usize,
        ranks: impl ExactSizeIterator<Item = Option<RankRequest<'a>>>,
        prefill: bool,
        raw: Option<&[f32]>,
    ) -> Vec<Option<Vec<f32>>> {
        let mut rows = vec![None; ranks.len()];
        let mut waves = [Wave::default(), Wave::default()];
        for (out, rank) in ranks.enumerate() {
            let Some(RankRequest {
                expert,
                gate_up,
                down,
                planes,
                input,
            }) = rank
            else {
                continue;
            };
            let Ok(charge) = FfnDevice::expert_bytes(gate_up, down) else {
                continue;
            };
            let key = expert_key(layer, expert);
            let preferred = slot(if expert == EXPERTS { layer } else { expert });
            // The release is the only mutation, and this rank leaves the loop as
            // soon as it succeeds, so one rank releases at most one victim.
            let mut released = false;
            let mut settled_cold = false;
            let route = loop {
                let index = self.select(preferred, key, &planes, charge);
                let limit = self.cards[index].limit;
                let cold = !self.cards[index].resident.contains(key);
                // Each of the three arena planes can require alignment padding.
                let staging = if cold { charge + 3 * 255 } else { 0 };
                // Actual cache pressure must settle before serial eviction.
                let can_queue = self.cards[index].device.as_ref().is_some_and(|device| {
                    device.batch_enabled()
                        && (!cold
                            || (fits(limit, device.memory().live, charge)
                                && device.has_admission_space(&planes, false)))
                });
                // The window this rank would join, once settled: it must still
                // hold this admission beside what it stages now, which a
                // pressure release also has to prove before it changes anything.
                // A card without batching has no window, so a release can never
                // turn a non-batched card into a grouped one.
                let window = prefill
                    && self.cards[index].device.as_ref().is_some_and(|device| {
                        device.batch_enabled()
                            && device
                                .prefill_limits()
                                .is_some_and(|(rank_cap, weights_cap)| {
                                    let wave = &waves[index];
                                    wave.jobs.len() < rank_cap
                                        && wave.staged_bytes.saturating_add(staging) <= weights_cap
                                })
                    });
                if !can_queue {
                    // Opt-in pressure: the exact LRU victim may be released here,
                    // before this rank's wave reservation, so the rank stays
                    // grouped. Every gate is read-only and exact, so a pending
                    // key, a closed window, a nonfit or a fragmented arena leaves
                    // the old path. The released card stays the chosen one: spill
                    // placement does not get a second choice for this rank.
                    if window
                        && cold
                        && self.pressure.is_some()
                        && self.release_victim(index, &planes, charge, &waves)
                    {
                        released = true;
                    } else {
                        settled_cold = prefill && cold;
                        break None;
                    }
                }
                let wave = &waves[index];
                if !prefill {
                    break (!wave.jobs.iter().any(|job| job.key == key))
                        .then_some((index, cold, staging));
                }
                let Some((rank_cap, weights_cap)) = self.cards[index]
                    .device
                    .as_ref()
                    .and_then(FfnDevice::prefill_limits)
                else {
                    break None;
                };
                if wave.jobs.len() < rank_cap
                    && wave.staged_bytes.saturating_add(staging) <= weights_cap
                {
                    break Some((index, cold, staging));
                }
                // A full staging window is not a cache miss. Settle it and
                // retry this same chronological rank. On retry all waves
                // are empty, so a rank too large for the cap cannot spin.
                if wave.jobs.is_empty() {
                    settled_cold = prefill && cold;
                    break None;
                }
                self.flush_waves(&mut waves, &mut rows, prefill, raw);
            };
            let Some((index, cold, staging)) = route else {
                self.flush_waves(&mut waves, &mut rows, prefill, raw);
                if let Some(pressure) = self.pressure.as_mut() {
                    pressure.scalar += usize::from(settled_cold);
                }
                rows[out] = self.project(layer, expert, gate_up, down, planes, input, raw);
                continue;
            };
            let card = &mut self.cards[index];
            card.requests += 1;
            if cold {
                card.misses += 1;
                let device = card.device.as_mut().expect("batch route has a device");
                match device.reserve_batch_expert(key, gate_up, down, planes) {
                    Ok(true) => card.resident.admit(key),
                    Ok(false) => continue,
                    Err(error) => {
                        card.gpu_errors += 1;
                        card.retire(index, error);
                        continue;
                    }
                }
            } else {
                card.resident.touch(key);
            }
            waves[index].staged_bytes += staging;
            waves[index].slots.push(out);
            waves[index].jobs.push(BatchRequest {
                key,
                input,
                cold: cold.then_some(planes),
            });
            if released && let Some(pressure) = self.pressure.as_mut() {
                pressure.grouped += 1;
            }
        }
        self.flush_waves(&mut waves, &mut rows, prefill, raw);
        rows
    }

    /// Releases the exact LRU victim so a cold rank that does not fit can join
    /// the grouped wave, and reports whether it did.
    ///
    /// Nothing changes until every gate has passed: the exact oldest resident
    /// key must be pending in no wave, and the budget with one contiguous
    /// aligned arena run must fit after that triple is gone. A failure retires
    /// the card, as serial eviction does, and leaves the rank to the old path.
    fn release_victim(
        &mut self,
        index: usize,
        planes: &FfnExpert<'_>,
        charge: usize,
        waves: &[Wave<'_>; SLOTS],
    ) -> bool {
        let card = &self.cards[index];
        let Some(victim) = card.resident.victim() else {
            return false;
        };
        if !may_evict(waves, victim)
            || !card
                .device
                .as_ref()
                .is_some_and(|device| device.fits_after_release(card.limit, charge, planes, victim))
        {
            return false;
        }
        let card = &mut self.cards[index];
        let device = card
            .device
            .as_mut()
            .expect("the fit was proven on a device");
        if let Err(error) = device.evict_expert(victim) {
            card.gpu_errors += 1;
            card.retire(index, format!("evict expert {victim}: {error}"));
            return false;
        }
        card.evictions += 1;
        card.resident
            .remove(victim)
            .expect("the victim was resident");
        card.memory = Some(device.memory());
        true
    }

    fn flush_waves(
        &mut self,
        waves: &mut [Wave<'_>; SLOTS],
        rows: &mut [Option<Vec<f32>>],
        prefill: bool,
        raw: Option<&[f32]>,
    ) {
        if prefill {
            for wave in waves.iter_mut() {
                wave.group();
            }
        }
        // Launch both sets of hits before staging either card. Once their
        // cold buffers are filled, submit the DMA bursts back to back instead
        // of putting card 1's host staging after card 0's first copy.
        let mut failed: [Option<String>; SLOTS] = [None, None];
        let mut plans: [Option<GatePlan<'_>>; SLOTS] = [None, None];
        for (index, wave) in waves.iter().enumerate().filter(|(_, w)| !w.jobs.is_empty()) {
            let result = self.cards[index]
                .device
                .as_mut()
                .ok_or_else(|| "expert card retired before wave".to_owned())
                .and_then(|device| device.begin_batch_gate(&wave.jobs, raw));
            match result {
                Ok(plan) => plans[index] = Some(plan),
                Err(error) => failed[index] = Some(error),
            }
        }
        let [p0, p1] = plans;
        let mut early_down = [false; SLOTS];
        let [c0, c1] = &mut self.cards;
        if let (Some(plan0), Some(plan1)) = (&p0, &p1) {
            let decode = |i: usize| (!prefill).then_some(waves[i].jobs.as_slice());
            let left = c0.device.as_mut().unwrap().pack_pipe(plan0, decode(0));
            let right = c1.device.as_mut().unwrap().pack_pipe(plan1, decode(1));
            match (left, right) {
                (Ok((jobs0, mut copy0)), Ok((jobs1, mut copy1))) => {
                    let mut jobs: Vec<_> = jobs0
                        .into_iter()
                        .map(|j| (0, j))
                        .chain(jobs1.into_iter().map(|j| (1, j)))
                        .collect();
                    if !prefill {
                        jobs.sort_by_key(|(_, job)| job.is_down());
                    }
                    let mut failed0 = [copy0.close_if_ready().err(), copy1.close_if_ready().err()];
                    let count = jobs.len();
                    if count == 1 {
                        let (i, job) = jobs.into_iter().next().unwrap();
                        if failed0[i].is_none() {
                            failed0[i] = [&mut copy0, &mut copy1][i].push(job.pack()).err();
                        }
                    } else if count > 1 {
                        failed0 = std::thread::scope(|scope| {
                            let (ready, done) = std::sync::mpsc::channel();
                            let workers = count.min(5);
                            let mut work: [_; 5] = std::array::from_fn(|_| Vec::new());
                            for (j, job) in jobs.into_iter().enumerate() {
                                work[j % workers].push(job);
                            }
                            let helpers: Vec<_> = work
                                .into_iter()
                                .filter(|jobs| !jobs.is_empty())
                                .map(|jobs| {
                                    let ready = ready.clone();
                                    scope.spawn(move || {
                                        for (i, job) in jobs {
                                            if ready.send((i, job.pack())).is_err() {
                                                break;
                                            }
                                        }
                                    })
                                })
                                .collect();
                            drop(ready);
                            let mut failed = failed0;
                            let lanes = [&mut copy0, &mut copy1];
                            for (i, item) in done {
                                if failed[i].is_none() {
                                    failed[i] = lanes[i].push(item).err();
                                }
                                let peer = 1 - i;
                                if failed[peer].is_none() {
                                    failed[peer] = lanes[peer].maybe_submit_down().err();
                                }
                            }
                            for helper in helpers {
                                if helper.join().is_err() {
                                    failed = std::array::from_fn(|_| {
                                        Some("expert host pack panicked".into())
                                    });
                                }
                            }
                            failed
                        });
                    }
                    for (index, lane) in [copy0, copy1].into_iter().enumerate() {
                        if failed0[index].is_none() && !lane.complete() {
                            failed0[index] = Some("expert pack pieces incomplete".into());
                        }
                        early_down[index] = lane.early_down();
                    }
                    failed = failed0;
                }
                (a, b) => {
                    failed[0] = Some(a.err().unwrap_or_else(|| "peer pipe setup failed".into()));
                    failed[1] = Some(b.err().unwrap_or_else(|| "peer pipe setup failed".into()));
                }
            }
        } else {
            for (i, (card, plan)) in [c0, c1].into_iter().zip([p0, p1]).enumerate() {
                if let Some(plan) = plan {
                    let device = card.device.as_mut().unwrap();
                    failed[i] = device
                        .pack_batch_gate(&plan)
                        .and_then(|()| device.submit_batch_gate(plan))
                        .err();
                }
            }
        }
        for (index, wave) in waves.iter().enumerate().filter(|(_, w)| !w.jobs.is_empty()) {
            if failed[index].is_none() && !early_down[index] {
                failed[index] = self.cards[index]
                    .device
                    .as_mut()
                    .unwrap()
                    .submit_batch_down(&wave.jobs)
                    .err();
            }
        }
        for (index, wave) in waves
            .iter_mut()
            .enumerate()
            .filter(|(_, w)| !w.jobs.is_empty())
        {
            let card = &mut self.cards[index];
            let result = match failed[index].take() {
                Some(error) => Err(error),
                None => card.device.as_mut().unwrap().finish_batch(wave.jobs.len()),
            };
            match result {
                Ok(output) if output.iter().all(|row| valid_row(row)) => {
                    for ((slot, job), row) in wave.slots.iter().zip(&wave.jobs).zip(output) {
                        rows[*slot] = Some(row);
                        if job.cold.is_some() {
                            card.cold_gpu += 1;
                        } else {
                            card.hits += 1;
                        }
                    }
                    card.memory = card.device.as_ref().map(FfnDevice::memory);
                }
                failure => {
                    card.misses += wave.jobs.iter().filter(|job| job.cold.is_none()).count();
                    if card.device.is_some() {
                        card.gpu_errors += 1;
                        card.retire(
                            index,
                            failure
                                .err()
                                .unwrap_or_else(|| "invalid expert batch row".into()),
                        );
                    }
                }
            }
            wave.slots.clear();
            wave.jobs.clear();
            wave.staged_bytes = 0;
        }
    }

    pub(super) fn combine(&mut self, layer: usize, rows: &[(f32, Vec<f32>)]) -> Option<Vec<f32>> {
        let preferred = slot(layer);
        for index in [preferred, 1 - preferred] {
            let card = &mut self.cards[index];
            let Some(device) = card.device.as_mut() else {
                continue;
            };
            match device.combine(rows) {
                Ok(row) if valid_row(&row) => return Some(row),
                outcome => {
                    card.gpu_errors += 1;
                    let error = outcome.err().unwrap_or_else(|| "invalid GPU row".into());
                    card.retire(index, format!("combine layer {layer}: {error}"));
                }
            }
        }
        None
    }

    /// The opt-in pressure counters as `(grouped, scalar)`, or `None` when
    /// `DAFLASH_PREFILL_BATCH_PRESSURE` left this session on the old route.
    pub(super) fn pressure_counts(&self) -> Option<(usize, usize)> {
        self.pressure.as_ref().map(|p| (p.grouped, p.scalar))
    }

    /// Counters and the last memory snapshot per physical slot, in `new` order.
    pub(super) fn stats(&self) -> [CardStats; SLOTS] {
        std::array::from_fn(|index| {
            let card = &self.cards[index];
            CardStats {
                requests: card.requests,
                hits: card.hits,
                misses: card.misses,
                cold_gpu: card.cold_gpu,
                evictions: card.evictions,
                gpu_errors: card.gpu_errors,
                unavailable: card.unavailable,
                memory: card.memory,
            }
        })
    }

    /// Closes every slot that is still open, even after one of them fails.
    pub(super) fn close(self) -> Result<(), String> {
        let mut failure = Ok(());
        for (index, card) in self.cards.into_iter().enumerate() {
            let Some(device) = card.device else {
                continue;
            };
            if let Err(error) = device.close()
                && failure.is_ok()
            {
                failure = Err(format!("card {index}: {error}"));
            }
        }
        failure
    }
}

fn evict_seed(device: &mut FfnDevice, seed: &mut PromptSeed) -> Result<bool, String> {
    let Some(victim) = seed.pop_oldest() else {
        return Ok(false);
    };
    device.evict_expert(victim)?;
    Ok(true)
}

/// The long prefill drives the same cards and arenas as the stock wave.
/// Only completed windows can publish weights for retention.
impl super::q5_plane::expert_prefill::Cards for Residency {
    fn with<R>(
        &mut self,
        card: usize,
        work: impl FnOnce(&mut dyn super::q5_plane::expert_prefill::Windows) -> Result<R, String>,
    ) -> Result<R, String> {
        let device = self
            .cards
            .get_mut(card)
            .and_then(|card| card.device.as_mut())
            .ok_or_else(|| format!("long prefill card {card} is closed"))?;
        work(device)
    }

    fn fold(
        &mut self,
        map: &super::q5_plane::expert_prefill::FoldMap<'_>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let [first, second] = &mut self.cards;
        let a = first
            .device
            .as_ref()
            .ok_or("expert fold card zero is closed")?;
        let b = second
            .device
            .as_ref()
            .ok_or("expert fold card one is closed")?;
        let relay = a.layer_relay(map.counts[1])?;
        let start = std::time::Instant::now();
        // SAFETY: both cards' down windows have settled, and card zero owns
        // the portable span through producer and consumer or quarantine.
        let result = unsafe { b.export_layer(map.counts[1], relay) }.and_then(|()| {
            let transfer_ns = start.elapsed().as_nanos();
            let start = std::time::Instant::now();
            let rows = a.combine_layer(map)?;
            println!("r19d_fold rows={} card0_slots={} card1_slots={} relay_download_ns={transfer_ns} upload_fold_readback_ns={}",
                map.rows, map.counts[0], map.counts[1], start.elapsed().as_nanos());
            Ok(rows)
        });
        if result.is_err() {
            // A fault during the relay can leave a peer DMA reader or writer.
            // Detach both original contexts/pin owners and prohibit eval reuse.
            self.quarantine_unsettled();
        }
        result
    }

    fn quarantine_unsettled(&mut self) {
        // Only the standalone eval's two private contexts use this policy;
        // configured prefill-for-decode keeps its existing retirement path.
        if self.cards.iter().any(|card| card.seed.is_some()) {
            return;
        }
        for card in &mut self.cards {
            std::mem::forget(card.device.take());
        }
    }

    fn reserve(
        &mut self,
        card: usize,
        key: &super::q5_plane::expert_prefill::Key<'_>,
    ) -> Result<bool, String> {
        let Some(card) = self.cards.get_mut(card) else {
            return Ok(false);
        };
        let Some(device) = card.device.as_mut() else {
            return Ok(false);
        };
        if let Some(seed) = card.seed.as_mut() {
            // Two-window byte headroom alone cannot guarantee a contiguous run.
            // Only completed keys ever enter the seed; pending windows' pointers
            // stay live while the oldest settled ranges make room.
            while !device.has_admission_space(&key.planes, false) {
                if !evict_seed(device, seed)? {
                    return Ok(false);
                }
            }
        }
        if !device.reserve_batch_expert(key.key, key.gate_up, key.down, key.planes)? {
            return Ok(false);
        }
        assert!(card.pending_long.insert(key.key));
        card.requests += key.slots.len();
        card.misses += 1;
        Ok(true)
    }

    fn complete(
        &mut self,
        index: usize,
        key: &super::q5_plane::expert_prefill::Key<'_>,
    ) -> Result<(), String> {
        let card = &mut self.cards[index];
        let device = card.device.as_mut().ok_or("long expert card is closed")?;
        if !card.pending_long.remove(&key.key) {
            return Err("long prefill completed an unreserved expert".into());
        }
        if let Some(seed) = card.seed.as_mut() {
            let last = key.slots.last().expect("one or more ordered slots");
            let layer = key.key / (EXPERTS + 1);
            // Charge an upper bound on its aligned physical extent.
            seed.keep((last.row, layer, last.rank), key.key, key.staged);
            while seed.bytes > seed.limit {
                evict_seed(device, seed)?;
            }
        } else {
            device.evict_expert(key.key)?;
        }
        card.cold_gpu += 1;
        card.memory = Some(device.memory());
        Ok(())
    }

    fn release(
        &mut self,
        card: usize,
        key: &super::q5_plane::expert_prefill::Key<'_>,
    ) -> Result<(), String> {
        let Some(card) = self.cards.get_mut(card) else {
            return Ok(());
        };
        let Some(device) = card.device.as_mut() else {
            return Ok(());
        };
        // Abort visits every planned key, including unissued ones and those
        // already settled. Only unpublished reservations are cancelled here.
        if card.pending_long.remove(&key.key) {
            device.evict_expert(key.key)?;
            card.memory = Some(device.memory());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn settled_prompt_seed_keeps_latest_token_layer_rank_order_with_byte_bound() {
        use super::{PromptSeed, Resident};
        let mut seed = PromptSeed::new(10);
        // Layer-major completion can arrive out of tokenwise execution order.
        // On the same token, later layers and ranks are newer.
        seed.keep((7, 0, 2), 12, 4);
        seed.keep((3, 1, 0), 513, 4);
        seed.keep((7, 1, 1), 514, 3);
        seed.keep((7, 1, 0), 515, 3);
        assert!(seed.bytes > seed.limit);
        assert_eq!(seed.pop_oldest(), Some(513));
        assert_eq!(seed.bytes, seed.limit);
        let mut resident = Resident::default();
        seed.publish(&mut resident);
        assert_eq!(resident.victim(), Some(12));
        assert!(resident.touch(12));
        assert_eq!(resident.victim(), Some(515));
        resident.remove(515).unwrap();
        assert_eq!(resident.victim(), Some(514));
    }

    use super::*;

    /// Zero planes of each L0 geometry: enough to exercise the guards without a
    /// device, and a finite answer when one request is accepted.
    struct Planes {
        routed_gate_up: Vec<u8>,
        routed_down: Vec<u8>,
        shared_gate_up: Vec<u8>,
        shared_down: Vec<u8>,
        router: Vec<u8>,
        operand: Vec<f32>,
    }

    impl Planes {
        fn new() -> Self {
            Self {
                routed_gate_up: vec![0u8; plane(ROUTED_GATE_UP, WIDTH, HIDDEN)],
                routed_down: vec![0u8; plane(ROUTED_DOWN, HIDDEN, WIDTH)],
                shared_gate_up: vec![0u8; plane(SHARED_GATE_UP, WIDTH, HIDDEN)],
                shared_down: vec![0u8; plane(SHARED_DOWN, HIDDEN, WIDTH)],
                router: vec![0u8; plane(SHARED_ROUTER, WIDTH, 1)],
                operand: vec![0.0f32; WIDTH],
            }
        }

        fn route(&self, id: usize, weight: f32) -> Route<'_> {
            Route {
                id,
                weight,
                expert: FfnExpert {
                    gate: &self.routed_gate_up,
                    up: &self.routed_gate_up,
                    down: &self.routed_down,
                },
            }
        }

        fn shared(&self) -> FfnExpert<'_> {
            FfnExpert {
                gate: &self.shared_gate_up,
                up: &self.shared_gate_up,
                down: &self.shared_down,
            }
        }

        fn accepted(&self, routed: &[Route<'_>]) -> Result<Vec<f32>, String> {
            cpu_layer0(&self.operand, routed, self.shared(), &self.router)
        }
    }

    #[test]
    fn room_respects_variable_charges_and_the_byte_cap() {
        assert!(fits(40, 17, 23));
        assert!(!fits(40, 17, 24));
        assert!(!fits(9, 0, 10));
        assert!(!fits(usize::MAX, usize::MAX, 1));
    }

    #[test]
    fn pressure_never_releases_a_key_pending_in_a_wave() {
        let x = [1.0];
        let pending = |key| BatchRequest {
            key,
            input: ExpertInput::Raw(&x),
            cold: None,
        };
        let mut waves = [Wave::default(), Wave::default()];
        assert!(may_evict(&waves, 5), "nothing is pending");
        // A window staging other keys holds host reservations only, and every
        // earlier wave settled before planning resumed, so it blocks nothing.
        waves[0].jobs.push(pending(7));
        waves[0].jobs.push(pending(9));
        waves[0].staged_bytes = 3;
        assert!(
            may_evict(&waves, 5),
            "an unrelated pending rank keeps no other key resident"
        );
        waves[1].jobs.push(pending(5));
        assert!(
            !may_evict(&waves, 5),
            "a pending hit in the peer wave still reads 5"
        );
        assert!(
            !may_evict(&waves, 7),
            "the card's own pending hit still reads 7"
        );
    }

    #[test]
    fn pressure_names_the_exact_oldest_resident_key() {
        let mut resident = Resident::default();
        for key in [4, 7, 9] {
            resident.admit(key);
        }
        assert!(resident.touch(7) && resident.touch(9));
        let waves = [Wave::default(), Wave::default()];
        // The release is the same exact LRU choice serial eviction makes, not a
        // younger or a larger key that would also fit.
        assert_eq!(resident.victim(), Some(4));
        assert!(may_evict(&waves, resident.victim().unwrap()));
    }

    #[test]
    fn a_card_without_a_grouped_window_releases_nothing_and_settles_scalar() {
        let planes = Planes::new();
        let x = [1.0f32];
        let mut residency = Residency::new([None, None], None, Miss::Device);
        residency.pressure = Some(Pressure::default());
        let rows = residency.project_prefill(
            0,
            [Some(RankRequest {
                expert: 1,
                gate_up: ROUTED_GATE_UP,
                down: ROUTED_DOWN,
                planes: planes.route(1, 1.0).expert,
                input: ExpertInput::Raw(&x),
            })]
            .into_iter(),
        );
        assert!(rows[0].is_none(), "a closed card answers nothing");
        assert_eq!(
            residency.pressure_counts(),
            Some((0, 1)),
            "the cold rank settled into the scalar path; nothing was grouped"
        );
        assert_eq!(
            residency
                .stats()
                .iter()
                .map(|card| card.evictions)
                .sum::<usize>(),
            0,
            "a card without a grouped window releases no resident key"
        );
    }

    #[test]
    fn prefill_groups_physical_work_without_losing_logical_slots_or_the_cold_triple() {
        let x = [1.0];
        let planes = FfnExpert {
            gate: &[7],
            up: &[8],
            down: &[9],
        };
        let mut wave = Wave::default();
        for (index, key) in [7, 7, 1, 7, EXPERTS, 1].into_iter().enumerate() {
            wave.slots.push(index);
            wave.jobs.push(BatchRequest {
                key,
                input: ExpertInput::Raw(&x),
                cold: matches!(index, 0 | 2 | 4).then_some(planes),
            });
        }
        wave.group();
        assert_eq!(wave.slots, [2, 5, 0, 1, 3, 4]);
        assert_eq!(
            wave.jobs.iter().map(|j| j.key).collect::<Vec<_>>(),
            [1, 1, 7, 7, 7, EXPERTS]
        );
        assert_eq!(
            wave.jobs
                .iter()
                .map(|j| j.cold.is_some())
                .collect::<Vec<_>>(),
            [true, false, true, false, false, true]
        );
    }

    #[test]
    fn placement_is_the_id_parity_and_never_moves() {
        assert_eq!(slot(0), 0);
        assert_eq!(slot(1), 1);
        assert_eq!(slot(2), 0);
        assert_eq!(slot(EXPERTS - 2), 0);
        assert_eq!(slot(EXPERTS - 1), 1);
    }

    #[test]
    fn capacity_placement_keeps_owners_and_uses_spare_peer_before_eviction() {
        assert_eq!(placement(0, Some(1), [true, false], [true, true]), 1);
        assert_eq!(placement(0, None, [false, true], [true, true]), 1);
        assert_eq!(placement(0, None, [true, true], [true, true]), 0);
        assert_eq!(placement(0, None, [false, false], [true, true]), 0);
        assert_eq!(placement(0, None, [false, false], [false, true]), 1);
        assert_eq!(placement(1, None, [true, false], [true, true]), 0);
    }

    #[test]
    fn cache_keys_separate_every_layer_and_shared_plane() {
        let keys: std::collections::HashSet<_> = (0..48)
            .flat_map(|layer| (0..=EXPERTS).map(move |id| expert_key(layer, id)))
            .collect();
        assert_eq!(keys.len(), 48 * (EXPERTS + 1));
    }

    #[test]
    fn resident_keeps_last_use_order_and_names_one_victim() {
        let mut resident = Resident::default();
        resident.admit(4);
        resident.admit(7);
        assert_eq!(resident.victim(), Some(4), "the first admission is oldest");
        assert!(resident.touch(4), "a hit refreshes a resident id");
        assert_eq!(resident.victim(), Some(7), "the hit made 7 the oldest");
        resident.remove(7).unwrap();
        resident.admit(9);
        assert_eq!(resident.victim(), Some(4), "4 is older than 9");
        assert!(!resident.touch(7), "a removed id is not resident");
        assert_eq!(resident.remove(7), Err(()), "7 is gone");
        resident.clear();
        assert_eq!(resident.victim(), None, "a closed device holds nothing");
    }

    #[test]
    fn zero_capacity_keeps_nothing_and_allows_cpu_only_reuse() {
        assert!(!fits(0, 0, 1), "no room is never room");
        // A cache with no slot at all answers the same request on the host.
        let planes = Planes::new();
        let routed = [planes.route(1, 0.5)];
        let mut residency = Residency::new([None, None], None, Miss::Cpu);
        let row = residency
            .run(&planes.operand, &routed, planes.shared(), &planes.router)
            .unwrap();
        assert_eq!(row.len(), WIDTH);
        assert_eq!(
            residency.stats(),
            [
                CardStats {
                    requests: 0,
                    hits: 0,
                    misses: 0,
                    cold_gpu: 0,
                    evictions: 0,
                    gpu_errors: 0,
                    unavailable: 0,
                    memory: None,
                },
                CardStats {
                    requests: 1,
                    hits: 0,
                    misses: 1,
                    cold_gpu: 0,
                    evictions: 0,
                    gpu_errors: 0,
                    unavailable: 1,
                    memory: None,
                }
            ],
            "expert 1 is placed on slot 1 and slot 0 takes nothing"
        );
        assert!(residency.close().is_ok());
    }

    #[test]
    fn invalid_requests_are_refused_before_any_card_state() {
        let planes = Planes::new();
        let operand = &planes.operand;
        let router = &planes.router;
        assert!(planes.accepted(&[]).is_err(), "no routed rank");

        let too_many: Vec<Route<'_>> = (0..ROUTED_MAX + 1)
            .map(|id| planes.route(id, 0.5))
            .collect();
        assert!(planes.accepted(&too_many).is_err(), "eleven routed ranks");

        let out_of_range = [planes.route(EXPERTS, 0.5)];
        assert!(planes.accepted(&out_of_range).is_err(), "id 512");

        let repeated = [planes.route(6, 0.5), planes.route(6, 0.25)];
        assert!(planes.accepted(&repeated).is_err(), "a repeated id");

        let non_finite = [planes.route(6, f32::NAN)];
        assert!(planes.accepted(&non_finite).is_err(), "a NaN weight");

        let short = [Route {
            id: 6,
            weight: 0.5,
            expert: FfnExpert {
                gate: &planes.routed_gate_up[1..],
                up: &planes.routed_gate_up,
                down: &planes.routed_down,
            },
        }];
        assert!(planes.accepted(&short).is_err(), "a truncated gate");

        let narrow = [Route {
            id: 6,
            weight: 0.5,
            expert: FfnExpert {
                gate: &planes.routed_gate_up,
                up: &planes.routed_gate_up,
                down: &planes.routed_gate_up,
            },
        }];
        assert!(
            planes.accepted(&narrow).is_err(),
            "a down plane of the wrong wide plane's bytes"
        );

        assert!(
            cpu_layer0(
                &operand[1..],
                &[planes.route(0, 0.5)],
                planes.shared(),
                router
            )
            .is_err(),
            "a short operand"
        );
        assert!(
            cpu_layer0(
                operand,
                &[planes.route(0, 0.5)],
                planes.shared(),
                &router[1..]
            )
            .is_err(),
            "a short router row"
        );
    }

    #[test]
    fn an_accepted_request_sums_its_ranks_and_the_shared_expert() {
        let planes = Planes::new();
        let routed = [planes.route(0, 0.5), planes.route(9, 0.25)];
        let row = planes.accepted(&routed).unwrap();
        assert!(
            row.iter().all(|value| *value == 0.0),
            "zero planes stay zero"
        );
        assert_eq!(row.len(), WIDTH);
        // The idle cache answers the same request without a device.
        let mut residency = Residency::new([None, None], None, Miss::Cpu);
        assert_eq!(
            residency
                .run(&planes.operand, &routed, planes.shared(), &planes.router)
                .unwrap(),
            row
        );
        let stats = residency.stats();
        assert_eq!((stats[0].requests, stats[0].misses), (1, 1));
        assert_eq!((stats[1].requests, stats[1].misses), (1, 1));
        assert_eq!((stats[0].cold_gpu, stats[1].cold_gpu), (0, 0));
        assert_eq!(stats[0].hits + stats[0].misses, stats[0].requests);
        assert_eq!(stats[1].hits + stats[1].misses, stats[1].requests);
    }
}
