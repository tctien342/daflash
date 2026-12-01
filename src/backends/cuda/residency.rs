//! Per-card, byte-bounded LRU for packed FFN experts.
//!
//! Cache keys distinguish layers and reserve one expert ID for the shared
//! expert. Routed experts use ID parity; shared experts use layer parity. A
//! miss can populate the next request, but the caller computes this row on
//! the CPU. A failed device is retired without invalidating the other card.

use super::q5_plane::{FfnDevice, FfnExpert, FfnMemory};
#[cfg(test)]
use crate::kernels::dot_row;
use crate::manifest::DType;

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

fn expert_key(layer: usize, expert: usize) -> usize {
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

/// What one physical slot has done since `new`.
///
/// `hits` counts only ranks whose down row came from a resident triple on this
/// slot, and `requests` counts every rank placed here, so `hits + misses`
/// always equals `requests`. `unavailable` counts the ranks this slot had no
/// live device for, which are a subset of `misses`; `evictions` counts the
/// triples dropped to make room, and `gpu_errors` the device steps that failed
/// and removed the device. `memory` is the last snapshot that device reported
/// and survives its removal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CardStats {
    pub(super) requests: usize,
    pub(super) hits: usize,
    pub(super) misses: usize,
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

/// The physical slot an expert id belongs to: its parity, for its lifetime.
fn slot(id: usize) -> usize {
    id % SLOTS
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
    /// One `(id, last use)` per resident triple, in no order.
    entries: Vec<(usize, u64)>,
}

impl Resident {
    /// Marks `id` as just used, and reports whether it was resident at all.
    fn touch(&mut self, id: usize) -> bool {
        let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(resident, _)| *resident == id)
        else {
            return false;
        };
        self.tick += 1;
        entry.1 = self.tick;
        true
    }

    /// The least recently used resident id, or `None` when nothing is resident.
    fn victim(&self) -> Option<usize> {
        self.entries
            .iter()
            .min_by_key(|(_, used)| *used)
            .map(|(id, _)| *id)
    }

    /// Records a successfully admitted key with the newest stamp.
    fn admit(&mut self, id: usize) {
        self.tick += 1;
        self.entries.push((id, self.tick));
    }

    /// Forgets `id` after its device dropped the triple; not resident is an error.
    fn remove(&mut self, id: usize) -> Result<(), ()> {
        let at = self
            .entries
            .iter()
            .position(|(resident, _)| *resident == id)
            .ok_or(())?;
        self.entries.swap_remove(at);
        Ok(())
    }

    /// Forgets every triple, for a device that no longer holds any.
    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// One physical slot: the device it still owns, the LRU index of what that
/// device holds, and the counters `stats` reports.
struct Card {
    device: Option<FfnDevice>,
    limit: usize,
    resident: Resident,
    requests: usize,
    hits: usize,
    misses: usize,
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
        self.resident.clear();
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

/// The caller's two physical slots and the routed-expert cache each one holds.
pub(super) struct Residency {
    cards: [Card; SLOTS],
}

impl Residency {
    /// Takes cards in slot order. An optional test cap tightens each byte budget.
    pub(super) fn new(cards: [Option<FfnDevice>; SLOTS], cap: Option<usize>) -> Self {
        let cards = cards.map(|device| {
            let memory = device.as_ref().map(FfnDevice::memory);
            let limit = memory.map_or(0, |m| m.budget.min(cap.unwrap_or(usize::MAX)));
            Card {
                device,
                limit,
                resident: Resident::default(),
                requests: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                gpu_errors: 0,
                unavailable: 0,
                memory,
            }
        });
        Self { cards }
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
        match self.project(0, route.id, ROUTED_GATE_UP, ROUTED_DOWN, planes, x) {
            Some(row) => Ok(row),
            None => cpu_rank(&planes, x),
        }
    }

    /// Returns one raw expert row from the GPU on a hit. On a miss, admission
    /// only prepares for future use; the caller computes the current CPU row.
    pub(super) fn project(
        &mut self,
        layer: usize,
        expert: usize,
        gate_up: DType,
        down: DType,
        planes: FfnExpert<'_>,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        let index = slot(if expert == EXPERTS { layer } else { expert });
        let key = expert_key(layer, expert);
        let card = &mut self.cards[index];
        card.requests += 1;
        let Some(device) = card.device.as_mut() else {
            card.misses += 1;
            card.unavailable += 1;
            return None;
        };
        if card.resident.touch(key) {
            match device.project_expert(key, x) {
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
        let charge = FfnDevice::expert_bytes(gate_up, down).ok()?;
        if !fits(card.limit, 0, charge) {
            return None;
        }
        loop {
            if fits(card.limit, device.memory().live, charge) {
                match device.admit_expert(key, gate_up, down, planes, None) {
                    Ok(true) => {
                        card.resident.admit(key);
                        card.memory = Some(device.memory());
                        return None;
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

    /// Counters and the last memory snapshot per physical slot, in `new` order.
    pub(super) fn stats(&self) -> [CardStats; SLOTS] {
        std::array::from_fn(|index| {
            let card = &self.cards[index];
            CardStats {
                requests: card.requests,
                hits: card.hits,
                misses: card.misses,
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

#[cfg(test)]
mod tests {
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
    fn placement_is_the_id_parity_and_never_moves() {
        assert_eq!(slot(0), 0);
        assert_eq!(slot(1), 1);
        assert_eq!(slot(2), 0);
        assert_eq!(slot(EXPERTS - 2), 0);
        assert_eq!(slot(EXPERTS - 1), 1);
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
        let mut residency = Residency::new([None, None], None);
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
                    evictions: 0,
                    gpu_errors: 0,
                    unavailable: 0,
                    memory: None,
                },
                CardStats {
                    requests: 1,
                    hits: 0,
                    misses: 1,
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
        let mut residency = Residency::new([None, None], None);
        assert_eq!(
            residency
                .run(&planes.operand, &routed, planes.shared(), &planes.router)
                .unwrap(),
            row
        );
        let stats = residency.stats();
        assert_eq!((stats[0].requests, stats[0].misses), (1, 1));
        assert_eq!((stats[1].requests, stats[1].misses), (1, 1));
        assert_eq!(stats[0].hits + stats[0].misses, stats[0].requests);
        assert_eq!(stats[1].hits + stats[1].misses, stats[1].requests);
    }
}
