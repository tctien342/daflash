//! The GDN prompt chunk: one layer's positions in, one projected row each out.
//!
//! `prefill_chunk` is one transaction over ascending positions of one managed
//! layer. It reuses the resident cut unchanged: the whole chunk crosses the
//! batched projection ABI once (input encode, qkv and gate, alpha and beta,
//! output encode, output), and the stateful part runs per position through the
//! same entries, operand order and bank alternation the per-token path uses, so
//! a chunk publishes exactly what that many `prepare` calls publish.
//!
//! **Banks.** Position `pos` reads `bank[pos % 2]` and writes
//! `bank[1 - pos % 2]`, as the per-token path does. A chunk that starts where
//! the layer's cursor stands therefore reproduces that sequence and leaves the
//! successor of its last row in `bank[(first + rows) % 2]`, which is the source
//! the next chunk reads. The committed bank is superseded at `first + 1`, after
//! `first` consumed it, so the alternation never reads a bank it has rewritten.
//! It does mean a failure after the first position cannot leave the frontier's
//! state on the card: the owner retires that session instead of retrying it, so
//! only the guards that run before any mutation are retryable.
//!
//! **Status.** One status word is cleared at the chunk boundary and checked once
//! after the last position, before any row is returned.
//!
//! **Extent.** `reserve_prefill` sizes one reusable workspace at admission from
//! the caller's chunk bound. A chunk may carry a shorter tail, and nothing here
//! allocates.

use super::*;

/// Positions one reserved workspace serves: the eval's opt-in chunk bound.
pub(super) const CAPACITY: usize = 512;

/// Alignment of every plane in the reservation.
const ALIGN: usize = 256;

/// Encoded bytes of one row in each resident format, exactly as the encoders lay
/// them out: the projection reads the stride the encoder wrote, so these stay
/// derived and unpadded.
const ENCODE_K_INPUT: usize = INPUT / 256 * 292;
const ENCODE_8_INPUT: usize = INPUT / 32 * 34;
const ENCODE_8_VALUE: usize = VALUE / 32 * 34;
const _: () = assert!(ENCODE_K_INPUT <= ENC && ENCODE_8_INPUT <= ENC && ENCODE_8_VALUE == ENC);

/// The chunk planes, one allocation, in layout order.
///
/// `Status` sits directly before `Y` so the chunk's readback is the same
/// status-then-output packet the per-token scratch reads back.
#[repr(usize)]
#[derive(Clone, Copy, Debug)]
enum Plane {
    X,
    Status,
    Y,
    Qkv,
    Z,
    Alpha,
    Beta,
    Activated,
    Readout,
    Gated,
    Encoded,
}

const PLANES: usize = 11;

impl Plane {
    const ALL: [Plane; PLANES] = [
        Plane::X,
        Plane::Status,
        Plane::Y,
        Plane::Qkv,
        Plane::Z,
        Plane::Alpha,
        Plane::Beta,
        Plane::Activated,
        Plane::Readout,
        Plane::Gated,
        Plane::Encoded,
    ];
}

/// Bytes one row of `plane` occupies, matching the per-token scratch's extents.
const fn row_bytes(plane: Plane) -> usize {
    match plane {
        Plane::X | Plane::Y => INPUT * 4,
        Plane::Status => STATUS_PAD * 4,
        Plane::Qkv | Plane::Activated => CHANNELS * 4,
        Plane::Z | Plane::Readout | Plane::Gated => VALUE * 4,
        Plane::Alpha | Plane::Beta => HEADS * 4,
        Plane::Encoded => ENC,
    }
}

fn align(offset: usize) -> usize {
    offset.div_ceil(ALIGN) * ALIGN
}

/// Bytes `plane` occupies in a `capacity`-row reservation.
///
/// Every plane grows with the chunk except the status: one shared word pair
/// serves the whole chunk, and its adjacency to `Y` is what makes the single
/// readback packet cover both.
fn plane_bytes(plane: Plane, capacity: usize) -> usize {
    match plane {
        Plane::Status => row_bytes(plane),
        _ => row_bytes(plane) * capacity,
    }
}

/// The offset of each plane in a `capacity`-row reservation.
fn offsets(capacity: usize) -> [usize; PLANES] {
    let mut offsets = [0; PLANES];
    let mut end = 0;
    for (at, plane) in Plane::ALL.into_iter().enumerate() {
        offsets[at] = align(end);
        end = offsets[at] + plane_bytes(plane, capacity);
    }
    offsets
}

/// One reusable reservation: every plane of a chunk of at most `capacity` rows.
#[derive(Clone, Copy)]
pub(super) struct Workspace {
    base: CUdeviceptr,
    capacity: usize,
    offsets: [usize; PLANES],
}

impl Workspace {
    /// Bytes a `capacity`-row reservation needs.
    pub(super) fn bytes(capacity: usize) -> usize {
        let last = Plane::ALL.len() - 1;
        align(offsets(capacity)[last] + plane_bytes(Plane::ALL[last], capacity))
    }

    fn new(base: CUdeviceptr, capacity: usize) -> Self {
        Self {
            base,
            capacity,
            offsets: offsets(capacity),
        }
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    /// The first byte of row `index` of `plane`.
    fn row(&self, plane: Plane, index: usize) -> CUdeviceptr {
        assert!(index < self.capacity, "chunk row outside the reservation");
        assert!(
            index == 0 || !matches!(plane, Plane::Status),
            "the status pad is shared by the whole chunk"
        );
        self.base + (self.offsets[plane as usize] + row_bytes(plane) * index) as u64
    }

    /// The eight operands the stateful entries consume for row `index`.
    fn staged(&self, index: usize) -> Operands {
        Operands {
            qkv: self.row(Plane::Qkv, index),
            z: self.row(Plane::Z, index),
            alpha: self.row(Plane::Alpha, index),
            beta: self.row(Plane::Beta, index),
            activated: self.row(Plane::Activated, index),
            readout: self.row(Plane::Readout, index),
            gated: self.row(Plane::Gated, index),
            status: self.row(Plane::Status, 0),
        }
    }
}

/// A reservation: the device workspace and the host block a chunk is staged in.
///
/// The rows arrive as separate slices, so they are packed once here and the card
/// receives one transfer per chunk instead of one per row. Both extents are sized
/// by admission, so a prompt never allocates.
pub(super) struct Reservation {
    workspace: Workspace,
    staging: Vec<f32>,
}

impl Reservation {
    fn new(base: CUdeviceptr, capacity: usize) -> Self {
        Self {
            workspace: Workspace::new(base, capacity),
            staging: vec![0.0; capacity * INPUT],
        }
    }
}

/// The resident encoder a packed weight consumes.
#[derive(Clone, Copy)]
enum Format {
    K,
    Q8,
}

impl Format {
    fn of(q8_inner: bool) -> Self {
        if q8_inner { Self::Q8 } else { Self::K }
    }
}

/// The chunk projection cut one image publishes, with the grid each entry pins.
///
/// These run once over the whole chunk: `gridDim.x` tiles the output rows and
/// `gridDim.y` the positions, so a chunk of `n` rows costs six launches here
/// plus three per position for the recurrence.
pub(super) struct Entries {
    encode_k: CUfunction,
    encode8: CUfunction,
    project_k: CUfunction,
    project8: CUfunction,
    project_f32: CUfunction,
}

impl Clone for Entries {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Entries {}

const SYMBOLS: [&CStr; 5] = [
    c"daflash_prefill_encode_q8k_v1",
    c"daflash_prefill_encode_q8_v1",
    c"daflash_prefill_proj_q6k_v1",
    c"daflash_prefill_proj_q8_v1",
    c"daflash_prefill_proj_f32_v1",
];

/// Launch geometry of the projection cut, as published with its ABI: block 256,
/// 32 output rows per CTA for Q6_K/Q8_0 and 8 for F32/BF16, eight positions per
/// CTA, and block 32 for the encoders.
const PROJECT_ROWS_QUANT: usize = 32;
const PROJECT_ROWS_F32: usize = 8;
const PROJECT_TOKENS: usize = 8;
const PROJECT_BLOCK: usize = 256;
const ENCODE_BLOCK: usize = 32;
/// The driver status an absent symbol reports.
const NOT_FOUND: c_int = 500;

impl Entries {
    /// Binds the chunk cut, or reports that this image publishes none.
    ///
    /// An image that predates the cut is not a failure here: the per-token path
    /// keeps working, and `reserve_prefill` is what refuses a prompt on it.
    ///
    /// SAFETY: `module` is live in the current context, and the entries are only
    /// launched through `project`/`encode` below once all five are present.
    pub(super) unsafe fn bind(d: &Driver, module: CUmodule) -> Result<Option<Self>, String> {
        let mut bound = [ptr::null_mut(); SYMBOLS.len()];
        let mut found = 0;
        for (slot, name) in bound.iter_mut().zip(SYMBOLS) {
            // SAFETY: the output slot and the selected symbol name are valid.
            let status = unsafe { (d.module_get_function)(slot, module, name.as_ptr()) };
            if status == NOT_FOUND {
                continue;
            }
            check(status, name.to_str().unwrap())?;
            if slot.is_null() {
                return Err(format!("null GDN chunk entry {}", name.to_str().unwrap()));
            }
            found += 1;
        }
        match found {
            0 => Ok(None),
            found if found == SYMBOLS.len() => {
                let [encode_k, encode8, project_k, project8, project_f32] = bound;
                Ok(Some(Self {
                    encode_k,
                    encode8,
                    project_k,
                    project8,
                    project_f32,
                }))
            }
            _ => Err("incomplete GDN chunk projection cut".into()),
        }
    }
}

impl GdnDevice {
    /// Reserves the reusable prompt-chunk workspace on a fresh session.
    ///
    /// This is admission, not laziness: a dense eval that may prompt reserves
    /// its chunk extent here, ahead of the expert planes, so prompt work never
    /// allocates. A refusal changes nothing on the card — the extent and the
    /// headroom are checked before the reservation is made — so the caller can
    /// fall back to the per-token path on the same session.
    pub(crate) fn reserve_prefill(&mut self, capacity: usize) -> Result<(), String> {
        self.live()?;
        if !(1..=CAPACITY).contains(&capacity) {
            return Err(format!(
                "GDN chunk workspace takes 1..={CAPACITY} positions, got {capacity}"
            ));
        }
        if self.prefill.is_some() {
            return Err("GDN prompt prefill is already armed".into());
        }
        if self.chunk.is_some() {
            return Err("GDN chunk workspace is already reserved".into());
        }
        if self.frontier.pos != 0 || self.frontier.staged != 0 {
            return Err(format!(
                "GDN chunk workspace requires a fresh session, committed {}, staged {}",
                self.frontier.pos, self.frontier.staged,
            ));
        }
        if self.entries.is_none() {
            return Err("GDN image publishes no chunk projection cut".into());
        }
        let bytes = Workspace::bytes(capacity);
        let d = self.driver;
        // SAFETY: this context is current and owns the reservation made here.
        let reserved = unsafe {
            scoped(&d, self.context, || {
                let free = free_bytes(&d)?;
                if free < bytes.saturating_add(HEADROOM) {
                    return Err(format!(
                        "GDN chunk workspace of {bytes} bytes would leave less than 1 GiB free ({free} free)"
                    ));
                }
                allocate(&d, bytes)
            })
        };
        let base = reserved?;
        self.chunk = Some(Reservation::new(base, capacity));
        self.stats.prefill_bytes = bytes + capacity * INPUT * 4;
        Ok(())
    }

    /// Free the chunk reservation after its causal banks have been promoted.
    /// Each successful chunk fenced its writes before advancing the cursor.
    pub(crate) fn release_prefill(&mut self) -> Result<(), String> {
        self.live()?;
        if self.prefill.is_some() || self.frontier.pos == 0 || self.frontier.staged != 0 {
            return Err("cannot free GDN chunk scratch before promotion".into());
        }
        let chunk = self.chunk.take().ok_or("no GDN chunk scratch to free")?;
        let d = self.driver;
        // SAFETY: this allocation belongs to this live context, and its last
        // user settled before promotion. Neither causal bank aliases it.
        let freed = unsafe {
            scoped(&d, self.context, || {
                check((d.mem_free)(chunk.workspace.base), "free GDN chunk scratch")
            })
        };
        freed.map_err(|err| self.fail(err))?;
        self.stats.prefill_bytes = 0;
        Ok(())
    }

    /// Runs `rows` ascending positions of one managed layer as one transaction.
    ///
    /// `first` is the layer's own next prompt position and `rows[j]` is the
    /// mixed input of position `first + j`; `eps` must be the device's pinned
    /// RMS epsilon. Each returned row is that position's mixer output, in input
    /// order, and the layer's cursor moves past the chunk only once every row
    /// was computed and its status read.
    pub(crate) fn prefill_chunk(
        &mut self,
        layer: usize,
        first: usize,
        rows: &[&[f32]],
        eps: f32,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.live()?;
        let slot = self
            .layers
            .binary_search_by_key(&layer, |l| l.index)
            .map_err(|_| "unbound GPU GDN layer")?;
        let prefill = self
            .prefill
            .as_ref()
            .ok_or("GDN prompt prefill is not armed")?;
        let capacity = self
            .chunk
            .as_ref()
            .ok_or("GDN prompt prefill has no reserved chunk workspace")?
            .workspace
            .capacity();
        let entries = self
            .entries
            .ok_or("GDN image publishes no chunk projection cut")?;
        // The resident norms take the device's own pinned epsilon; a caller that
        // asks for another is refused rather than silently ignored.
        if eps.to_bits() != self.eps.to_bits() {
            return Err(format!(
                "GDN chunk epsilon {eps:e} is not the device's {:e}",
                self.eps
            ));
        }
        if rows.is_empty() || rows.len() > capacity {
            return Err(format!(
                "GDN prompt chunk takes 1..={capacity} rows, got {}",
                rows.len()
            ));
        }
        for row in rows {
            self.check_input(row)?;
        }
        if !prefill.admits(slot, first) {
            return Err(format!(
                "GDN layer {layer} (slot {slot}) requested at {first} while {} is its prompt position",
                prefill.open(slot)
            ));
        }
        let count = rows.len();
        self.pack_rows(rows);
        let d = self.driver;
        // SAFETY: the layer, the workspace and the banks are this context's
        // live, disjoint spans; one transaction runs at a time.
        let staged = unsafe {
            scoped(&d, self.context, || {
                self.chunk_at(slot, first, count, entries)
            })
        };
        match staged {
            Ok(y) => {
                self.prefill
                    .as_mut()
                    .expect("an armed prefill publishes")
                    .advance_chunk(slot, first, count);
                self.stats.prepared_layers += count as u64;
                Ok(y)
            }
            Err(error) => Err(self.fail(format!(
                "{error}; GDN chunk {first}..{}, layer {layer}, staged {}, launches {}",
                first + count,
                self.stats.prepared_layers,
                self.stats.launches,
            ))),
        }
    }

    /// Packs the chunk's rows into the reservation's host block, in order.
    ///
    /// `prefill_chunk` checked the capacity, so this cannot grow the block: the
    /// pointer `chunk_at` hands the driver stays valid for the transaction.
    fn pack_rows(&mut self, rows: &[&[f32]]) {
        let chunk = self
            .chunk
            .as_mut()
            .expect("a staged chunk has its reservation");
        for (at, row) in rows.iter().enumerate() {
            chunk.staging[at * INPUT..][..INPUT].copy_from_slice(row);
        }
    }

    /// SAFETY: `self.context` is current, every span belongs to it, and the
    /// layer's banks are its own.
    unsafe fn chunk_at(
        &mut self,
        slot: usize,
        first: usize,
        count: usize,
        entries: Entries,
    ) -> Result<Vec<Vec<f32>>, String> {
        let layer = self.layers[slot];
        let d = self.driver;
        let chunk = self
            .chunk
            .as_ref()
            .expect("a chunk transaction has its reservation");
        let workspace = chunk.workspace;
        // The staged rows are packed and the block is not resized while this
        // transaction runs, so its address stays valid across the launches.
        let (staged, staged_bytes) = (chunk.staging.as_ptr(), count * INPUT * 4);
        let x = workspace.row(Plane::X, 0);
        let status = workspace.row(Plane::Status, 0);
        let encoded = workspace.row(Plane::Encoded, 0);
        let [qkv, z, alpha, beta, out, ..] = layer.weights;
        // SAFETY: the row extents are the reservation's own and the status word
        // pair is cleared before any entry can set it.
        unsafe {
            check(
                (d.mem_set_d32)(status, 0, STATUS_PAD),
                "GDN chunk clear status",
            )?;
            check(
                (d.memcpy_h_to_d)(x, staged.cast(), staged_bytes),
                "GDN chunk input",
            )?;
            self.stats.h2d_bytes += staged_bytes as u64;
            let format = Format::of(layer.q8_inner);
            let inner = self.encode(entries, format, x, encoded, status, INPUT, count)?;
            self.project_rows(
                entries.for_format(format),
                qkv,
                encoded,
                workspace.row(Plane::Qkv, 0),
                INPUT,
                CHANNELS,
                count,
                inner,
                CHANNELS,
                PROJECT_ROWS_QUANT,
                "GDN chunk qkv projection",
            )?;
            self.project_rows(
                entries.for_format(format),
                z,
                encoded,
                workspace.row(Plane::Z, 0),
                INPUT,
                VALUE,
                count,
                inner,
                VALUE,
                PROJECT_ROWS_QUANT,
                "GDN chunk gate projection",
            )?;
            for (weight, output, name) in [
                (
                    alpha,
                    workspace.row(Plane::Alpha, 0),
                    "GDN chunk alpha projection",
                ),
                (
                    beta,
                    workspace.row(Plane::Beta, 0),
                    "GDN chunk beta projection",
                ),
            ] {
                self.project_rows(
                    entries.project_f32,
                    weight,
                    x,
                    output,
                    INPUT,
                    HEADS,
                    count,
                    INPUT * 4,
                    HEADS,
                    PROJECT_ROWS_F32,
                    name,
                )?;
            }
            // Ascending, because position `pos` reads the successor the previous
            // position wrote into the other bank.
            for at in 0..count {
                let operands = workspace.staged(at);
                self.stateful_at(layer, first + at, operands)?;
            }
            let gated = workspace.row(Plane::Gated, 0);
            let outer = self.encode(entries, Format::Q8, gated, encoded, status, VALUE, count)?;
            self.project_rows(
                entries.project8,
                out,
                encoded,
                workspace.row(Plane::Y, 0),
                VALUE,
                INPUT,
                count,
                outer,
                INPUT,
                PROJECT_ROWS_QUANT,
                "GDN chunk output projection",
            )?;
            self.read_chunk(status, count)
        }
    }

    /// SAFETY: current context, live spans of at least `batch` rows each.
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode(
        &mut self,
        entries: Entries,
        format: Format,
        input: CUdeviceptr,
        encoded: CUdeviceptr,
        status: CUdeviceptr,
        width: usize,
        batch: usize,
    ) -> Result<usize, String> {
        let (function, values, block_bytes, name) = match format {
            Format::K => (entries.encode_k, 256, 292, "GDN chunk Q8_K encode"),
            Format::Q8 => (entries.encode8, 32, 34, "GDN chunk Q8_0 encode"),
        };
        if !width.is_multiple_of(values) {
            return Err(format!(
                "GDN chunk encode width {width} is not {values}-aligned"
            ));
        }
        let blocks = width / values;
        let stride = blocks * block_bytes;
        // Dense rows: the encoder writes the stride the projection reads.
        let mut arguments = [
            input,
            encoded,
            width as u64,
            batch as u64,
            width as u64,
            stride as u64,
            status,
        ];
        // SAFETY: the entry's own parameter order and a grid covering every row.
        unsafe {
            self.launch_2d(
                function,
                (blocks, batch),
                ENCODE_BLOCK,
                &mut arguments,
                name,
            )?;
        }
        Ok(stride)
    }

    /// SAFETY: current context, live operand spans and matching entry.
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_rows(
        &mut self,
        function: CUfunction,
        weight: CUdeviceptr,
        input: CUdeviceptr,
        output: CUdeviceptr,
        width: usize,
        rows: usize,
        batch: usize,
        input_stride_bytes: usize,
        output_stride_words: usize,
        block_rows: usize,
        name: &str,
    ) -> Result<(), String> {
        let mut arguments = [
            weight,
            input,
            output,
            width as u64,
            rows as u64,
            batch as u64,
            input_stride_bytes as u64,
            output_stride_words as u64,
        ];
        // SAFETY: the entry's own parameter order and a grid covering every
        // output row of every position.
        unsafe {
            self.launch_2d(
                function,
                (rows.div_ceil(block_rows), batch.div_ceil(PROJECT_TOKENS)),
                PROJECT_BLOCK,
                &mut arguments,
                name,
            )
        }
    }

    /// SAFETY: current context with the chunk's queued output and status.
    unsafe fn read_chunk(
        &mut self,
        status: CUdeviceptr,
        count: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let d = &self.driver;
        let mut packet = vec![0.0f32; STATUS_PAD + count * INPUT];
        // SAFETY: `Status` directly precedes `Y`, so this read covers the status
        // word and every output row without leaving the reservation.
        unsafe {
            check((d.ctx_synchronize)(), "GDN finish chunk")?;
            check(
                (d.memcpy_d_to_h)(packet.as_mut_ptr().cast(), status, packet.len() * 4),
                "GDN chunk read output and status",
            )?;
        }
        self.stats.d2h_bytes += (packet.len() * 4) as u64;
        let bad = packet[0].to_bits();
        if bad != 0 {
            return Err(format!("GPU GDN numeric error ({bad:#x})"));
        }
        let (_, output) = packet.split_at_mut(STATUS_PAD);
        if !output.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU GDN projection".into());
        }
        Ok(output.chunks_exact(INPUT).map(<[f32]>::to_vec).collect())
    }
}

impl Entries {
    fn for_format(&self, format: Format) -> CUfunction {
        match format {
            Format::K => self.project_k,
            Format::Q8 => self.project8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes one position adds: every plane's row but the shared status pair.
    fn row_total() -> usize {
        Plane::ALL
            .into_iter()
            .filter(|plane| !matches!(plane, Plane::Status))
            .map(row_bytes)
            .sum()
    }

    #[test]
    fn planes_stay_inside_the_reservation() {
        for capacity in [1, 2, 17, CAPACITY] {
            let bytes = Workspace::bytes(capacity);
            let offsets = offsets(capacity);
            let mut end = 0;
            for (at, plane) in Plane::ALL.into_iter().enumerate() {
                let offset = offsets[at];
                assert_eq!(offset, align(offset), "{plane:?} must be {ALIGN}-aligned");
                assert!(offset >= end, "{plane:?} overlaps the plane before it");
                // The last row of every plane ends inside the reservation.
                assert!(
                    offset + plane_bytes(plane, capacity) <= bytes,
                    "{plane:?} leaves the reservation"
                );
                end = offset + plane_bytes(plane, capacity);
            }
            assert_eq!(bytes, align(end));
        }
    }

    #[test]
    fn a_reservation_grows_with_its_capacity() {
        // The eval's chunk bound is what a reserved extent is sized by, and the
        // per-position planes make that one row of each plane per position.
        let mut last = 0;
        for capacity in 1..=CAPACITY {
            let bytes = Workspace::bytes(capacity);
            assert!(bytes > last, "{capacity} rows must need more room");
            assert!(bytes <= bytes_of_rows(capacity), "{capacity} rows overrun");
            last = bytes;
        }
        assert!(Workspace::bytes(CAPACITY) >= CAPACITY * row_total());
        // Slack per plane is alignment only, so the whole reservation stays
        // inside a fixed budget an admission can compare with free memory.
        assert!(Workspace::bytes(CAPACITY) < 96 << 20);
    }

    /// One row of each plane per position, plus a waste bound for `capacity`.
    fn bytes_of_rows(capacity: usize) -> usize {
        capacity * row_total() + PLANES * ALIGN
    }

    #[test]
    fn the_status_pad_is_a_single_shared_pair() {
        for capacity in [1, 2, CAPACITY] {
            let offsets = offsets(capacity);
            let status = Plane::Status as usize;
            // The readback reads the status word and every output row as one
            // packet, so the pad never grows with the chunk.
            assert_eq!(
                offsets[Plane::Y as usize],
                offsets[status] + row_bytes(Plane::Status)
            );
        }
    }

    #[test]
    fn every_encoded_format_fits_the_encoded_plane() {
        // One plane serves both inner formats and the Q8_0 output row, so every
        // encoder's dense row has to fit the resident scratch's extent.
        for (width, values, block) in [
            (INPUT, 256usize, 292usize),
            (INPUT, 32, 34),
            (VALUE, 32, 34),
        ] {
            assert!(
                width.is_multiple_of(values),
                "{width} is not {values} blocks"
            );
            let encoded = width / values * block;
            assert!(encoded <= ENC, "{width}/{values} needs {encoded} of {ENC}");
        }
    }

    #[test]
    fn rows_are_addressed_from_the_reservation() {
        // Offsets are pure arithmetic, so the layout is checked without a card.
        let workspace = Workspace::new(0x1000, 3);
        assert_eq!(workspace.capacity(), 3);
        assert_eq!(workspace.row(Plane::X, 0), 0x1000);
        assert_eq!(workspace.row(Plane::X, 1), 0x1000 + (INPUT * 4) as u64);
        assert_ne!(
            workspace.row(Plane::Alpha, 2),
            workspace.row(Plane::Beta, 2)
        );
        // The status pad sits directly before the output rows: that adjacency is
        // what makes one readback cover both.
        assert_eq!(
            workspace.row(Plane::Status, 0) + (STATUS_PAD * 4) as u64,
            workspace.row(Plane::Y, 0)
        );
        let operands = workspace.staged(2);
        assert_eq!(operands.qkv, workspace.row(Plane::Qkv, 2));
        assert_eq!(operands.gated, workspace.row(Plane::Gated, 2));
        assert_eq!(operands.status, workspace.row(Plane::Status, 0));
    }

    #[test]
    #[should_panic(expected = "chunk row outside the reservation")]
    fn a_row_outside_the_reservation_is_a_bug() {
        Workspace::new(0x1000, 3).row(Plane::Y, 3);
    }

    #[test]
    fn the_launch_grids_cover_every_row_and_position() {
        // A short CTA grid would leave output rows unwritten, so the host's rule
        // is checked against the published tile geometry instead of by eye.
        let grid = |rows: usize, block_rows: usize, batch: usize| {
            (rows.div_ceil(block_rows), batch.div_ceil(PROJECT_TOKENS))
        };
        assert_eq!(grid(CHANNELS, PROJECT_ROWS_QUANT, 1), (320, 1));
        assert_eq!(grid(CHANNELS, PROJECT_ROWS_QUANT, 8), (320, 1));
        assert_eq!(grid(CHANNELS, PROJECT_ROWS_QUANT, 9), (320, 2));
        assert_eq!(grid(VALUE, PROJECT_ROWS_F32, 3), (768, 1));
        assert_eq!(grid(INPUT, PROJECT_ROWS_QUANT, CAPACITY), (80, 64));
        // Encoders tile the width and take one CTA row per position.
        assert_eq!((INPUT / 256, 5), (10, 5));
        assert_eq!((VALUE / 32, 5), (192, 5));
    }
}
