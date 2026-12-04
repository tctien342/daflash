//! MOD-05/LOD-02: pinned split 1 streamed once into two owned device arenas.
//!
//! `Qwen4Upload::load` retains the split-1 descriptor, reads it once in aligned
//! waves through the shared direct-descriptor seam, and places every backbone
//! tensor: `token_embd.weight` and layers `0..cut` on `cards[0]`, layers
//! `cut..=40` (40 target blocks plus the built-in MTP draft) and the four output
//! globals on `cards[1]`, at the byte-balanced cut.
//!
//! Nothing is published until every tensor received exactly its payload bytes,
//! EOF still reports the pinned length, the retained inode is still the same
//! asset, and — for `load` — the SHA-256 of the whole stream (inter-tensor
//! padding included) matches the pin. `load_trusted` is the same stream for an
//! asset whose bytes the caller already verified: it hashes nothing and states
//! that in its safety contract. Layout comes from `loader::parse_header` and the
//! split marker is checked here; model geometry stays with the model owner, so
//! the parsed index is reported back unvalidated.
//!
//! Two portable pinned staging buffers make one wave's copies overlap the next
//! wave's reads: the first buffer is enqueued on both cards' own streams, the
//! next wave fills the second one while those copies run, the streams that
//! consumed the first are fenced before it is filled again, and both buffers
//! live until the last copy is confirmed. Every read is a direct read of four
//! 16 MiB lanes per buffer, drained through one io_uring wave with every
//! completion consumed; there is no buffered fallback and no panel of sync
//! copies left to hide an unaligned or short read.
//!
//! Ownership is one context, one stream and one arena per card, plus the two
//! staging buffers in card 0's context. Each allocation is stored the moment the
//! driver reports it, so a failed load fences, frees what it created and
//! releases both contexts beside the primary error. A copy or read whose
//! completion cannot be confirmed is never freed under: the buffer, arena or
//! context that might still be in use is retained instead, and a ring wave that
//! cannot account for its own submission stops the process rather than return.
//!
//! The streamed-staging shape follows llama.cpp `74e7f4465`
//! `src/llama-model-loader.cpp` (MIT, the ggml authors); the ring wave discipline
//! follows this crate's `loader::ple_io` lane. No code is copied here.

use super::{CUdeviceptr, Failure, HEADROOM, MixerContext, check, free_bytes, reserve, scoped};
use crate::{
    loader::{parse_header, ple_io::linux::DirectFile},
    manifest::{DType, ShardIndex, TensorInfo, Value},
};
use io_uring::{opcode, types};
use libc::{c_uint, c_void};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
    ptr,
    rc::Rc,
    time::{Duration, Instant},
};

/// The pinned first split of `Qwen4-35B-A3B-UD-Q4_K_XL` (`docs/qwen4.md`).
const SPLIT1_BYTES: u64 = 24_719_106_144;
const SPLIT1_SHA256: &str = "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8";

/// The marker this split must carry: one architecture, split 0 of a two-file
/// pack declaring 912 tensors, of which this file holds 911.
const ARCHITECTURE: &str = "qwen4exp";
const SPLIT_NO: u64 = 0;
const SPLIT_COUNT: u64 = 2;
const PACK_TENSORS: i64 = 912;
const SPLIT1_TENSORS: usize = 911;

/// Target layers 0-39 followed by the built-in MTP draft block, block 40.
const LAYERS: usize = 41;

/// One staging buffer's bytes: `loader::parse_header`'s header cap, so the first
/// wave always carries the whole header, and a multiple of any per-inode direct
/// alignment the seam accepts (at most 1 MiB).
const CHUNK_BYTES: usize = 64 << 20;

/// Staging buffers, one holding the wave whose copies are in flight while the
/// other is filled.
const BUFFERS: usize = 2;

/// Fewest lanes one wave is cut into, and the smallest lane a wave may carry.
/// The span is `CHUNK_BYTES / LANES` rounded down to a multiple of both the
/// inode's file alignment and its staging alignment, so a 4 KiB-granular inode
/// gets four 16 MiB lanes and the last lane of a wave may be shorter.
const LANES: usize = 4;
const MIN_SPAN: usize = 8 << 20;

/// Ring entries: one wave, plus room for a submission the kernel has accepted.
const RING_ENTRIES: u32 = 16;

/// Tensor starts are pinned to this many bytes in the arena. It covers every
/// stored dtype's block alignment, so a kernel may assume it.
const TENSOR_ALIGN: usize = 256;

/// `CU_MEMHOSTALLOC_PORTABLE`: the staging buffers are usable from both cards'
/// contexts. Not write-combined, because this path only reads from them.
const PORTABLE: c_uint = 1;

/// `CU_STREAM_NON_BLOCKING`: each card's copies run on their own stream instead
/// of serializing against the legacy default stream of a caller sharing the
/// context.
const NON_BLOCKING: c_uint = 1;

/// Split-1 globals: the embedding stays with the first card, the vocabulary
/// head and the final hyper-connection mixer with the second.
const TOKEN_EMBEDDING: &str = "token_embd.weight";
const OUTPUT_GLOBALS: [&str; 4] = [
    "output.weight",
    "output_hc_down.weight",
    "output_hc_up.weight",
    "output_hc_norm.weight",
];

/// One placed tensor as the residency reports it.
#[derive(Debug)]
pub(crate) struct Placed {
    pub(crate) name: String,
    pub(crate) dtype: DType,
    /// Index into the `cards` array `load` was given.
    pub(crate) card: usize,
    /// Exact tensor payload bytes placed on that card.
    pub(crate) payload: u64,
    /// Raw, non-owning device address of `payload` bytes. Valid only while this
    /// residency is alive and the matching card's context is current; the arena
    /// is never rewritten, grown or evicted, so the address never moves.
    pub(crate) device: CUdeviceptr,
}

/// Where a streamed load spent its time. The whole span from the first open to
/// the last release is `load_duration`; these two split it for diagnosis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Timings {
    /// Time inside the ring waves: the direct reads that filled the staging
    /// buffers.
    pub(crate) read: Duration,
    /// Time waiting for the copies that consumed a staging buffer, which is also
    /// the only thing that makes that buffer readable again.
    pub(crate) fence: Duration,
}

/// A verified, resident split 1: two contexts, two streams, two owned arenas and
/// the attested index its placement was computed from.
pub(crate) struct Qwen4Upload {
    index: ShardIndex,
    placed: Vec<Placed>,
    cut: usize,
    duration: Duration,
    timings: Timings,
    owner: Owner,
}

impl Qwen4Upload {
    /// Stream, verify and place pinned split 1 on two approved cards.
    ///
    /// `cards[0]` takes `token_embd.weight`, `cards[1]` the four output
    /// globals. The caller approves both UUIDs and decides that the pinned
    /// digest is the artifact it wants.
    pub(crate) fn load(path: &Path, cards: [[u8; 16]; 2]) -> Result<Self, String> {
        Self::open(path, cards, Proof::Pinned)
    }

    /// The same stream and placement for an asset the caller has already
    /// verified byte for byte, without hashing it again.
    ///
    /// # Safety
    ///
    /// The caller states both properties this function cannot check and does not
    /// authenticate:
    ///
    /// - the bytes at `path` are the pinned split 1: exactly `SPLIT1_BYTES`
    ///   long, `SPLIT1_SHA256`, architecture `qwen4exp`, split 0 of 2, 911
    ///   descriptors;
    /// - the file is stable and immutable for the whole life of this residency.
    ///   The inode comparison before and after the stream only reports a change
    ///   it can observe; it proves nothing about the bytes.
    ///
    /// Unverified bytes published here become resident weights: every later
    /// kernel reads them as the model, so a wrong asset yields wrong logits
    /// silently instead of an error.
    pub(crate) unsafe fn load_trusted(path: &Path, cards: [[u8; 16]; 2]) -> Result<Self, String> {
        Self::open(path, cards, Proof::Trusted)
    }

    fn open(path: &Path, cards: [[u8; 16]; 2], proof: Proof) -> Result<Self, String> {
        let started = Instant::now();
        if cards[0] == cards[1] {
            return Err("split 1 needs two distinct cards".to_owned());
        }
        let file = retain(path)?;
        let direct = DirectFile::open_same_inode(&file)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .ok_or_else(|| format!("{}: no direct descriptor for split 1", path.display()))?;
        let chunk = Chunk::new(&direct)?;
        let mut owner = Owner::open(&cards)?;
        let (index, placed, cut) = match stage(&mut owner, &file, &direct, &chunk, proof) {
            Ok(staged) => staged,
            Err(error) => return Err(join(error, owner.retire())),
        };
        Ok(Self {
            index,
            placed,
            cut,
            duration: started.elapsed(),
            timings: owner.timings(),
            owner,
        })
    }

    /// The parsed header this residency was placed from: ranges, names, dtypes
    /// and the split marker, not model geometry.
    pub(crate) fn index(&self) -> &ShardIndex {
        &self.index
    }

    /// The first layer block placed on the second card.
    pub(crate) fn layer_cut(&self) -> usize {
        self.cut
    }

    /// Every placed tensor, in ascending file-offset order.
    pub(crate) fn tensors(&self) -> &[Placed] {
        &self.placed
    }

    pub(crate) fn tensor(&self, name: &str) -> Option<&Placed> {
        self.placed.iter().find(|placed| placed.name == name)
    }

    /// The card's live context, for a caller that opens its module under the
    /// same context the arena belongs to.
    pub(crate) fn context(&self, card: usize) -> Option<&Rc<MixerContext>> {
        self.owner
            .cards
            .get(card)?
            .as_ref()
            .map(|card| &card.context)
    }

    pub(crate) fn load_duration(&self) -> Duration {
        self.duration
    }

    /// The read and fence halves of `load_duration`.
    pub(crate) fn timings(&self) -> Timings {
        self.timings
    }

    /// The card's free bytes, read in that card's own context. Test-only: it is
    /// the QA probe for what a residency left behind.
    #[cfg(test)]
    pub(crate) fn free_bytes(&self, card: usize) -> Result<usize, String> {
        let card = self
            .owner
            .cards
            .get(card)
            .and_then(|card| card.as_ref())
            .ok_or_else(|| format!("split 1 lost its card {card}"))?;
        let driver = card.context.driver();
        // Safety: this thread owns the card's context lease and only reads its
        // free-byte count.
        unsafe { scoped(&driver, card.context.raw(), || super::free_bytes(&driver)) }
    }

    /// Test-only: take `bytes` on `card`, run `observe` with that reservation
    /// resident and no context current on this thread, then free it in the
    /// owning context. The reservation is owned from the moment the driver
    /// reports it, so a failed `observe` still frees it.
    #[cfg(test)]
    pub(crate) fn with_reserved(
        &self,
        card: usize,
        bytes: usize,
        observe: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let card = self
            .owner
            .cards
            .get(card)
            .and_then(|card| card.as_ref())
            .ok_or_else(|| format!("split 1 lost its card {card}"))?;
        let driver = card.context.driver();
        let raw = card.context.raw();
        let mut reserved: CUdeviceptr = 0;
        // Safety: this thread owns the card's context lease; the reservation is
        // freed below in the same context, before this function returns.
        let allocated = unsafe {
            scoped(&driver, raw, || {
                reserved = reserve(&driver, bytes).map_err(Failure::into_message)?;
                Ok(())
            })
        };
        // The probe runs with the context left, so it may query either card.
        let observed = match allocated {
            Ok(()) => observe(),
            Err(error) => Err(error),
        };
        let freed = match reserved {
            0 => Ok(()),
            address => {
                // Safety: as above; free takes this context's own allocation.
                unsafe {
                    scoped(&driver, raw, || {
                        check((driver.mem_free)(address), "free split-1 QA reservation")
                    })
                }
            }
        };
        match observed {
            Ok(()) => freed,
            Err(error) => Err(join(error, freed)),
        }
    }

    /// Synchronous readback of one named tensor's byte range, for a caller that
    /// compares placed bytes with its own reference.
    #[cfg(test)]
    pub(crate) fn read_back(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        let placed = self
            .tensor(name)
            .ok_or_else(|| format!("split 1 has no tensor {name:?}"))?;
        let address = offset
            .checked_add(dst.len() as u64)
            .filter(|end| *end <= placed.payload)
            .and_then(|_| placed.device.checked_add(offset))
            .ok_or_else(|| {
                format!(
                    "read of {} bytes at {offset} leaves {name:?}, which holds {} bytes",
                    dst.len(),
                    placed.payload
                )
            })?;
        if dst.is_empty() {
            return Ok(());
        }
        let card = self
            .owner
            .cards
            .get(placed.card)
            .and_then(|card| card.as_ref())
            .ok_or_else(|| format!("split 1 lost its card {}", placed.card))?;
        let driver = card.context.driver();
        // Safety: this thread owns the card's context lease, the request stayed
        // inside the tensor's span of its live arena, and no copy into it is in
        // flight (a load fences every stream before it publishes).
        unsafe {
            scoped(&driver, card.context.raw(), || {
                check(
                    (driver.memcpy_d_to_h)(dst.as_mut_ptr().cast(), address, dst.len()),
                    "read back split-1 tensor",
                )
            })
        }
    }
}

/// What a load must prove about the stream before anything is published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proof {
    /// The pinned digest: the whole stream is hashed and compared.
    Pinned,
    /// The caller already verified these bytes, so no digest is computed here.
    Trusted,
}

/// One inode's identity and version stamps. A stream is one asset only if they
/// are the same before and after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity {
    device: u64,
    inode: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Identity {
    fn read(file: &File) -> Result<Self, String> {
        let meta = file
            .metadata()
            .map_err(|error| format!("split 1 identity: {error}"))?;
        Ok(Self {
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        })
    }
}

/// One wave's geometry, from the retained inode's own direct contract.
struct Chunk {
    /// Logical bytes one staging buffer carries.
    bytes: usize,
    /// File-offset and length alignment one direct read requires.
    offset: u64,
    /// Staging pointer alignment one direct read requires.
    memory: usize,
    /// Bytes one lane of a wave carries, a multiple of `offset`.
    span: usize,
    /// Lanes a full wave is cut into.
    lanes: usize,
}

impl Chunk {
    fn new(direct: &DirectFile) -> Result<Self, String> {
        Self::geometry(
            CHUNK_BYTES,
            direct.offset_alignment(),
            direct.memory_alignment(),
        )
    }

    /// One staging buffer of `bytes` at an inode that requires `offset` file and
    /// length alignment and `memory` staging alignment.
    fn geometry(bytes: usize, offset: u64, memory: usize) -> Result<Self, String> {
        if offset == 0 || offset > bytes as u64 || !memory.is_power_of_two() {
            return Err(format!(
                "split 1 inode reports an unusable direct alignment: offset {offset}, memory {memory}"
            ));
        }
        let bytes = bytes - bytes % offset as usize;
        if bytes == 0 {
            return Err("split 1 staging length is zero".to_owned());
        }
        // A lane starts at a multiple of the span and its request is a multiple
        // of the file alignment, so the span has to satisfy both contracts: only
        // then is every lane destination memory-aligned and every submitted
        // length offset-aligned.
        let step = lcm(offset as usize, memory);
        let span = align_down(bytes / LANES, step);
        if span < MIN_SPAN || span > bytes / LANES {
            return Err(format!(
                "split 1 inode alignment {offset}/{memory} leaves {span} bytes per lane, \
                 and a wave needs {MIN_SPAN}..{} bytes per lane",
                bytes / LANES
            ));
        }
        let lanes = bytes.div_ceil(span);
        Ok(Self {
            bytes,
            offset,
            memory,
            span,
            lanes,
        })
    }

    /// Logical bytes wanted and the aligned request that fetches them. The read
    /// past the last full buffer is rounded up and answers with the short
    /// remainder.
    fn request(&self, at: u64) -> Result<(usize, usize), String> {
        let remaining = SPLIT1_BYTES
            .checked_sub(at)
            .ok_or_else(|| format!("split 1 read at {at} starts past its {SPLIT1_BYTES} bytes"))?;
        let want = remaining.min(self.bytes as u64);
        let request = want.div_ceil(self.offset) * self.offset;
        let request = usize::try_from(request).map_err(|_| "split 1 read length overflows")?;
        if want == 0 {
            return Err(format!("split 1 read at {at} has nothing left to fetch"));
        }
        if request > self.bytes {
            return Err(format!(
                "split 1 read at {at} rounds up to {request} bytes, past the {}-byte staging",
                self.bytes
            ));
        }
        Ok((want as usize, request))
    }

    /// The lanes that fill one staging buffer from file offset `at`: `span`
    /// bytes each and aligned to the inode, the last one cut at the logical EOF
    /// so a short file is an error rather than a quietly smaller wave.
    fn wave(&self, at: u64) -> Result<(usize, Vec<Request>), String> {
        let (want, _) = self.request(at)?;
        let mut lanes = Vec::with_capacity(self.lanes);
        let mut done = 0usize;
        while done < want {
            let take = (want - done).min(self.span);
            let length = align_up_to(take, self.offset as usize);
            lanes.push(Request {
                file: at + done as u64,
                dst: done,
                want: take,
                length,
            });
            done += take;
        }
        Ok((want, lanes))
    }
}

/// One direct read of a wave: where it starts in the file and in the staging
/// buffer, the logical bytes it must return and the aligned length it asks for.
#[derive(Debug)]
struct Request {
    file: u64,
    dst: usize,
    want: usize,
    length: usize,
}

/// Whether this lane is a legal direct read of its staging buffer. This path
/// hands the kernel an SQE directly instead of going through
/// `DirectFile::read_at`, so the inode's own contract is enforced here: the file
/// offset and the submitted length are multiples of its file alignment, the
/// destination is staging-aligned, and the whole request stays inside the
/// buffer.
fn aligned(chunk: &Chunk, lane: &Request) -> bool {
    lane.length != 0
        && (lane.length as u64).is_multiple_of(chunk.offset)
        && lane.file.is_multiple_of(chunk.offset)
        && lane.dst.is_multiple_of(chunk.memory)
        && lane
            .dst
            .checked_add(lane.length)
            .is_some_and(|end| end <= chunk.bytes)
}

/// The largest multiple of `offset` that is at most `value`.
fn align_down(value: usize, offset: usize) -> usize {
    value / offset * offset
}

/// The smallest multiple of `offset` that is at least `value`.
fn align_up_to(value: usize, offset: usize) -> usize {
    value.div_ceil(offset) * offset
}

/// The least common multiple of two non-zero sizes, or `value` when the product
/// would overflow (which `geometry` then refuses as an unusable alignment).
fn lcm(offset: usize, memory: usize) -> usize {
    offset
        .checked_div(gcd(offset, memory))
        .and_then(|factor| factor.checked_mul(memory))
        .unwrap_or(usize::MAX)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The placement one checked index implies.
struct Plan {
    /// In ascending file-offset order, which is the order a stream meets them.
    slots: Vec<Slot>,
    /// Arena bytes per card, after the last tensor's checked offset.
    arenas: [usize; 2],
    cut: usize,
}

struct Slot {
    name: String,
    dtype: DType,
    card: usize,
    /// Absolute file offset of the payload.
    file: u64,
    payload: u64,
    /// Offset inside the card's arena; `TENSOR_ALIGN`-aligned.
    arena: u64,
}

/// What a load accounts for as it streams.
struct Tally {
    /// The running digest, or nothing when the caller already verified the
    /// bytes.
    digest: Option<Sha256>,
    /// Bytes each slot received so far, in file order.
    received: Vec<u64>,
    /// First slot that may still be met by a later wave.
    next: usize,
}

impl Tally {
    fn new(plan: &Plan, proof: Proof) -> Self {
        Self {
            digest: match proof {
                Proof::Pinned => Some(Sha256::new()),
                Proof::Trusted => None,
            },
            received: vec![0u64; plan.slots.len()],
            next: 0,
        }
    }
}

/// Which group of split 1 a descriptor belongs to.
#[derive(Debug, PartialEq, Eq)]
enum Group {
    Embedding,
    Layer(usize),
    Output,
}

fn group(name: &str) -> Result<Group, String> {
    if name == TOKEN_EMBEDDING {
        return Ok(Group::Embedding);
    }
    if OUTPUT_GLOBALS.contains(&name) {
        return Ok(Group::Output);
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((block, suffix)) = rest.split_once('.')
        && let Ok(layer) = block.parse::<usize>()
        && layer < LAYERS
        && !suffix.is_empty()
    {
        return Ok(Group::Layer(layer));
    }
    Err(format!("tensor {name:?} belongs to no split-1 group"))
}

/// Classify every descriptor, pick the byte-balanced layer cut and lay both
/// arenas out. A descriptor no group claims fails the load instead of being
/// dropped silently.
fn plan(index: &ShardIndex) -> Result<Plan, String> {
    if index.tensors.len() != SPLIT1_TENSORS {
        return Err(format!(
            "split 1 carries {} descriptors, expected {SPLIT1_TENSORS}",
            index.tensors.len()
        ));
    }
    let mut layers = [0u64; LAYERS];
    let mut embedding = 0u64;
    let mut output = 0u64;
    for tensor in &index.tensors {
        let bytes = payload(tensor);
        match group(&tensor.name)? {
            Group::Embedding => embedding = add(embedding, bytes, &tensor.name)?,
            Group::Layer(layer) => layers[layer] = add(layers[layer], bytes, &tensor.name)?,
            Group::Output => output = add(output, bytes, &tensor.name)?,
        }
    }
    let cut = balanced_cut(&layers, embedding, output)?;
    let mut slots = Vec::with_capacity(index.tensors.len());
    let mut arenas = [0u64; 2];
    for tensor in &index.tensors {
        let bytes = payload(tensor);
        let card = match group(&tensor.name)? {
            Group::Embedding => 0,
            Group::Output => 1,
            Group::Layer(layer) if layer < cut => 0,
            Group::Layer(_) => 1,
        };
        let arena = align_up(arenas[card], &tensor.name)?;
        arenas[card] = add(arena, bytes, &tensor.name)?;
        slots.push(Slot {
            name: tensor.name.clone(),
            dtype: tensor.dtype,
            card,
            file: tensor.range.start as u64,
            payload: bytes,
            arena,
        });
    }
    slots.sort_unstable_by_key(|slot| slot.file);
    for pair in slots.windows(2) {
        if pair[0].file + pair[0].payload > pair[1].file {
            return Err(format!(
                "split 1 tensors {:?} and {:?} overlap",
                pair[0].name, pair[1].name
            ));
        }
    }
    let mut bytes = [0usize; 2];
    for (card, total) in arenas.into_iter().enumerate() {
        if total == 0 {
            return Err(format!("split 1 places no tensor on card {card}"));
        }
        bytes[card] = usize::try_from(total).map_err(|_| "split-1 arena does not fit usize")?;
    }
    Ok(Plan {
        slots,
        arenas: bytes,
        cut,
    })
}

/// The cut leaving the heavier card as light as possible: smallest maximum,
/// then smallest imbalance, then the lowest cut.
fn balanced_cut(layers: &[u64], embedding: u64, output: u64) -> Result<usize, String> {
    let mut best: Option<(u64, u64, usize)> = None;
    let mut first = embedding;
    for cut in 0..=LAYERS {
        let second = output
            .checked_add(layers[cut..].iter().sum::<u64>())
            .ok_or("split 1 output globals overflow their card")?;
        if first != 0 {
            let candidate = (first.max(second), first.abs_diff(second), cut);
            if best.is_none_or(|best| (candidate.0, candidate.1) < (best.0, best.1)) {
                best = Some(candidate);
            }
        }
        if let Some(&bytes) = layers.get(cut) {
            first = first
                .checked_add(bytes)
                .ok_or("split 1 layer bytes overflow the first card")?;
        }
    }
    best.map(|best| best.2)
        .ok_or_else(|| "split 1 has no layer to place".to_owned())
}

fn payload(tensor: &TensorInfo) -> u64 {
    (tensor.range.end - tensor.range.start) as u64
}

fn add(total: u64, bytes: u64, name: &str) -> Result<u64, String> {
    total
        .checked_add(bytes)
        .ok_or_else(|| format!("tensor {name:?} overflows its card"))
}

fn align_up(value: u64, name: &str) -> Result<u64, String> {
    value
        .checked_add(TENSOR_ALIGN as u64 - 1)
        .map(|value| value / TENSOR_ALIGN as u64 * TENSOR_ALIGN as u64)
        .ok_or_else(|| format!("tensor {name:?} overflows its arena"))
}

/// The split marker this upload refuses to place a file without.
fn marker(index: &ShardIndex) -> Result<(), String> {
    match index.metadata.get("general.architecture") {
        Some(Value::Text(name)) if name == ARCHITECTURE => {}
        Some(other) => {
            return Err(format!(
                "split 1 architecture is {other:?}, not '{ARCHITECTURE}'"
            ));
        }
        None => return Err("split 1 has no general.architecture".to_owned()),
    }
    match uint(index, "split.no")? {
        SPLIT_NO => {}
        no => return Err(format!("split 1 declares split.no {no}")),
    }
    match uint(index, "split.count")? {
        SPLIT_COUNT => {}
        count => return Err(format!("split 1 declares split.count {count}")),
    }
    let declared = match index.metadata.get("split.tensors.count") {
        Some(Value::Int(declared)) => *declared,
        Some(other) => {
            return Err(format!(
                "split 1 split.tensors.count is {other:?}, not an int"
            ));
        }
        None => return Err("split 1 has no split.tensors.count".to_owned()),
    };
    if declared != PACK_TENSORS {
        return Err(format!(
            "split 1 declares {declared} pack tensors, expected {PACK_TENSORS}"
        ));
    }
    Ok(())
}

fn uint(index: &ShardIndex, key: &str) -> Result<u64, String> {
    match index.metadata.get(key) {
        Some(Value::Uint(value)) => Ok(*value),
        Some(other) => Err(format!("split 1 {key} is {other:?}, not a uint")),
        None => Err(format!("split 1 has no {key}")),
    }
}

/// Retain the caller's file by descriptor: a regular file of exactly the pinned
/// length, opened without following a final symlink. A later truncation,
/// replacement or rewrite is rechecked before publication, not assumed away.
fn retain(path: &Path) -> Result<File, String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a regular file", path.display()));
    }
    if meta.len() != SPLIT1_BYTES {
        return Err(format!(
            "{}: {} bytes, split 1 is {SPLIT1_BYTES}",
            path.display(),
            meta.len()
        ));
    }
    Ok(file)
}

/// Read, verify and place the whole stream. Nothing outside this call is
/// visible until every check below passed.
fn stage(
    owner: &mut Owner,
    file: &File,
    direct: &DirectFile,
    chunk: &Chunk,
    proof: Proof,
) -> Result<(ShardIndex, Vec<Placed>, usize), String> {
    let identity = Identity::read(file)?;
    owner.attach(chunk)?;
    // The first wave carries the header, and its exact bytes are both parsed and
    // placed: no second read of offset 0, and no index of unread bytes.
    let mut buffer = 0usize;
    let mut at = 0u64;
    let head = owner.fill(direct, chunk, at, buffer)?;
    let index = parse_header(owner.staged(buffer, head)?, SPLIT1_BYTES)?;
    marker(&index)?;
    let plan = plan(&index)?;
    for (card, bytes) in plan.arenas.iter().enumerate() {
        owner
            .cards
            .get_mut(card)
            .and_then(|card| card.as_mut())
            .ok_or_else(|| format!("split 1 lost its card {card}"))?
            .allocate(*bytes)?;
    }

    let mut tally = Tally::new(&plan, proof);
    let mut length = head;
    loop {
        owner.enqueue(buffer, at, length, &plan, &mut tally)?;
        at += length as u64;
        if at == SPLIT1_BYTES {
            break;
        }
        // The next wave fills the other buffer while these copies read this one;
        // the streams that consumed this buffer are fenced before it is filled
        // again.
        let next = 1 - buffer;
        length = owner.fill(direct, chunk, at, next)?;
        owner.fence()?;
        buffer = next;
    }
    // The last wave's copies are fenced once, by the cleanup that frees the
    // staging buffers they read: `release_stage` owns that terminal fence.

    for (slot, bytes) in plan.slots.iter().zip(&tally.received) {
        if *bytes != slot.payload {
            return Err(format!(
                "tensor {:?} received {bytes} of {} bytes",
                slot.name, slot.payload
            ));
        }
    }
    let after = Identity::read(file)?;
    if after != identity {
        return Err(format!(
            "split 1 inode changed during the stream: {identity:?} -> {after:?}"
        ));
    }
    if let Some(digest) = tally.digest
        && format!("{:x}", digest.finalize()) != SPLIT1_SHA256
    {
        return Err("split 1 does not match the pinned SHA-256".to_owned());
    }
    owner.release_stage()?;

    let mut placed = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        let card = owner.cards[slot.card]
            .as_ref()
            .ok_or_else(|| format!("split 1 lost its card {}", slot.card))?;
        let device = card
            .arena
            .checked_add(slot.arena)
            .ok_or_else(|| format!("tensor {:?} device span overflows", slot.name))?;
        placed.push(Placed {
            name: slot.name.clone(),
            dtype: slot.dtype,
            card: slot.card,
            payload: slot.payload,
            device,
        });
    }
    Ok((index, placed, plan.cut))
}

/// Combines a load error with the outcome of its cleanup.
fn join(error: String, cleanup: Result<(), String>) -> String {
    match cleanup {
        Ok(()) => error,
        Err(cleanup) => format!("{error}; {cleanup}"),
    }
}

/// Both cards' contexts and streams, the two staging buffers, the ring that
/// fills them and the arenas this load allocated. Every allocation is stored
/// here as soon as the driver reports it, so a failed context leave retires it
/// instead of leaking it.
struct Owner {
    cards: [Option<Card>; 2],
    pins: [Option<Pin>; BUFFERS],
    ring: Option<io_uring::IoUring>,
    /// Time inside the ring waves and time waiting for copies; both are
    /// diagnosis only and are reported through `Timings`.
    read_time: Duration,
    fence_time: Duration,
}

impl Drop for Owner {
    fn drop(&mut self) {
        // A panic, an unwound load or an omitted retirement takes the same path.
        let _ = self.retire();
    }
}

impl Owner {
    fn open(cards: &[[u8; 16]; 2]) -> Result<Self, String> {
        let mut owner = Self {
            cards: [None, None],
            pins: [None, None],
            ring: None,
            read_time: Duration::ZERO,
            fence_time: Duration::ZERO,
        };
        for (index, uuid) in cards.iter().enumerate() {
            match Card::open(*uuid) {
                Ok(card) => owner.cards[index] = Some(card),
                Err(error) => return Err(join(error, owner.retire())),
            }
        }
        Ok(owner)
    }

    fn timings(&self) -> Timings {
        Timings {
            read: self.read_time,
            fence: self.fence_time,
        }
    }

    /// Take the ring that fills the staging buffers and the buffers themselves,
    /// both portable in card 0's context.
    fn attach(&mut self, chunk: &Chunk) -> Result<(), String> {
        self.ring = Some(
            io_uring::IoUring::new(RING_ENTRIES)
                .map_err(|error| format!("split 1 io_uring ring: {error}"))?,
        );
        for buffer in 0..BUFFERS {
            Pin::allocate(self.cards[0].as_ref(), chunk, &mut self.pins[buffer])?;
        }
        Ok(())
    }

    /// Fill one staging buffer from file offset `at` with one ring wave, and
    /// answer the logical bytes it now holds.
    ///
    /// Buffer lifetime: every lane names an address inside `buffer`'s pinned
    /// allocation, and every one of those completions is drained here before the
    /// wave returns — on a failed or short read as well as on success. A wave
    /// that cannot account for its own submission aborts instead: the kernel's
    /// view of a queued request cannot be fenced from userspace, so returning
    /// would let a caller hand this buffer to a copy, or free it, while a read
    /// may still write into it.
    fn fill(
        &mut self,
        direct: &DirectFile,
        chunk: &Chunk,
        at: u64,
        buffer: usize,
    ) -> Result<usize, String> {
        let (want, lanes) = chunk.wave(at)?;
        let started = Instant::now();
        let outcome = self.wave(direct, chunk, buffer, &lanes);
        self.read_time += started.elapsed();
        outcome.map(|()| want)
    }

    /// One wave over the ring: publish every lane, then consume every
    /// completion of that wave, including the failed ones.
    fn wave(
        &mut self,
        direct: &DirectFile,
        chunk: &Chunk,
        buffer: usize,
        lanes: &[Request],
    ) -> Result<(), String> {
        // A lane that is not an aligned read of its buffer is refused before the
        // first publication, so no such request can reach the kernel.
        for lane in lanes {
            if !aligned(chunk, lane) {
                return Err(format!(
                    "split 1 lane at {} is not an aligned read inside its staging buffer",
                    lane.file
                ));
            }
        }
        let Owner { ring, pins, .. } = self;
        let ring = ring.as_mut().ok_or("split 1 has no io_uring ring")?;
        let pin = pins
            .get(buffer)
            .and_then(|pin| pin.as_ref())
            .ok_or_else(|| format!("split 1 has no staging buffer {buffer}"))?;
        // Safety: this loader owns the buffer, the copies that consumed it
        // completed in the fence before it was filled again, and the wave writes
        // only the lanes `aligned` just proved inside `pin.bytes`.
        let base = pin.usable.cast::<u8>();
        if !(base as usize).is_multiple_of(chunk.memory) {
            return Err(format!(
                "split 1 staging is not {}-byte aligned for direct reads",
                chunk.memory
            ));
        }
        let fd = direct.fd();
        let mut outstanding = lanes.len();
        let mut seen = 0u64;
        let mut failure: Option<String> = None;
        let mut fence = RingFence::new();
        fence.arm();
        {
            let mut queue = ring.submission();
            for (index, lane) in lanes.iter().enumerate() {
                // Safety: the address is derived from the base of this buffer and
                // validation above proved the lane's span inside it; the buffer
                // stays borrowed until every completion of this wave is drained.
                let address = unsafe { base.add(lane.dst) };
                let entry = opcode::Read::new(types::Fd(fd), address, lane.length as u32)
                    .offset(lane.file)
                    .build()
                    .user_data(index as u64);
                // Safety: the entry names the retained direct descriptor and a
                // live pinned span, and the queue cannot overflow: a wave is at
                // most eight lanes and the ring holds `RING_ENTRIES`.
                if unsafe { queue.push(&entry) }.is_err() {
                    ring_fail_stop("submission queue full below its capacity", None);
                }
            }
        }
        // Phase one: submit until the kernel accepted this whole wave. `submit`
        // asks for no completion, so nothing here waits for more than it handed
        // over. A zero return with entries queued is no progress at all.
        let mut accepted = 0;
        while accepted < lanes.len() {
            match ring.submitter().submit() {
                Ok(0) => ring_fail_stop("submit accepted no queued entry", None),
                Ok(count) if count <= lanes.len() - accepted => accepted += count,
                Ok(_) => ring_fail_stop("submit accepted more entries than were queued", None),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                // The queue may or may not have reached the kernel: the buffer
                // cannot be released safely, so stop instead of guessing.
                Err(error) => ring_fail_stop("io_uring enter submit", Some(error)),
            }
        }
        // Phase two: every lane is accepted, so asking for the outstanding count
        // never exceeds what the kernel holds. A signal can wake the wait early;
        // the loop re-enters with the completions still outstanding.
        while outstanding > 0 {
            match ring.submitter().submit_and_wait(outstanding) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => ring_fail_stop("io_uring enter wait", Some(error)),
            }
            // Consume and classify every posted completion, failed reads
            // included, so the wave is terminal before this function returns.
            while let Some(completion) = ring.completion().next() {
                let Ok(index) = usize::try_from(completion.user_data()) else {
                    ring_fail_stop("completion outside the submitted wave", None);
                };
                let lane = match lanes.get(index) {
                    Some(lane) if seen & (1 << index) == 0 => lane,
                    _ => ring_fail_stop("completion outside the submitted wave", None),
                };
                seen |= 1 << index;
                let Some(left) = outstanding.checked_sub(1) else {
                    ring_fail_stop("more completions than submitted requests", None);
                };
                outstanding = left;
                let result = completion.result();
                match usize::try_from(result) {
                    Ok(count) if count == lane.want => {}
                    Ok(count) => {
                        failure.get_or_insert_with(|| {
                            format!(
                                "split 1 read at {} returned {count} of {} bytes",
                                lane.file, lane.want
                            )
                        });
                    }
                    Err(_) => {
                        let error = io::Error::from_raw_os_error(-result);
                        failure.get_or_insert_with(|| {
                            format!("split 1 read at {}: {error}", lane.file)
                        });
                    }
                }
            }
        }
        fence.disarm();
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// The staging buffer's first `length` bytes, for the header the first wave
    /// carries.
    fn staged(&self, buffer: usize, length: usize) -> Result<&[u8], String> {
        let pin = self
            .pins
            .get(buffer)
            .and_then(|pin| pin.as_ref())
            .ok_or_else(|| format!("split 1 has no staging buffer {buffer}"))?;
        // Safety: this loader owns the buffer and no copy reads it — the fence
        // for the copies that consumed it completed before it was filled.
        let bytes = unsafe { pin.bytes() };
        Ok(&bytes[..length])
    }

    /// Hash and copy one wave's exact tensor intersections, in file order, onto
    /// the cards' own streams. Nothing waits here: the copies read this buffer
    /// until [`Owner::fence`] returns.
    fn enqueue(
        &mut self,
        buffer: usize,
        at: u64,
        length: usize,
        plan: &Plan,
        tally: &mut Tally,
    ) -> Result<(), String> {
        let Owner { cards, pins, .. } = self;
        let pin = pins
            .get(buffer)
            .and_then(|pin| pin.as_ref())
            .ok_or_else(|| format!("split 1 has no staging buffer {buffer}"))?;
        // Safety: this loader owns the buffer, the copies that consumed it
        // completed in the fence before it was filled, and this wave only reads
        // it — the copies below take a shared view, not a unique one.
        let staged = unsafe { pin.bytes() };
        let chunk = staged
            .get(..length)
            .ok_or_else(|| format!("split 1 wave of {length} bytes exceeds its staging"))?;
        if let Some(digest) = tally.digest.as_mut() {
            digest.update(chunk);
        }
        let end = at + length as u64;
        while tally.next < plan.slots.len()
            && plan.slots[tally.next].file + plan.slots[tally.next].payload <= at
        {
            tally.next += 1;
        }
        let mut index = tally.next;
        while index < plan.slots.len() && plan.slots[index].file < end {
            let slot = &plan.slots[index];
            let lo = slot.file.max(at);
            let hi = (slot.file + slot.payload).min(end);
            if lo < hi {
                let from = (lo - at) as usize;
                let bytes = chunk
                    .get(from..from + (hi - lo) as usize)
                    .ok_or_else(|| format!("tensor {:?} piece leaves its wave", slot.name))?;
                let card = cards
                    .get_mut(slot.card)
                    .and_then(|card| card.as_mut())
                    .ok_or_else(|| format!("split 1 lost its card {}", slot.card))?;
                card.upload(slot, lo - slot.file, bytes)?;
                tally.received[index] += hi - lo;
            }
            index += 1;
        }
        Ok(())
    }

    /// Fence both cards' streams and account the wait: this is what makes the
    /// staging buffer the copies consumed readable again.
    fn fence(&mut self) -> Result<(), String> {
        let started = Instant::now();
        let mut failure = Ok(());
        for (index, card) in self.cards.iter().enumerate() {
            failure = failure.and(match card {
                Some(card) => card.fence(),
                None => Err(format!("split 1 staging lost its card {index}")),
            });
        }
        self.fence_time += started.elapsed();
        failure
    }

    /// Fence both streams, then free the staging buffers and the ring before
    /// publication. A fence that cannot be confirmed retains both buffers rather
    /// than freeing them under a copy that may still read them.
    fn release_stage(&mut self) -> Result<(), String> {
        if self.pins.iter().all(Option::is_none) {
            self.ring = None;
            return Ok(());
        }
        self.fence()?;
        self.ring = None;
        for buffer in 0..BUFFERS {
            let Some(pin) = self.pins[buffer].take() else {
                continue;
            };
            match self.cards[0].as_ref() {
                Some(card) => pin.free(card)?,
                None => return Err("split 1 staging lost its allocating context".to_owned()),
            }
        }
        Ok(())
    }

    /// Fence, free and release everything still owned; idempotent.
    fn retire(&mut self) -> Result<(), String> {
        let mut failure = self.release_stage();
        for card in &mut self.cards {
            if let Some(card) = card.take() {
                failure = failure.and(card.retire());
            }
        }
        failure
    }
}

/// One approved card: its context, its own copy stream and the single arena this
/// upload owns in it.
struct Card {
    context: Rc<MixerContext>,
    stream: *mut c_void,
    arena: CUdeviceptr,
    bytes: usize,
}

impl Card {
    fn open(uuid: [u8; 16]) -> Result<Self, String> {
        let context = MixerContext::open(uuid)?;
        let driver = context.driver();
        let mut stream: *mut c_void = ptr::null_mut();
        // Safety: this thread just created this context and holds its lease.
        let outcome = unsafe {
            scoped(&driver, context.raw(), || {
                check(
                    (driver.stream_create)(&mut stream, NON_BLOCKING),
                    "create split-1 stream",
                )
            })
        };
        if outcome.is_err() || stream.is_null() {
            if !stream.is_null() {
                // Safety: the stream was created in this context, which is live.
                let _ = unsafe {
                    scoped(&driver, context.raw(), || {
                        check((driver.stream_destroy)(stream), "destroy split-1 stream")
                    })
                };
            }
            let error = outcome
                .err()
                .unwrap_or_else(|| "split-1 stream create returned null".to_owned());
            return Err(join(error, MixerContext::release(context)));
        }
        Ok(Self {
            context,
            stream,
            arena: 0,
            bytes: 0,
        })
    }

    /// Preflight the card's own free bytes — not the host's, not its total —
    /// then take exactly the planned arena in one allocation.
    fn allocate(&mut self, bytes: usize) -> Result<(), String> {
        if bytes == 0 || self.arena != 0 {
            return Err(format!("split 1 wants an invalid {bytes}-byte arena"));
        }
        let driver = self.context.driver();
        let raw = self.context.raw();
        let mut arena: CUdeviceptr = 0;
        // Safety: this thread holds the card's context lease and this is its
        // first allocation for this load.
        let outcome = unsafe {
            scoped(&driver, raw, || {
                let free = free_bytes(&driver)?;
                let need = bytes
                    .checked_add(HEADROOM)
                    .ok_or_else(|| "split 1 arena size overflows".to_owned())?;
                if need > free {
                    return Err(format!(
                        "split 1 arena needs {bytes} bytes plus the {HEADROOM}-byte reserve, {free} free"
                    ));
                }
                // A full card is reported by `reserve` as an admission failure.
                arena = reserve(&driver, bytes).map_err(Failure::into_message)?;
                Ok(())
            })
        };
        if arena != 0 {
            self.arena = arena;
            self.bytes = bytes;
        }
        outcome?;
        if !self.arena.is_multiple_of(TENSOR_ALIGN as u64) {
            return Err(format!("split 1 arena is not {TENSOR_ALIGN}-byte aligned"));
        }
        Ok(())
    }

    /// One copy into this card's arena on this card's stream, bounded by the
    /// arena's end. It returns once the copy is enqueued, not when it lands.
    fn upload(&self, slot: &Slot, delta: u64, bytes: &[u8]) -> Result<(), String> {
        let address = slot
            .arena
            .checked_add(delta)
            .and_then(|offset| self.arena.checked_add(offset))
            .ok_or_else(|| format!("tensor {:?} address overflows", slot.name))?;
        let limit = self
            .arena
            .checked_add(self.bytes as u64)
            .ok_or_else(|| format!("card arena of {} bytes overflows", self.bytes))?;
        address
            .checked_add(bytes.len() as u64)
            .filter(|end| *end <= limit)
            .ok_or_else(|| format!("tensor {:?} span leaves its arena", slot.name))?;
        let driver = self.context.driver();
        // Safety: this thread holds the card's context lease, the destination is
        // inside that context's live arena, the source is pinned in card 0's
        // context and stays owned until `Owner::fence` confirms this copy, and no
        // other copy reads those bytes.
        unsafe {
            scoped(&driver, self.context.raw(), || {
                check(
                    (driver.memcpy_h_to_d_async)(
                        address,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        self.stream,
                    ),
                    "upload split-1 tensor",
                )
            })
        }
    }

    /// Wait for every copy enqueued on this card's stream.
    fn fence(&self) -> Result<(), String> {
        let driver = self.context.driver();
        // Safety: this thread holds the card's context lease; the stream is this
        // card's own and every copy on it names memory that is still owned.
        unsafe {
            scoped(&driver, self.context.raw(), || {
                check((driver.stream_sync)(self.stream), "fence split-1 copies")
            })
        }
    }

    /// Fence this card, destroy its stream, free its arena, then release the
    /// context. A step that cannot be confirmed short-circuits the ones after it,
    /// so nothing is freed under a copy whose completion is unknown.
    fn retire(mut self) -> Result<(), String> {
        let arena = std::mem::take(&mut self.arena);
        let stream = std::mem::replace(&mut self.stream, ptr::null_mut());
        let driver = self.context.driver();
        let raw = self.context.raw();
        let mut failure = Ok(());
        if !stream.is_null() || arena != 0 {
            // Safety: this thread issues no copy into or from either object, and
            // both are this context's own.
            failure = unsafe {
                scoped(&driver, raw, || {
                    check((driver.ctx_synchronize)(), "synchronize split-1 card")?;
                    if arena != 0 {
                        check((driver.mem_free)(arena), "free split-1 arena")?;
                    }
                    if !stream.is_null() {
                        check((driver.stream_destroy)(stream), "destroy split-1 stream")?;
                    }
                    Ok(())
                })
            };
        }
        let released = MixerContext::release(self.context);
        match failure {
            Ok(()) => released,
            Err(error) => Err(join(error, released)),
        }
    }
}

/// One portable pinned staging buffer. `base` is the allocation, `usable` the
/// aligned span both cards read from.
struct Pin {
    base: *mut c_void,
    usable: *mut c_void,
    bytes: usize,
}

impl Pin {
    /// Take one portable staging buffer in card 0's context. It is overallocated
    /// by one alignment step so the usable pointer can be aligned while the
    /// allocation's own base is what a free returns. A driver that reported an
    /// allocation is stored before any error is returned, so it is never leaked.
    fn allocate(card: Option<&Card>, chunk: &Chunk, slot: &mut Option<Pin>) -> Result<(), String> {
        let card = card.ok_or("split 1 has no first card")?;
        let driver = card.context.driver();
        let raw = card.context.raw();
        let request = chunk
            .bytes
            .checked_add(chunk.memory - 1)
            .ok_or_else(|| "split 1 staging size overflows".to_owned())?;
        let mut base: *mut c_void = ptr::null_mut();
        // Safety: this thread holds the card's context lease, and a portable
        // host allocation is the one object both cards read from.
        let outcome = unsafe {
            scoped(&driver, raw, || {
                check(
                    (driver.mem_host_alloc)(&mut base, request, PORTABLE),
                    "split 1 pinned staging",
                )
            })
        };
        if base.is_null() {
            return match outcome {
                Ok(()) => Err("split 1 pinned staging is null".to_owned()),
                Err(error) => Err(error),
            };
        }
        let usable = (base as usize + chunk.memory - 1) & !(chunk.memory - 1);
        // Initialized, so no lane or copy reads an earlier allocation's bytes.
        // Safety: the aligned span lies inside the allocation just made.
        unsafe { ptr::write_bytes(usable as *mut u8, 0, chunk.bytes) };
        *slot = Some(Pin {
            base,
            usable: usable as *mut c_void,
            bytes: chunk.bytes,
        });
        outcome
    }

    /// Safety: this owner holds the only reference to the allocation and every
    /// copy from it has completed.
    unsafe fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.usable.cast::<u8>(), self.bytes) }
    }

    /// Free the allocation's own base. Both cards are already fenced, so no copy
    /// can still read it.
    fn free(self, card: &Card) -> Result<(), String> {
        let driver = card.context.driver();
        // Safety: the allocating context is live and nothing reads the buffer.
        unsafe {
            scoped(&driver, card.context.raw(), || {
                check((driver.mem_free_host)(self.base), "free split-1 staging")
            })
        }
    }
}

/// Armed between the first published lane and the last completion of a wave.
/// Unwinding through that span would let a caller free or refill a buffer the
/// kernel may still write, so it aborts instead.
struct RingFence {
    armed: bool,
}

impl RingFence {
    fn new() -> Self {
        Self { armed: false }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RingFence {
    fn drop(&mut self) {
        if self.armed {
            ring_fail_stop("unwound with submitted requests outstanding", None);
        }
    }
}

/// Nothing is registered on the ring, so an abort is the whole cleanup: a
/// queued-but-unknown request cannot be fenced from userspace, and returning
/// would let the staging buffer go while the kernel may still write into it.
fn ring_fail_stop(what: &str, error: Option<io::Error>) -> ! {
    match error {
        Some(error) => eprintln!("daflash: split-1 ring fail-stop: {what}: {error}"),
        None => eprintln!("daflash: split-1 ring fail-stop: {what}"),
    }
    std::process::abort()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk() -> Chunk {
        Chunk::geometry(CHUNK_BYTES, 4096, 4096).unwrap()
    }

    #[test]
    fn a_wave_is_four_to_eight_aligned_lanes_of_one_buffer() {
        let chunk = chunk();
        assert_eq!(chunk.bytes, CHUNK_BYTES);
        assert_eq!(chunk.span, CHUNK_BYTES / LANES);
        assert!((LANES..=8).contains(&chunk.lanes), "{} lanes", chunk.lanes);
        let (want, lanes) = chunk.wave(0).unwrap();
        assert_eq!(want, CHUNK_BYTES);
        assert_eq!(lanes.len(), chunk.lanes);
        let mut done = 0usize;
        for lane in &lanes {
            assert_eq!((lane.file, lane.dst), (done as u64, done));
            assert_eq!((lane.want, lane.length), (chunk.span, chunk.span));
            assert_eq!(lane.length % 4096, 0);
            done += lane.want;
        }
        assert_eq!(done, want);
    }

    #[test]
    fn eof_reads_round_up_to_the_inode_alignment() {
        let chunk = chunk();
        assert_eq!(chunk.request(0).unwrap(), (CHUNK_BYTES, CHUNK_BYTES));
        assert_eq!(chunk.request(SPLIT1_BYTES - 4096).unwrap(), (4096, 4096));
        assert_eq!(chunk.request(SPLIT1_BYTES - 1).unwrap(), (1, 4096));
        assert!(chunk.request(SPLIT1_BYTES).is_err());
        assert!(chunk.request(SPLIT1_BYTES + 1).is_err());
        // A partial tail is one lane that asks for the aligned round-up and must
        // answer exactly the logical remainder.
        let (want, lanes) = chunk.wave(SPLIT1_BYTES - 1).unwrap();
        assert_eq!(want, 1);
        assert_eq!(lanes.len(), 1);
        assert_eq!(lanes[0].file, SPLIT1_BYTES - 1);
        assert_eq!((lanes[0].dst, lanes[0].want, lanes[0].length), (0, 1, 4096));
    }

    #[test]
    fn a_wider_alignment_still_fills_the_buffer_inside_its_staging() {
        // 3 MiB alignment: 63 MiB usable, 15 MiB lanes, so four full lanes and
        // one 3 MiB tail.
        let chunk = Chunk::geometry(CHUNK_BYTES, 3 << 20, 4096).unwrap();
        assert_eq!((chunk.bytes, chunk.span), (63 << 20, 15 << 20));
        assert!((LANES..=8).contains(&chunk.lanes), "{} lanes", chunk.lanes);
        let (want, lanes) = chunk.wave(0).unwrap();
        assert_eq!(want, chunk.bytes);
        let last = lanes.last().unwrap();
        assert_eq!(last.dst + last.length, chunk.bytes);
        for lane in &lanes {
            assert_eq!(lane.length % (3 << 20), 0, "unaligned lane");
            assert!(lane.want <= lane.length, "lane wants more than it asks for");
        }
        assert_eq!(lanes[0].length, chunk.span);
        // An alignment that cannot leave an 8 MiB lane is refused outright.
        assert!(Chunk::geometry(CHUNK_BYTES, 32 << 20, 4096).is_err());
    }

    #[test]
    fn a_lane_that_is_not_an_aligned_read_of_its_buffer_is_refused() {
        // Distinct contracts: 4 KiB file alignment, 4 MiB staging alignment, so
        // the span is a 4 MiB multiple and every lane destination stays aligned.
        let chunk = Chunk::geometry(CHUNK_BYTES, 4096, 4 << 20).unwrap();
        assert_eq!((chunk.span, chunk.lanes), (16 << 20, LANES));
        for lane in chunk.wave(0).unwrap().1 {
            assert!(
                aligned(&chunk, &lane),
                "lane at {} refused itself",
                lane.file
            );
        }
        let good = Request {
            file: 16 << 20,
            dst: 16 << 20,
            want: 16 << 20,
            length: 16 << 20,
        };
        assert!(aligned(&chunk, &good));
        // A destination the inode's staging alignment does not divide, a file
        // offset or length it does not divide, an empty read, and a lane that
        // leaves the buffer are each refused instead of reaching the kernel.
        for bad in [
            // Not a multiple of the staging alignment.
            Request { dst: 4096, ..good },
            // Not a multiple of the file alignment.
            Request { file: 1, ..good },
            Request {
                length: (16 << 20) - 1,
                ..good
            },
            Request {
                length: 0,
                want: 0,
                ..good
            },
            // Starts inside the buffer but ends past it.
            Request {
                dst: CHUNK_BYTES,
                ..good
            },
        ] {
            assert!(!aligned(&chunk, &bad), "{bad:?}");
        }
        // An inode whose two alignments cannot share a lane leaves none.
        assert!(Chunk::geometry(CHUNK_BYTES, 8 << 20, 6 << 20).is_err());
    }

    #[test]
    fn groups_cover_the_backbone_and_refuse_everything_else() {
        assert_eq!(group(TOKEN_EMBEDDING), Ok(Group::Embedding));
        for name in OUTPUT_GLOBALS {
            assert_eq!(group(name), Ok(Group::Output));
        }
        assert_eq!(group("blk.0.attn_q.weight"), Ok(Group::Layer(0)));
        assert_eq!(group("blk.40.nextn.eh_proj.weight"), Ok(Group::Layer(40)));
        for name in [
            "blk.41.attn_q.weight",
            "blk.40",
            "blk..attn_q.weight",
            "blk.x.attn_q.weight",
            "token_embd.extra",
            "per_layer_token_embd.weight",
        ] {
            assert!(group(name).is_err(), "{name}");
        }
    }

    #[test]
    fn cut_minimises_the_heavier_card() {
        let layers: [u64; LAYERS] = std::array::from_fn(|layer| 1 + (layer as u64 * 7) % 13);
        let (embedding, output) = (500, 90);
        let cut = balanced_cut(&layers, embedding, output).unwrap();
        let splits = |cut: usize| {
            (
                embedding + layers[..cut].iter().sum::<u64>(),
                output + layers[cut..].iter().sum::<u64>(),
            )
        };
        let (first, second) = splits(cut);
        assert!(first != 0 && second != 0);
        let best = (0..=LAYERS)
            .map(|cut| {
                let (first, second) = splits(cut);
                first.max(second)
            })
            .min()
            .unwrap();
        assert_eq!(first.max(second), best);
    }
}
