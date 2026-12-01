//! DEV-02 / MOD-02: the experimental G1 prepared output head.
//!
//! Two independent controls. The reduced graph keeps the real trunk, operators and
//! state transitions and changes only the head policy, so the prepared arm is
//! measured on the actual post-HC activation of an ordinary `step` (48 GDN layers,
//! width 16, three vocabulary IDs, five tokens, probed at position 4). Its head is
//! BF16 because the reduced width stores only one-lane blocks; the prepared
//! representation, the prepare-once wiring and the raw default are the same code
//! the Q6_K arm uses. The operator control then runs a Q6_K head at the pinned G1
//! width on a synthetic activation and checks all ten stored blocks and all ten
//! prepared activation blocks against a scalar Q8_K preparation formed here.
//! Neither control is Q6_K on the real post-HC activation at width 2560, and
//! neither reads the original pack, a GPU or a retained reference capture.

use std::{
    fs,
    sync::atomic::{AtomicU64, Ordering},
};

use sha2::{Digest, Sha256};

use crate::{
    kernels::{decode_row, dot_row, prepare_projection_input},
    loader::VerifiedShard,
    manifest::{DType, TensorInfo},
    model::Attention,
};

use super::{
    QfnCpu,
    packed::{InputForm, Packed},
    ple_source::TableSource,
    tests::{fixture_config, fixture_weights},
};

const HEAD: &str = "output.weight";
const PROBE: &str = "probe.weight";
const G1_WIDTH: usize = 2_560;
const G1_ROWS: usize = 4;
const Q6K_BLOCK: usize = 256;
const Q6K_BLOCK_BYTES: usize = 210;
const G1_ROW_BYTES: usize = Q6K_BLOCK_BYTES * (G1_WIDTH / Q6K_BLOCK);
const _: () = assert!(G1_WIDTH == 10 * Q6K_BLOCK);
const _: () = assert!(G1_ROW_BYTES == 2_100);
const Q8K_LANES: usize = 256;
const _: () = assert!(Q8K_LANES == Q6K_BLOCK);
/// Scale lane of every fixture block. `-127 / 63.5` is exactly `-2`, so the Q8_K
/// block scale and its reciprocal are exact in f32 and only the quant decides a
/// prepared lane.
const FIXTURE_MAX: f32 = 63.5;
/// Tie lane: `-2 * -1.25` is exactly `2.5`, where ties-even picks 2 and half-away
/// would pick 3, so the fixture proves which rounding rule is installed.
const FIXTURE_TIE: f32 = -1.25;
/// Ordinary lanes: under the block scale every product is an exact nonzero
/// integer, so the tie lane is the block's only rounding boundary.
const FIXTURE_LANES: [f32; 6] = [0.5, -1.0, 1.5, -0.5, 1.0, -1.5];

/// One generated GGUF v3 shard, authenticated through the ordinary loader.
struct Shard {
    header: Vec<u8>,
    data: Vec<u8>,
}

impl Shard {
    fn new(tensors: usize) -> Self {
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((tensors as u64).to_le_bytes());
        header.extend(0u64.to_le_bytes()); // No metadata: the typed config supplies the schema.
        Self {
            header,
            data: Vec::new(),
        }
    }

    fn add(&mut self, name: &str, shape: &[u64], dtype: DType, bytes: &[u8]) {
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        self.header.extend((name.len() as u64).to_le_bytes());
        self.header.extend(name.as_bytes());
        self.header.extend((shape.len() as u32).to_le_bytes());
        for &dim in shape {
            self.header.extend(dim.to_le_bytes());
        }
        self.header.extend(dtype.ggml().to_le_bytes());
        self.header.extend((self.data.len() as u64).to_le_bytes());
        self.data.extend_from_slice(bytes);
    }

    fn open(mut self) -> VerifiedShard {
        self.header
            .resize(self.header.len().next_multiple_of(32), 0);
        self.header.extend(self.data);
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "daflash-g1-prepared-head-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, &self.header).unwrap();
        let shard = VerifiedShard::open(
            &path,
            self.header.len() as u64,
            Sha256::digest(&self.header).into(),
        );
        fs::remove_file(&path).unwrap();
        shard.unwrap()
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (lane, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: lane {lane}");
    }
}

fn assert_rows_eq(actual: &[Vec<f32>], expected: &[Vec<f32>], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: row count");
    for (row, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_bits_eq(a, b, &format!("{what}: row {row}"));
    }
}

/// One deterministic BF16 head row per vocabulary ID. Every value is a dyadic
/// multiple of 1/32, so it is exactly representable in the stored dtype.
fn bf16_head(width: usize, vocab: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(width * vocab * 2);
    for row in 0..vocab {
        for lane in 0..width {
            let value = (((row * 37 + lane * 11) % 23) as f32 - 11.0) * 0.03125;
            bytes.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    bytes
}

/// F32 identity projection. Row `i` holds one 1.0 at lane `i`, so the real
/// post-HC activation replaces the vocabulary logits of the same step.
fn identity(width: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(width * width * 4);
    for row in 0..width {
        for lane in 0..width {
            let value = if row == lane { 1.0f32 } else { 0.0 };
            bytes.extend(value.to_le_bytes());
        }
    }
    bytes
}

/// Activation input formed here, not read from a graph, a capture or the weights.
/// Every 256-lane block carries exactly one `FIXTURE_MAX` scale lane and one
/// `FIXTURE_TIE` lane; the other lanes are ordinary lanes whose product with the
/// block scale is an exact integer. The domain is deliberately narrow so that
/// `independent_q8k` stays a plain scalar reference.
fn independent_input(width: usize) -> Vec<f32> {
    (0..width)
        .map(|lane| {
            let (block, offset) = (lane / Q8K_LANES, lane % Q8K_LANES);
            let scale_lane = (block * 13 + 5) % Q8K_LANES;
            let tie_lane = (block * 29 + 11) % Q8K_LANES;
            if offset == scale_lane {
                FIXTURE_MAX
            } else if offset == tie_lane {
                FIXTURE_TIE
            } else {
                FIXTURE_LANES[(block + offset) % FIXTURE_LANES.len()]
            }
        })
        .collect()
}

/// Deterministic Q6_K rows plus the exact values their packed layout decodes to.
/// `late` perturbs only the tenth block of each row, so two tensors that agree
/// everywhere else can only differ through that block.
fn q6k_rows(rows: usize, late: u8) -> (Vec<u8>, Vec<f32>) {
    let mut packed = Vec::with_capacity(rows * G1_ROW_BYTES);
    let mut values = Vec::with_capacity(rows * G1_WIDTH);
    for row in 0..rows {
        for block in 0..G1_WIDTH / Q6K_BLOCK {
            let mut bytes = [0u8; Q6K_BLOCK_BYTES];
            // Exact powers of two, so every decoded value below is exact.
            let multiple = (row + block) % 3;
            let d = [1.0 / 16384.0, 2.0 / 16384.0, 4.0 / 16384.0][multiple];
            let fp16 = [0x0400u16, 0x0800, 0x0c00][multiple];
            bytes[208..].copy_from_slice(&fp16.to_le_bytes());
            for lane in 0..Q6K_BLOCK {
                let (group, plane, offset) = (lane / 128, (lane % 128) / 32, lane % 32);
                let mut code = (row * 7 + block * 13 + lane * 5) % 64;
                if late == 1 && block == G1_WIDTH / Q6K_BLOCK - 1 {
                    code = (code + 1) % 64;
                }
                let slot = offset / 16;
                let index = row + block + group + plane + slot;
                let magnitude = (1 + index % 15) as i8;
                let scale = if index % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                bytes[64 * group + 32 * (plane % 2) + offset] |=
                    ((code & 15) as u8) << (4 * (plane / 2));
                bytes[128 + 32 * group + offset] |= ((code >> 4) as u8) << (2 * plane);
                bytes[192 + 8 * group + 2 * plane + slot] = scale as u8;
                values.push((d * f32::from(scale)) * f32::from(code as i16 - 32));
            }
            packed.extend_from_slice(&bytes);
        }
    }
    (packed, values)
}

/// Independent packed reference: row-order f32 accumulation over the exact
/// decoded values, not a call into the row kernel.
fn packed_reference(values: &[f32], input: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (weight, x) in values.iter().zip(input) {
        sum += weight * x;
    }
    sum
}

/// Independent scalar Q8_K preparation for the bounded fixture domain above: one
/// scale per 256-lane block from its signed maximum-magnitude lane, then every
/// lane through `round`'s nearest quant. It calls neither `prepare_projection_input`
/// nor any row dot, and the dot stays the local `packed_reference` loop over the
/// already independent decoded weights. This is a fixture reference, not a second
/// production converter.
fn independent_q8k_with(input: &[f32], round: impl Fn(f32) -> f32) -> Vec<f32> {
    let mut prepared = Vec::with_capacity(input.len());
    for block in input.chunks_exact(Q8K_LANES) {
        let mut max = 0.0f32;
        for &x in block {
            if x.abs() > max.abs() {
                max = x;
            }
        }
        assert!(max != 0.0, "fixture blocks carry a scale lane");
        let id = -127.0 / max;
        let d = 1.0 / id;
        for &x in block {
            let quant = round(id * x);
            prepared.push(d * quant.min(127.0));
        }
    }
    prepared
}

fn independent_q8k(input: &[f32]) -> Vec<f32> {
    independent_q8k_with(input, f32::round_ties_even)
}

/// The other plausible rule, used only to prove that the row comparison can see it.
fn round_half_away(x: f32) -> f32 {
    if x < 0.0 {
        (x - 0.5).trunc()
    } else {
        (x + 0.5).trunc()
    }
}

/// Independent reference rows: the local row-order loop over the decoded weights
/// and the independently prepared activation.
fn oracle_rows(values: &[f32], prepared: &[f32]) -> Vec<f32> {
    values
        .chunks_exact(G1_WIDTH)
        .map(|row| packed_reference(row, prepared))
        .collect()
}

/// Every stored row must land on a distinct scalar score, so one repeated row
/// cannot carry the proof. The projection vector holds one scalar `f32` per
/// stored row; the weight and activation rows carry the width, not this vector.
fn assert_rows_distinct(scores: &[f32], what: &str) {
    assert_eq!(scores.len(), G1_ROWS, "{what}: one score per stored row");
    assert!(
        scores.iter().all(|score| score.is_finite()),
        "{what}: non-finite row score"
    );
    for (index, score) in scores.iter().enumerate() {
        for (other_index, other) in scores.iter().enumerate().skip(index + 1) {
            assert!(
                *score != *other,
                "{what}: row scores {index} and {other_index} are numerically equal"
            );
        }
    }
}

#[test]
fn prepared_head_projects_the_real_post_hc_activation() {
    let mut cfg = fixture_config();
    let tokens = [0u32, 1, 0, 2, 1];
    cfg.context_length = tokens.len() as u64;
    let (width, vocab) = (cfg.embedding_width as usize, cfg.vocab_size as usize);

    // Pin the reduced shape here, not only in the print below: the real post-HC
    // activation is measured on the 48-layer GDN fixture at width 16 with a BF16
    // head over three vocabulary IDs, five tokens and the probe at position 4.
    assert_eq!(cfg.layers.len(), 48);
    assert!(cfg.layers.iter().all(|kind| *kind == Attention::Gdn));
    assert_eq!((width, vocab), (16, 3));
    assert_eq!(tokens.len(), 5);

    let trunk = fixture_weights(&cfg);
    let mut overlay = Shard::new(2);
    overlay.add(
        HEAD,
        &[width as u64, vocab as u64],
        DType::BF16,
        &bf16_head(width, vocab),
    );
    overlay.add(
        PROBE,
        &[width as u64, width as u64],
        DType::F32,
        &identity(width),
    );
    let overlay = overlay.open();
    let source = |name: &str| overlay.tensor(name).or_else(|| trunk.tensor(name));
    let native = trunk.tensor("per_layer_token_embd.weight").unwrap();

    // The default route, which is exactly what `QfnCpu::new` binds.
    let mut raw = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut raw_logits = Vec::new();
    for &id in &tokens {
        raw_logits.push(raw.step(id).unwrap());
    }

    let mut prepared = QfnCpu::bind_with_table(
        &cfg,
        TableSource::Mapped(native.info()),
        &source,
        InputForm::PreparedOnce,
    )
    .unwrap();
    let mut prepared_logits = Vec::new();
    for &id in &tokens {
        prepared_logits.push(prepared.step(id).unwrap());
    }

    // Same graph and prefix as the default route, then the identity head returns
    // the real post-HC activation of the last position instead of vocabulary logits.
    let mut probe = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut probe_prefix = Vec::new();
    for &id in &tokens[..tokens.len() - 1] {
        probe_prefix.push(probe.step(id).unwrap());
    }
    assert_rows_eq(
        &probe_prefix,
        &raw_logits[..tokens.len() - 1],
        "probe prefix",
    );
    let mut identity_head = Packed::load(&source, PROBE, &[width, width]).unwrap();
    probe.swap_test_output(&mut identity_head);
    let activation = probe.step(tokens[tokens.len() - 1]).unwrap();
    probe.swap_test_output(&mut identity_head);

    assert_eq!(activation.len(), width);
    assert!(activation.iter().all(|x| x.is_finite()));
    assert_eq!(probe.position(), tokens.len() as u64);
    assert_eq!(raw.position(), tokens.len() as u64);
    assert_eq!(prepared.position(), tokens.len() as u64);

    let head = overlay.tensor(HEAD).unwrap();
    assert_eq!(head.info().dtype, DType::BF16);
    assert_eq!(head.info().shape, [width as u64, vocab as u64]);
    let stride = DType::BF16.row_bytes(width as u64).unwrap();
    assert_eq!(head.bytes().len(), stride * vocab);
    let rows: Vec<&[u8]> = head.bytes().chunks_exact(stride).collect();

    // The default head is still the raw per-row packed dot on that activation.
    let last = tokens.len() - 1;
    assert_eq!(last, 4);
    let raw_replay: Vec<f32> = rows
        .iter()
        .map(|row| dot_row(DType::BF16, *row, &activation).unwrap())
        .collect();
    assert_bits_eq(&raw_replay, &raw_logits[last], "default raw head");

    // The experimental head prepares that one activation and reuses it per row.
    let prepared_input = prepare_projection_input(DType::BF16, &activation).unwrap();
    let prepared_replay: Vec<f32> = rows
        .iter()
        .map(|row| prepared_input.dot_row(*row).unwrap())
        .collect();
    assert_bits_eq(&prepared_replay, &prepared_logits[last], "prepared head");

    let (mut worst, mut worst_at) = (0.0f64, 0usize);
    for (raw_row, prepared_row) in raw_logits.iter().zip(&prepared_logits) {
        for (vocab_id, (&raw_value, &prepared_value)) in
            raw_row.iter().zip(prepared_row).enumerate()
        {
            let delta = (f64::from(prepared_value) - f64::from(raw_value)).abs();
            if delta > worst {
                (worst, worst_at) = (delta, vocab_id);
            }
        }
    }
    println!(
        "reduced mixed graph: trunk=F32 layers={} width={width} vocab={vocab} head=BF16 [{width},{vocab}] \
         probed_at=position {last}; max raw/prepared logit delta {worst:.9e} at vocab ID {worst_at}",
        cfg.layers.len()
    );
    assert!(
        worst > 0.0,
        "inconclusive: the reduced activation is exactly representable in the head dtype"
    );
}

#[test]
fn q6k_head_operator_covers_all_ten_blocks_at_the_pinned_width() {
    let (packed, values) = q6k_rows(G1_ROWS, 0);
    let (late_packed, late_values) = q6k_rows(G1_ROWS, 1);
    let mut shard = Shard::new(3);
    shard.add(
        HEAD,
        &[G1_WIDTH as u64, G1_ROWS as u64],
        DType::Q6K,
        &packed,
    );
    shard.add(
        "late.weight",
        &[G1_WIDTH as u64, G1_ROWS as u64],
        DType::Q6K,
        &late_packed,
    );
    shard.add(
        "f16.weight",
        &[G1_WIDTH as u64, 1],
        DType::F16,
        &[0u8; G1_WIDTH * 2],
    );
    let shard = shard.open();
    let source = |name: &str| shard.tensor(name);

    let head = Packed::load(&source, HEAD, &[G1_WIDTH, G1_ROWS]).unwrap();
    let prepared_head = Packed::load(&source, HEAD, &[G1_WIDTH, G1_ROWS])
        .unwrap()
        .with_input(InputForm::PreparedOnce);
    let input = independent_input(G1_WIDTH);
    let oracle = independent_q8k(&input);
    assert_eq!(oracle.len(), G1_WIDTH);

    // Packed rows and their reference: the stored bytes decode to the values this
    // fixture formed, and the default projection is their row-order f32 dot.
    let raw = head.mv(&input).unwrap();
    assert_eq!(raw.len(), G1_ROWS);
    for (row, expected) in values.chunks_exact(G1_WIDTH).enumerate() {
        let bytes = &packed[row * G1_ROW_BYTES..(row + 1) * G1_ROW_BYTES];
        let mut decoded = vec![0.0; G1_WIDTH];
        decode_row(DType::Q6K, bytes, &mut decoded).unwrap();
        assert_bits_eq(&decoded, expected, &format!("decoded row {row}"));
    }
    assert_bits_eq(
        &raw,
        &oracle_rows(&values, &input),
        "default raw projection",
    );
    assert_bits_eq(&head.mv(&input).unwrap(), &raw, "unchanged per-row default");
    assert_rows_distinct(&raw, "raw projection");

    // Prepared projection: the production arm prepares one activation and reuses it
    // for every stored row. Each row is checked against the independent scalar Q8_K
    // reference and the already independent decoded weights, so the product is no
    // longer its own reference.
    let prepared = prepared_head.mv(&input).unwrap();
    assert_eq!(prepared.len(), G1_ROWS);
    let ties_even_rows = oracle_rows(&values, &oracle);
    assert_bits_eq(&prepared, &ties_even_rows, "prepared projection");
    assert!(prepared.iter().all(|x| x.is_finite()));
    assert_rows_distinct(&prepared, "prepared projection");

    // Sensitivity: the row comparison above must be able to see the wrong rule. The
    // half-away reference differs from the ties-even one wherever a tie lane carries
    // a nonzero weight, and every row has such a lane, so an installed half-away
    // rounding cannot pass the equality by cancellation.
    let half_away_rows = oracle_rows(&values, &independent_q8k_with(&input, round_half_away));
    let tie_lanes: Vec<usize> = input
        .iter()
        .enumerate()
        .filter(|&(_, &x)| x.to_bits() == FIXTURE_TIE.to_bits())
        .map(|(lane, _)| lane)
        .collect();
    assert_eq!(tie_lanes.len(), G1_WIDTH / Q8K_LANES);
    for (row, row_values) in values.chunks_exact(G1_WIDTH).enumerate() {
        assert!(
            tie_lanes.iter().any(|&lane| row_values[lane] != 0.0),
            "row {row}: every tie lane weight is zero"
        );
    }
    assert!(
        ties_even_rows
            .iter()
            .zip(&half_away_rows)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the row comparison cannot see a half-away rounding rule"
    );

    // Independently confirm the fixture sits on the rounding boundary: exactly one
    // lane per block is an exact .5 tie, where ties-even and half-away disagree.
    for (block, lanes) in input.chunks_exact(Q8K_LANES).enumerate() {
        let max = lanes
            .iter()
            .copied()
            .fold(0.0f32, |max, x| if x.abs() > max.abs() { x } else { max });
        assert_eq!(
            max.to_bits(),
            FIXTURE_MAX.to_bits(),
            "block {block}: scale lane"
        );
        let id = -127.0f32 / max;
        let d = 1.0f32 / id;
        assert_eq!(id.to_bits(), (-2.0f32).to_bits(), "block {block}: scale");
        assert_eq!(
            (id * max).to_bits(),
            (-127.0f32).to_bits(),
            "block {block}: maximum quant"
        );
        let mut ties = 0;
        for (lane, &x) in lanes.iter().enumerate() {
            let product = id * x;
            let remainder = product - product.round_ties_even();
            if remainder.abs() != 0.5 {
                // Domain check: every non-tie lane is an exact integer under the
                // block scale, so the fixture's only boundary is the tie lane.
                assert!(
                    remainder == 0.0,
                    "block {block} lane {lane}: outside the exact-integer domain"
                );
                continue;
            }
            ties += 1;
            let even = product.round_ties_even();
            let half_away = if product < 0.0 {
                (product - 0.5).trunc()
            } else {
                (product + 0.5).trunc()
            };
            assert_ne!(
                even.to_bits(),
                half_away.to_bits(),
                "block {block} lane {lane}: tie the rule cannot decide"
            );
            assert_eq!(
                x.to_bits(),
                FIXTURE_TIE.to_bits(),
                "block {block} lane {lane}: unexpected tie"
            );
            let prepared_lane = d * even;
            let at = block * Q8K_LANES + lane;
            assert_eq!(
                oracle[at].to_bits(),
                prepared_lane.to_bits(),
                "block {block} lane {lane}: independent tie value"
            );
            assert_ne!(
                prepared_lane.to_bits(),
                x.to_bits(),
                "block {block} lane {lane}: tie did not re-quantize"
            );
        }
        assert_eq!(ties, 1, "block {block}: expected one rounding boundary");
    }
    let worst = raw
        .iter()
        .zip(&prepared)
        .map(|(&raw, &prepared)| (f64::from(prepared) - f64::from(raw)).abs())
        .fold(0.0, f64::max);
    println!(
        "Q6_K operator: width={G1_WIDTH} blocks={} row_bytes={G1_ROW_BYTES} rows={G1_ROWS}; \
         max raw/prepared row delta {worst:.9e}",
        G1_WIDTH / Q6K_BLOCK
    );
    assert!(
        worst > 0.0,
        "inconclusive: prepared Q6_K input matches the raw row dot"
    );

    // Tenth activation block: only its 256 lanes change. Each prepared block derives
    // from its own lanes, so blocks one to nine stay bit-identical while every lane
    // of the tenth block is re-quantized, and both projections respond.
    let mut late_input = input.clone();
    late_input[G1_WIDTH - Q6K_BLOCK..]
        .iter_mut()
        .for_each(|x| *x = -*x);
    let late_oracle = independent_q8k(&late_input);
    let split = G1_WIDTH - Q6K_BLOCK;
    assert_bits_eq(
        &late_oracle[..split],
        &oracle[..split],
        "earlier prepared blocks",
    );
    for (lane, (before, after)) in oracle[split..]
        .iter()
        .zip(&late_oracle[split..])
        .enumerate()
    {
        assert_ne!(
            before.to_bits(),
            after.to_bits(),
            "prepared lane {} kept its value",
            split + lane
        );
    }
    let late_raw = head.mv(&late_input).unwrap();
    let late_prepared = prepared_head.mv(&late_input).unwrap();
    assert_bits_eq(
        &late_prepared,
        &oracle_rows(&values, &late_oracle),
        "late prepared projection",
    );
    for (row, expected) in values.chunks_exact(G1_WIDTH).enumerate() {
        assert_bits_eq(
            &[late_raw[row]],
            &[packed_reference(expected, &late_input)],
            &format!("late raw row {row}"),
        );
    }
    assert!(
        raw.iter()
            .zip(&late_raw)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the tenth activation block has no influence on the raw projection"
    );
    assert!(
        prepared
            .iter()
            .zip(&late_prepared)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the tenth prepared activation block has no influence"
    );

    // Tenth stored block: two tensors that agree in blocks one to nine differ there.
    let late = Packed::load(&source, "late.weight", &[G1_WIDTH, G1_ROWS])
        .unwrap()
        .mv(&input)
        .unwrap();
    let late_prepared_weights = Packed::load(&source, "late.weight", &[G1_WIDTH, G1_ROWS])
        .unwrap()
        .with_input(InputForm::PreparedOnce)
        .mv(&input)
        .unwrap();
    assert_bits_eq(
        &late_prepared_weights,
        &oracle_rows(&late_values, &oracle),
        "late prepared weight block",
    );
    for row in 0..G1_ROWS {
        let (a, b) = (
            &packed[row * G1_ROW_BYTES..(row + 1) * G1_ROW_BYTES],
            &late_packed[row * G1_ROW_BYTES..(row + 1) * G1_ROW_BYTES],
        );
        assert_eq!(&a[..9 * Q6K_BLOCK_BYTES], &b[..9 * Q6K_BLOCK_BYTES]);
        assert_ne!(&a[9 * Q6K_BLOCK_BYTES..], &b[9 * Q6K_BLOCK_BYTES..]);
    }
    assert!(
        raw.iter()
            .zip(&late)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the tenth stored weight block has no influence"
    );
    assert!(
        prepared
            .iter()
            .zip(&late_prepared_weights)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the tenth stored weight block has no influence on the prepared projection"
    );

    // Incompatible dtype: the raw projection still runs, the prepared one fails
    // closed instead of silently repeating the raw row kernel.
    let f16 = Packed::load(&source, "f16.weight", &[G1_WIDTH, 1]).unwrap();
    f16.mv(&input)
        .expect("the raw F16 projection must still run");
    let error = f16
        .with_input(InputForm::PreparedOnce)
        .mv(&input)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no prepared projection input for F16"),
        "{error}"
    );

    // Incompatible shape: the checked extent and the requested shape must agree.
    let wrong_rows = Packed::load(&source, HEAD, &[G1_WIDTH, G1_ROWS - 1])
        .err()
        .unwrap();
    assert!(
        wrong_rows.to_string().contains("expected shape"),
        "{wrong_rows}"
    );
    assert!(Packed::load(&source, HEAD, &[G1_WIDTH / 2, G1_ROWS * 2]).is_err());
}

#[test]
fn g1_selector_accepts_only_the_pinned_head_descriptor() {
    let head = |name: &str, shape: [u64; 2], dtype: DType| TensorInfo {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
        range: 0..0,
    };
    let pinned = head("output.weight", [2_560, 248_320], DType::Q6K);
    assert_eq!(
        super::g1_head_form(&pinned).unwrap(),
        InputForm::PreparedOnce
    );
    for wrong in [
        head("output.weight", [2_560, 248_320], DType::Q8_0),
        head("output.weight", [2_560, 248_319], DType::Q6K),
        head("output.weight", [2_048, 248_320], DType::Q6K),
        head("attn_q.weight", [2_560, 248_320], DType::Q6K),
    ] {
        let error = super::g1_head_form(&wrong).unwrap_err();
        assert!(
            error.to_string().contains("experimental G1 head requires"),
            "{error}"
        );
    }
}
