//! Synthetic adapters at small widths: malformed cases, a nontrivial scale and the
//! fused GDN placement. Real shapes and the llama.cpp comparison are a later slice.

use super::*;
use crate::manifest::DType;

fn base_tensor(name: &str, in_features: u64, out_features: u64) -> TensorInfo {
    TensorInfo {
        name: name.to_owned(),
        shape: vec![in_features, out_features],
        dtype: DType::F32,
        range: 0..0,
    }
}

/// The digest the caller verified for a fixture pack; a configured expectation must name it.
const BASE_SHA256: [u8; 32] = [7; 32];

/// One GDN layer with fused `attn_qkv_gate` (12 rows: 8 qkv + 4 z, since `ssm_out`
/// reads 4), one QSA layer whose `attn_k` is 3×5 and one 32-wide `attn_q` for the dtype gate.
fn index() -> ShardIndex {
    let mut metadata = Metadata::new();
    metadata.insert(
        "general.architecture".into(),
        Value::Text(ARCHITECTURE.into()),
    );
    ShardIndex {
        metadata,
        tensors: vec![
            base_tensor("blk.0.attn_qkv_gate.weight", 4, 12),
            base_tensor("blk.0.ssm_out.weight", 4, 4),
            base_tensor("blk.2.attn_q.weight", 32, 4),
            base_tensor("blk.3.attn_k.weight", 3, 5),
            base_tensor("blk.3.ffn_down_exps.weight", 5, 3),
        ],
    }
}

fn inventory() -> Inventory {
    Inventory::from_index(&index(), &BASE_SHA256, None).unwrap()
}

#[test]
fn the_base_pack_hash_is_checked_before_the_inventory_is_built() {
    // The verified digest is mandatory; a configured expectation must name that same pack.
    assert!(Inventory::from_index(&index(), &BASE_SHA256, Some(&BASE_SHA256)).is_ok());
    let mut other = BASE_SHA256;
    other[0] ^= 1;
    let mismatch = Inventory::from_index(&index(), &BASE_SHA256, Some(&other)).unwrap_err();
    assert!(mismatch.contains("different base pack hash"), "{mismatch}");

    // Checked first: an index with no architecture still reports it, and reports the architecture
    // when there is no expectation to compare.
    let empty = ShardIndex {
        metadata: Metadata::new(),
        tensors: Vec::new(),
    };
    let mismatch = Inventory::from_index(&empty, &BASE_SHA256, Some(&other)).unwrap_err();
    assert!(mismatch.contains("different base pack hash"), "{mismatch}");
    let bare = Inventory::from_index(&empty, &BASE_SHA256, None).unwrap_err();
    assert!(bare.contains("general.architecture"), "{bare}");
}

enum Kv {
    Text(&'static str, String),
    F32(&'static str, f32),
    F64(&'static str, f64),
}

struct Writer {
    kvs: Vec<Kv>,
    /// Tensor name, shape, GGML type code and its packed bytes.
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl Writer {
    /// A minimal llama.cpp adapter, so each test changes only what it is about.
    fn new() -> Self {
        Self {
            kvs: vec![
                Kv::Text("general.type", "adapter".into()),
                Kv::Text("adapter.type", "lora".into()),
                Kv::Text("general.architecture", ARCHITECTURE.into()),
                Kv::F32("adapter.lora.alpha", 1.0),
            ],
            tensors: Vec::new(),
        }
    }

    fn set(&mut self, kv: Kv) {
        let key = match &kv {
            Kv::Text(key, _) | Kv::F32(key, _) | Kv::F64(key, _) => key,
        };
        self.kvs.retain(|existing| match existing {
            Kv::Text(existing, _) | Kv::F32(existing, _) | Kv::F64(existing, _) => existing != key,
        });
        self.kvs.push(kv);
    }

    fn drop(&mut self, key: &str) {
        self.kvs.retain(|existing| match existing {
            Kv::Text(existing, _) | Kv::F32(existing, _) | Kv::F64(existing, _) => existing != &key,
        });
    }

    fn tensor(&mut self, name: &str, shape: &[u64], values: Vec<f32>) {
        assert_eq!(values.len() as u64, shape.iter().product::<u64>());
        let packed = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.push(name, shape, 0, packed);
    }

    /// One tensor of any GGML type, with `bytes` zeroed bytes, to reach the dtype gate.
    fn raw(&mut self, name: &str, shape: &[u64], ggml_type: u32, bytes: usize) {
        self.push(name, shape, ggml_type, vec![0; bytes]);
    }

    fn push(&mut self, name: &str, shape: &[u64], ggml_type: u32, packed: Vec<u8>) {
        self.tensors
            .push((name.to_owned(), shape.to_vec(), ggml_type, packed));
    }

    /// One `.lora_a`/`.lora_b` pair. GGML dimension zero is contiguous, so `A` is an
    /// `[in, rank]` tensor of `rank` rows and `B` a `[rank, out]` tensor of `out` rows.
    fn pair(&mut self, base: &str, in_features: u64, rank: u64, out_features: u64) {
        self.tensor(
            &format!("{base}.lora_a"),
            &[in_features, rank],
            ramp(0.25, -0.5, (rank * in_features) as usize),
        );
        self.tensor(
            &format!("{base}.lora_b"),
            &[rank, out_features],
            ramp(0.5, 0.25, (out_features * rank) as usize),
        );
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.kvs.len() as u64).to_le_bytes());
        for kv in &self.kvs {
            match kv {
                Kv::Text(key, value) => {
                    text(&mut out, key);
                    out.extend(8u32.to_le_bytes());
                    text(&mut out, value);
                }
                Kv::F32(key, value) => {
                    text(&mut out, key);
                    out.extend(6u32.to_le_bytes());
                    out.extend(value.to_le_bytes());
                }
                Kv::F64(key, value) => {
                    text(&mut out, key);
                    out.extend(12u32.to_le_bytes());
                    out.extend(value.to_le_bytes());
                }
            }
        }
        let mut fields = Vec::new();
        for (name, shape, ggml_type, _) in &self.tensors {
            text(&mut out, name);
            out.extend((shape.len() as u32).to_le_bytes());
            for dim in shape {
                out.extend(dim.to_le_bytes());
            }
            out.extend(ggml_type.to_le_bytes());
            fields.push(out.len());
            out.extend(0u64.to_le_bytes());
        }
        // Tensor offsets are relative to the 32-byte-aligned data section.
        let data = out.len().next_multiple_of(32);
        out.resize(data, 0);
        let mut cursor = 0usize;
        for ((_, _, _, packed), field) in self.tensors.iter().zip(fields) {
            let offset = cursor.next_multiple_of(32);
            out[field..field + 8].copy_from_slice(&(offset as u64).to_le_bytes());
            out.resize(data + offset, 0);
            out.extend_from_slice(packed);
            cursor = offset + packed.len();
        }
        Ok(out)
    }

    fn load(&self) -> Result<Adapter, String> {
        load_gguf(&self.bytes()?, &inventory())
    }
}

fn ramp(step: f32, bias: f32, len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 * step + bias).collect()
}

fn text(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// `blk.3.attn_k` is 3×5 at rank 2 and alpha 4, so the intrinsic scale is 2.
fn attn_k() -> (Writer, [f32; 3]) {
    let mut writer = Writer::new();
    writer.set(Kv::F32("adapter.lora.alpha", 4.0));
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    (writer, [0.5, -1.25, 2.0])
}

/// f64 reference of `W₀x + Σ weight · s · B(Ax)` over stored factors.
fn reference(entry: &Entry, weight: f32, x: &[f32], w0x: &[f32]) -> Vec<f64> {
    let mut y = w0x
        .iter()
        .map(|&value| f64::from(value))
        .collect::<Vec<_>>();
    for contribution in &entry.contributions {
        let mid: Vec<f64> = contribution
            .a
            .chunks_exact(x.len())
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(&a, &x)| f64::from(a) * f64::from(x))
                    .sum()
            })
            .collect();
        let gain = f64::from(weight) * f64::from(contribution.scale);
        for (out, row) in y[contribution.rows.clone()]
            .iter_mut()
            .zip(contribution.b.chunks_exact(contribution.rank))
        {
            let delta: f64 = row
                .iter()
                .zip(&mid)
                .map(|(&b, &mid)| f64::from(b) * mid)
                .sum();
            *out += gain * delta;
        }
    }
    y
}

#[test]
fn a_scaled_delta_lands_in_the_full_base_output() {
    let (writer, x) = attn_k();
    let adapter = writer.load().unwrap();
    let entry = adapter.entries.get("blk.3.attn_k.weight").unwrap();
    assert_eq!((entry.in_features, entry.out_features), (3, 5));
    assert_eq!(entry.contributions[0].scale, 2.0);
    assert_eq!(entry.contributions[0].rows, 0..5);

    const W0X: [f32; 5] = [0.25, -0.5, 1.0, 0.0, 3.5];
    let mut y = W0X;
    adapter
        .apply("blk.3.attn_k.weight", 0.75, &x, &mut y)
        .unwrap();
    assert_ne!(y, W0X);
    for (&got, want) in y.iter().zip(reference(entry, 0.75, &x, &W0X)) {
        assert!(
            (f64::from(got) - want).abs() <= 1e-6,
            "{got} against {want}"
        );
    }
}

#[test]
fn the_fused_gdn_halves_add_to_their_own_rows() {
    let mut writer = Writer::new();
    writer.set(Kv::F32("adapter.lora.alpha", 2.0));
    // Independent ranks and alphas per half, as PEFT keeps them.
    writer.pair("blk.0.attn_qkv.weight", 4, 2, 8);
    writer.pair("blk.0.attn_gate.weight", 4, 1, 4);
    let adapter = writer.load().unwrap();
    let entry = adapter.entries.get("blk.0.attn_qkv_gate.weight").unwrap();
    assert_eq!(entry.contributions.len(), 2);
    // Adapter tensor-name order: `attn_gate` first, then `attn_qkv`.
    assert_eq!(entry.contributions[0].rows, 8..12);
    assert_eq!(entry.contributions[0].scale, 2.0); // alpha 2 / rank 1
    assert_eq!(entry.contributions[1].rows, 0..8);
    assert_eq!(entry.contributions[1].scale, 1.0); // alpha 2 / rank 2

    let x = [0.5, -1.0, 0.25, 2.0];
    let mut w0x = [0f32; 12];
    for (index, value) in w0x.iter_mut().enumerate() {
        *value = index as f32 * 0.5;
    }
    let before = w0x;
    adapter
        .apply("blk.0.attn_qkv_gate.weight", 0.5, &x, &mut w0x)
        .unwrap();
    for (&got, want) in w0x.iter().zip(reference(entry, 0.5, &x, &before)) {
        assert!(
            (f64::from(got) - want).abs() <= 1e-6,
            "{got} against {want}"
        );
    }
    // Both halves moved, which only holds if each contribution wrote its own rows.
    assert_ne!(w0x[..8], before[..8]);
    assert_ne!(w0x[8..], before[8..]);
}

#[test]
fn a_missing_target_or_zero_weight_changes_nothing() {
    let (writer, x) = attn_k();
    let adapter = writer.load().unwrap();
    const W0X: [f32; 5] = [0.25, -0.5, 1.0, 0.0, 3.5];
    let mut y = W0X;
    // No contribution for this projection, but the weight is still validated.
    adapter
        .apply("blk.3.attn_output.weight", 1.0, &x, &mut y)
        .unwrap();
    adapter
        .apply("blk.3.attn_k.weight", 0.0, &x, &mut y)
        .unwrap();
    adapter
        .apply("blk.3.attn_k.weight", -0.0, &x, &mut y)
        .unwrap();
    assert_eq!(y, W0X);

    assert!(
        adapter
            .apply("blk.3.attn_k.weight", f32::NAN, &x, &mut y)
            .is_err()
    );
    assert!(
        adapter
            .apply("blk.3.attn_k.weight", 1.0, &x[..2], &mut y)
            .is_err()
    );
    assert!(
        adapter
            .apply("blk.3.attn_k.weight", 1.0, &x, &mut y[..4])
            .is_err()
    );
    assert_eq!(y, W0X);
}

#[test]
fn malformed_adapters_fail_closed() {
    let mut writer = Writer::new();
    writer.set(Kv::Text("general.type", "model".into()));
    assert!(writer.load().unwrap_err().contains("general.type"));

    let mut writer = Writer::new();
    writer.set(Kv::Text("adapter.type", "cpa".into()));
    assert!(writer.load().unwrap_err().contains("adapter.type"));

    let mut writer = Writer::new();
    writer.drop("general.architecture");
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    assert!(writer.load().unwrap_err().contains("general.architecture"));

    let mut writer = Writer::new();
    writer.set(Kv::Text("adapter.lora.alpha", "4".into()));
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    assert!(writer.load().unwrap_err().contains("adapter.lora.alpha"));

    // The aLoRA sequence has no meaning here.
    let mut writer = Writer::new();
    writer
        .kvs
        .push(Kv::F32("adapter.alora.invocation_tokens", 1.0));
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    assert!(writer.load().unwrap_err().contains("aLoRA invocation"));

    // M1 applies no additive norm vectors, so it refuses instead of skipping.
    let mut writer = Writer::new();
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    writer.tensor("blk.3.attn_q_norm.weight", &[3], ramp(0.1, 0.0, 3));
    assert!(writer.load().unwrap_err().contains("not a LoRA factor"));

    let writer = Writer::new();
    assert!(writer.load().unwrap_err().contains("no LoRA factors"));

    let mut writer = Writer::new();
    writer.tensor("blk.3.attn_k.weight.lora_a", &[3, 2], ramp(0.1, 0.0, 6));
    assert!(writer.load().unwrap_err().contains("missing its lora_b"));

    // A pair whose ranks disagree, which llama.cpp calls a missing transpose.
    let mut writer = Writer::new();
    writer.tensor("blk.3.attn_k.weight.lora_a", &[3, 2], ramp(0.1, 0.0, 6));
    writer.tensor("blk.3.attn_k.weight.lora_b", &[3, 5], ramp(0.1, 0.0, 15));
    assert!(writer.load().unwrap_err().contains("disagree on the rank"));

    // `in` does not match the base projection.
    let mut writer = Writer::new();
    writer.pair("blk.3.attn_k.weight", 4, 2, 5);
    assert!(writer.load().unwrap_err().contains("3×5"));

    // A factor that is not a matrix.
    let mut writer = Writer::new();
    writer.tensor("blk.3.attn_k.weight.lora_a", &[6], ramp(0.1, 0.0, 6));
    writer.tensor("blk.3.attn_k.weight.lora_b", &[2, 5], ramp(0.1, 0.0, 10));
    assert!(writer.load().unwrap_err().contains("not a matrix"));

    let mut writer = Writer::new();
    let mut a = ramp(0.1, 0.0, 6);
    a[4] = f32::INFINITY;
    writer.tensor("blk.3.attn_k.weight.lora_a", &[3, 2], a);
    writer.tensor("blk.3.attn_k.weight.lora_b", &[2, 5], ramp(0.1, 0.0, 10));
    assert!(writer.load().unwrap_err().contains("not finite"));

    // A zero alpha is llama.cpp's no-scale case; a nonzero one that only an `f64` can hold must not
    // silently become it.
    let mut writer = Writer::new();
    writer.set(Kv::F32("adapter.lora.alpha", 0.0));
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    assert_eq!(
        writer.load().unwrap().entries["blk.3.attn_k.weight"].contributions[0].scale,
        1.0
    );
    let mut writer = Writer::new();
    writer.set(Kv::F64("adapter.lora.alpha", 1e-320));
    writer.pair("blk.3.attn_k.weight", 3, 2, 5);
    assert!(writer.load().unwrap_err().contains("adapter.lora.alpha"));

    // Factors are dense, as llama.cpp writes them, so a quantized one is refused.
    let mut writer = Writer::new();
    writer.raw("blk.2.attn_q.weight.lora_a", &[32, 2], 8, 68); // GGML_TYPE_Q8_0
    writer.tensor("blk.2.attn_q.weight.lora_b", &[2, 4], ramp(0.1, 0.0, 8));
    assert!(writer.load().unwrap_err().contains("not F32, F16 or BF16"));

    // Routed-expert and HC adapters are not specified, and a wrong layer or
    // projection is absent from this pack.
    for (name, reason) in [
        ("blk.3.ffn_down_exps.weight", "routed-expert"),
        ("blk.3.hc_gate.weight", "HC"),
        ("blk.3.attn_v.weight", "not a canonical projection"),
        ("blk.07.attn_k.weight", "not blk."),
    ] {
        let mut writer = Writer::new();
        writer.pair(name, 3, 1, 5);
        assert!(writer.load().unwrap_err().contains(reason), "{name}");
    }

    // A fused contribution and one of its halves write the same rows.
    let mut writer = Writer::new();
    writer.pair("blk.0.attn_qkv_gate.weight", 4, 1, 12);
    writer.pair("blk.0.attn_gate.weight", 4, 1, 4);
    assert!(writer.load().unwrap_err().contains("overlapping rows"));
}

#[test]
fn configured_weights_reject_duplicates_and_non_finite_values() {
    assert_eq!(validate_weights([("swift", 0.5), ("uncen", 1.0)]), Ok(()));
    // A zero weight is the no-op case, not an error.
    assert_eq!(validate_weights([("swift", 0.0)]), Ok(()));
    assert!(
        validate_weights([("swift", 0.5), ("swift", 1.0)])
            .unwrap_err()
            .contains("configured twice")
    );
    assert!(
        validate_weights([("swift", f32::NAN)])
            .unwrap_err()
            .contains("non-finite weight")
    );
}

// ---------------------------------------------------------------------------------------
// PEFT safetensors adapters. The GDN fixture uses the pinned pack's head layout: 16 key
// heads, 2 value heads per group and 128 values per head, so a V block is 4096 values, `q`
// and `k` are 2048 each and the fused GDN projection is 12288 rows.

const KEY_HEADS: usize = 16;
const PER_KEY: usize = 2;
const HEAD_DIM: usize = 128;
/// One `q` or `k` half.
const QK: usize = KEY_HEADS * HEAD_DIM;
/// Every value head of every group.
const V: usize = KEY_HEADS * PER_KEY * HEAD_DIM;
/// The first row of the V block and of the `z` half in the fused projection.
const V_START: usize = 2 * QK;
const Z_START: usize = 2 * QK + V;

const GDN: &str = "base_model.model.model.layers.0.linear_attn";
const QSA: &str = "base_model.model.model.layers.1.self_attn.q_proj";

/// The grouped V position the tiled position `t` comes from: tiled head `h` is grouped head
/// `(h % key_heads) · per_key + h / key_heads`.
fn grouped_at(tiled: usize) -> usize {
    let (head, lane) = (tiled / HEAD_DIM, tiled % HEAD_DIM);
    (head % KEY_HEADS * PER_KEY + head / KEY_HEADS) * HEAD_DIM + lane
}

fn peft_index() -> ShardIndex {
    peft_index_with("group_count", KEY_HEADS as u64)
}

/// The same pack with one `ssm` key replaced, to reach a layout that disagrees with it.
fn peft_index_with(key: &str, value: u64) -> ShardIndex {
    let mut metadata = Metadata::new();
    metadata.insert(
        "general.architecture".into(),
        Value::Text(ARCHITECTURE.into()),
    );
    for (name, ssm) in [
        ("group_count", KEY_HEADS as u64),
        ("time_step_rank", (KEY_HEADS * PER_KEY) as u64),
        ("state_size", HEAD_DIM as u64),
    ] {
        let ssm = if name == key { value } else { ssm };
        metadata.insert(format!("{ARCHITECTURE}.ssm.{name}"), Value::Uint(ssm));
    }
    ShardIndex {
        metadata,
        tensors: vec![
            base_tensor("blk.0.attn_qkv_gate.weight", 1, (2 * QK + 2 * V) as u64),
            base_tensor("blk.0.ssm_out.weight", V as u64, 1),
            base_tensor("blk.1.attn_q.weight", 2, 3),
        ],
    }
}

fn peft_inventory() -> Inventory {
    Inventory::from_index(&peft_index(), &BASE_SHA256, None).unwrap()
}

/// One `.safetensors` file of `F32` entries, offsets assigned in argument order.
fn safetensors(tensors: &[(&str, &[u64], &[f32])]) -> Vec<u8> {
    let mut entries = String::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        if !entries.is_empty() {
            entries.push(',');
        }
        let begin = data.len();
        data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        entries.push_str(&format!(
            "{name:?}: {{\"dtype\": \"F32\", \"shape\": {shape:?}, \"data_offsets\": [{begin}, {}]}}",
            data.len()
        ));
    }
    assemble(&format!("{{{entries}}}"), &data)
}

/// One `.safetensors` file of rank-1 factor pairs: `(module path, A, B)`, `A` shaped
/// `[1, in]` and `B` `[out, 1]` from the value counts.
fn factors(pairs: &[(&str, &[f32], &[f32])]) -> Vec<u8> {
    let mut entries = String::new();
    let mut data = Vec::new();
    for (path, a, b) in pairs {
        for (name, shape, values) in [
            ("lora_A.weight", [1, a.len() as u64], *a),
            ("lora_B.weight", [b.len() as u64, 1], *b),
        ] {
            if !entries.is_empty() {
                entries.push(',');
            }
            let begin = data.len();
            data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            entries.push_str(&format!(
                "{:?}: {{\"dtype\": \"F32\", \"shape\": {shape:?}, \"data_offsets\": [{begin}, {}]}}",
                format!("{path}.{name}"),
                data.len()
            ));
        }
    }
    assemble(&format!("{{{entries}}}"), &data)
}

fn assemble(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn config_json(r: u64, alpha: &str) -> Vec<u8> {
    format!("{{\"peft_type\": \"LORA\", \"r\": {r}, \"lora_alpha\": {alpha}}}").into_bytes()
}

/// The whole V block of both GDN axes reports which grouped row it reads: `q` and `k` keep the
/// grouped order and the value heads follow the base pack's tiled layout. Distinct `A` values
/// catch one factor pair being permuted with the other's `A`.
#[test]
fn peft_gdn_factors_follow_the_base_pack_v_layout() {
    const QKV: f32 = 2.0;
    const Z: f32 = 5.0;
    let qkv_rows: Vec<f32> = (0..V_START + V).map(|row| row as f32).collect();
    let z_rows: Vec<f32> = (0..V).map(|row| row as f32).collect();
    let out_columns: Vec<f32> = (0..V).map(|column| column as f32).collect();
    let bytes = factors(&[
        (&format!("{GDN}.in_proj_qkv"), &[QKV], &qkv_rows),
        (&format!("{GDN}.in_proj_z"), &[Z], &z_rows),
        (&format!("{GDN}.out_proj"), &out_columns, &[1.0]),
    ]);
    let adapter = peft::load_peft(&bytes, &config_json(1, "1"), &peft_inventory()).unwrap();

    // Unit rank and alpha: each row of the fused output is the grouped row it read, times its own
    // factor's `A`.
    let mut y = vec![0f32; Z_START + V];
    adapter
        .apply("blk.0.attn_qkv_gate.weight", 1.0, &[1.0], &mut y)
        .unwrap();
    let want: Vec<f32> = (0..Z_START + V)
        .map(|row| match row {
            row if row < V_START => QKV * row as f32,
            row if row < Z_START => QKV * (V_START + grouped_at(row - V_START)) as f32,
            row => Z * grouped_at(row - Z_START) as f32,
        })
        .collect();
    assert_eq!(y, want);

    // Two named head positions of the real layout: tiled head 3 is value head 0 of group 3, which
    // sits at grouped head 6, and tiled head 16 is value head 1 of group 0, at 1.
    assert_eq!(grouped_at(3 * HEAD_DIM + 5), 6 * HEAD_DIM + 5);
    assert_eq!(grouped_at(KEY_HEADS * HEAD_DIM + 7), HEAD_DIM + 7);

    // The `ssm_out` input columns follow the same order: a one-hot input reads the grouped column
    // the tiled position names.
    for column in [0, 3 * HEAD_DIM + 5, V - 1] {
        let mut x = vec![0f32; V];
        x[column] = 1.0;
        let mut y = [0f32];
        adapter
            .apply("blk.0.ssm_out.weight", 1.0, &x, &mut y)
            .unwrap();
        assert_eq!(y[0], grouped_at(column) as f32, "column {column}");
    }
}

/// `F16` and `BF16` factors decode like `F32` ones, and alpha scales every contribution once.
#[test]
fn peft_decodes_f16_and_bf16_and_scales_by_alpha() {
    // `A` is `F16` (0.5, -2.0) and `B` `BF16` (1.0, 0.25, -3.0), all exact.
    let (a_name, b_name) = (
        format!("{QSA}.lora_A.weight"),
        format!("{QSA}.lora_B.weight"),
    );
    let bytes = assemble(
        &format!(
            "{{{a_name:?}: {{\"dtype\": \"F16\", \"shape\": [1, 2], \"data_offsets\": [0, 4]}}, \
              {b_name:?}: {{\"dtype\": \"BF16\", \"shape\": [3, 1], \"data_offsets\": [4, 10]}}}}"
        ),
        &[0x00, 0x38, 0x00, 0xc0, 0x80, 0x3f, 0x80, 0x3e, 0x40, 0xc0],
    );
    let adapter = peft::load_peft(&bytes, &config_json(1, "4"), &peft_inventory()).unwrap();
    let entry = adapter.entries.get("blk.1.attn_q.weight").unwrap();
    assert_eq!((entry.in_features, entry.out_features), (2, 3));
    assert_eq!(entry.contributions[0].scale, 4.0);

    // A·x = 0.5·2 - 2·1 = -1, so the delta is 4·B·(-1).
    let mut y = [1f32, 2.0, 3.0];
    adapter
        .apply("blk.1.attn_q.weight", 1.0, &[2.0, 1.0], &mut y)
        .unwrap();
    assert_eq!(y, [-3.0, 1.0, 15.0]);
}

/// The module path is accepted under the PEFT wrapper, the causal model's language-model wrapper
/// and bare, and the same projection under two wrappers is a duplicate.
#[test]
fn peft_accepts_the_three_module_paths_and_refuses_duplicates() {
    let inventory = peft_inventory();
    for path in [
        "base_model.model.model.layers.1.self_attn.q_proj",
        "base_model.model.model.language_model.layers.1.self_attn.q_proj",
        "base_model.model.layers.1.self_attn.q_proj",
        "layers.1.self_attn.q_proj",
    ] {
        let bytes = factors(&[(path, &[1.0, 0.5], &[1.0, 2.0, -1.0])]);
        let adapter = peft::load_peft(&bytes, &config_json(1, "1"), &inventory).unwrap();
        let entry = adapter.entries.get("blk.1.attn_q.weight").unwrap();
        assert_eq!(entry.contributions[0].a, [1.0, 0.5], "{path}");
    }

    // Two module paths for one projection cannot both apply.
    let duplicated = factors(&[
        (
            "base_model.model.layers.1.self_attn.q_proj",
            &[1.0, 0.5],
            &[1.0, 2.0, -1.0],
        ),
        (
            "model.layers.1.self_attn.q_proj",
            &[1.0, 0.5],
            &[1.0, 2.0, -1.0],
        ),
    ]);
    assert!(
        peft::load_peft(&duplicated, &config_json(1, "1"), &inventory)
            .unwrap_err()
            .contains("more than one lora_A")
    );
}

#[test]
fn peft_refusals_fail_closed() {
    let inventory = peft_inventory();
    let config = config_json(1, "1");
    let ok = factors(&[(QSA, &[1.0, 2.0], &[1.0, 2.0, 3.0])]);
    let load = |bytes: &[u8]| peft::load_peft(bytes, &config, &inventory);
    assert!(load(&ok).is_ok());

    let (a_name, b_name) = (
        format!("{QSA}.lora_A.weight"),
        format!("{QSA}.lora_B.weight"),
    );
    // One entry of a hand-written header over `data` zero bytes, and the valid pair with other
    // offsets.
    let entry =
        |body: &str, data: usize| assemble(&format!("{{{a_name:?}: {body}}}"), &vec![0u8; data]);
    let two = |a: &str, b: &str, data: usize| {
        assemble(
            &format!(
                "{{{a_name:?}: {{\"dtype\": \"F32\", \"shape\": [1, 2], \"data_offsets\": {a}}}, \
                  {b_name:?}: {{\"dtype\": \"F32\", \"shape\": [3, 1], \"data_offsets\": {b}}}}}"
            ),
            &vec![0u8; data],
        )
    };
    let mut overrun = ok.clone();
    overrun[..8].copy_from_slice(&(ok.len() as u64).to_le_bytes());
    let mut cases = vec![
        // Framing, duplicate keys and header values that are not tensors.
        (ok[..4].to_vec(), "8-byte header"),
        (overrun, "header length exceeds the file"),
        (assemble("{}", &[]), "no LoRA factors"),
        (
            assemble(
                &format!(
                    "{{{a_name:?}: {{\"dtype\": \"F32\", \"shape\": [1, 2], \"data_offsets\": [0, 8]}}, \
                      {a_name:?}: {{\"dtype\": \"F32\", \"shape\": [2, 1], \"data_offsets\": [0, 8]}}}}"
                ),
                &[0u8; 8],
            ),
            "duplicate key",
        ),
        // A field repeated in one entry leaves serde no way to keep the first, so the entry
        // matches nothing.
        (
            assemble(
                &format!(
                    "{{{a_name:?}: {{\"dtype\": \"F32\", \"shape\": [1, 2], \"shape\": [2, 1], \"data_offsets\": [0, 8]}}, \
                      {b_name:?}: {{\"dtype\": \"F32\", \"shape\": [3, 1], \"data_offsets\": [8, 20]}}}}"
                ),
                &[0u8; 20],
            ),
            "did not match any variant",
        ),
        (entry("{}", 0), "is not a tensor"),
        (entry("{\"format\": \"pt\"}", 0), "is not a tensor"),
        // Two entries that do not tile the buffer: a hole, an overlap and trailing bytes.
        (two("[0, 8]", "[12, 24]", 24), "do not tile"),
        (two("[0, 8]", "[4, 16]", 16), "do not tile"),
        (two("[0, 8]", "[8, 20]", 24), "tile 20"),
        // One entry whose shape, type, declared size or range this slice does not accept.
        (
            entry(
                "{\"dtype\": \"F32\", \"shape\": [1, 2, 1], \"data_offsets\": [0, 8]}",
                8,
            ),
            "not rank 2",
        ),
        (
            entry(
                "{\"dtype\": \"F32\", \"shape\": [0, 2], \"data_offsets\": [0, 8]}",
                8,
            ),
            "zero or unaddressable",
        ),
        (
            entry(
                "{\"dtype\": \"I32\", \"shape\": [1, 2], \"data_offsets\": [0, 8]}",
                8,
            ),
            "not F32, F16 or BF16",
        ),
        (
            entry(
                "{\"dtype\": \"F32\", \"shape\": [1, 2], \"data_offsets\": [0, 4]}",
                8,
            ),
            "rows need 8",
        ),
        (
            entry(
                "{\"dtype\": \"F32\", \"shape\": [1, 2], \"data_offsets\": [0, 8]}",
                4,
            ),
            "outside the data buffer",
        ),
        // A pair missing its other factor, a rank that disagrees with `r`, widths that disagree
        // with the base projection, and a factor value that is not finite.
        (
            safetensors(&[(&a_name, &[1, 2], &[1.0, 2.0])]),
            "missing its lora_B",
        ),
        (
            safetensors(&[(&a_name, &[2, 2], &[0.0; 4]), (&b_name, &[3, 2], &[0.0; 6])]),
            "declares r = 1",
        ),
        (
            safetensors(&[(&a_name, &[1, 5], &[0.0; 5]), (&b_name, &[4, 1], &[0.0; 4])]),
            "2×3",
        ),
        (
            safetensors(&[
                (&a_name, &[1, 2], &[1.0, 2.0]),
                (&b_name, &[3, 1], &[1.0, f32::INFINITY, 2.0]),
            ]),
            "not finite",
        ),
    ];
    // Names whose role, module or layer this architecture does not apply.
    for (name, reason) in [
        (
            "base_model.model.model.layers.1.self_attn.q_proj.base_layer.weight",
            "not a PEFT LoRA factor",
        ),
        (
            "base_model.model.model.layers.1.linear_attn.in_proj_a.lora_A.weight",
            "in_proj_a",
        ),
        (
            "base_model.model.model.layers.1.linear_attn.in_proj_qkvz.lora_A.weight",
            "in_proj_qkvz",
        ),
        (
            "base_model.model.model.layers.01.self_attn.q_proj.lora_A.weight",
            "non-canonical layer",
        ),
        (
            "base_model.model.model.embed_tokens.lora_A.weight",
            "is not layers.",
        ),
    ] {
        cases.push((safetensors(&[(name, &[1, 2], &[1.0, 2.0])]), reason));
    }
    for (bytes, reason) in cases {
        let error = load(&bytes).unwrap_err();
        assert!(error.contains(reason), "{reason}: {error}");
    }

    // The config must be plain LoRA, and each feature off with the value of its own type.
    for (field, value, reason) in [
        ("peft_type", "\"ADALORA\"", "is not LORA"),
        ("use_dora", "true", "use_dora"),
        ("use_dora", "\"false\"", "use_dora"),
        ("use_qalora", "true", "use_qalora"),
        ("fan_in_fan_out", "true", "fan_in_fan_out"),
        ("bias", "\"all\"", "bias"),
        ("invocation_string", "\"<swift>\"", "invocation_string"),
        ("alora_invocation_tokens", "[1]", "alora_invocation_tokens"),
        ("modules_to_save", "[\"lm_head\"]", "modules_to_save"),
        ("layer_replication", "[[0, 2, 1]]", "layer_replication"),
        ("rank_pattern", "{\"q\": 8}", "rank_pattern"),
        ("alpha_pattern", "{\"q\": 8}", "alpha_pattern"),
        // A pattern map is not a module list, and the other way round.
        ("rank_pattern", "[]", "rank_pattern"),
        ("modules_to_save", "{}", "modules_to_save"),
    ] {
        let config = format!("{{\"r\": 1, \"lora_alpha\": 1, \"{field}\": {value}}}");
        let error = peft::load_peft(&ok, config.as_bytes(), &inventory).unwrap_err();
        assert!(error.contains(reason), "{config}: {error}");
    }
    for (config, reason) in [
        (
            "{\"r\": 0, \"lora_alpha\": 1}",
            "r must be a positive integer",
        ),
        (
            "{\"r\": 1.5, \"lora_alpha\": 1}",
            "r must be a positive integer",
        ),
        ("{\"lora_alpha\": 1}", "r must be a positive integer"),
        (
            "{\"r\": 1, \"lora_alpha\": 0}",
            "lora_alpha must be a positive finite",
        ),
        // Finite as an `f64`, infinite as the `f32` the factors scale by.
        (
            "{\"r\": 1, \"lora_alpha\": 1e40}",
            "lora_alpha must be a positive finite",
        ),
        (
            "{\"r\": 1, \"lora_alpha\": \"1\"}",
            "lora_alpha must be a positive finite",
        ),
        ("{\"r\": 1}", "lora_alpha must be a positive finite"),
        ("[]", "adapter_config.json"),
        ("{\"r\": 1, \"r\": 2, \"lora_alpha\": 1}", "duplicate key"),
    ] {
        let error = peft::load_peft(&ok, config.as_bytes(), &inventory).unwrap_err();
        assert!(error.contains(reason), "{config}: {error}");
    }
    // Plain-LoRA defaults and unrelated bookkeeping are not features.
    assert!(
        peft::load_peft(
            &ok,
            b"{\"peft_type\": \"LORA\", \"r\": 1, \"lora_alpha\": 1, \"use_dora\": false, \"bias\": \"none\", \
              \"modules_to_save\": null, \"rank_pattern\": {}, \"invocation_string\": null, \
              \"base_model_name_or_path\": \"x\", \"lora_dropout\": 0.05, \"target_modules\": [\"q_proj\"]}",
            &inventory,
        )
        .is_ok()
    );
}

/// The GDN layout must agree with the pack it is read from: a pack that already stores the V heads
/// grouped has no tiled order to reach, and stale `ssm` metadata cannot permute a factor whose V
/// part is not exactly one block of it.
#[test]
fn peft_gdn_layout_disagreements_fail_closed() {
    let z_pair = factors(&[(&format!("{GDN}.in_proj_z"), &[1.0], &vec![0.0; V])]);

    let mut index = peft_index();
    index
        .metadata
        .insert("prism.hadamard.gdn_v_grouped".into(), Value::Bool(true));
    let inventory = Inventory::from_index(&index, &BASE_SHA256, None).unwrap();
    let error = peft::load_peft(&z_pair, &config_json(1, "1"), &inventory).unwrap_err();
    assert!(error.contains("prism.hadamard.gdn_v_grouped"), "{error}");

    // A key that is not a bool is malformed rather than silently tiled.
    index
        .metadata
        .insert("prism.hadamard.gdn_v_grouped".into(), Value::Uint(1));
    assert!(
        Inventory::from_index(&index, &BASE_SHA256, None)
            .unwrap_err()
            .contains("is not a bool")
    );

    for (module, key, value, in_features, out_features, reason) in [
        (
            "in_proj_qkv",
            "group_count",
            (KEY_HEADS / 2) as u64,
            1,
            2 * QK + V,
            "q/k rows",
        ),
        (
            "in_proj_z",
            "state_size",
            (HEAD_DIM / 2) as u64,
            1,
            V,
            "V rows",
        ),
        (
            "out_proj",
            "state_size",
            (HEAD_DIM / 2) as u64,
            V,
            1,
            "V columns",
        ),
    ] {
        let (a, b) = (vec![0f32; in_features], vec![0f32; out_features]);
        let bytes = factors(&[(&format!("{GDN}.{module}"), &a, &b)]);
        let index = peft_index_with(key, value);
        let inventory = Inventory::from_index(&index, &BASE_SHA256, None).unwrap();
        let error = peft::load_peft(&bytes, &config_json(1, "1"), &inventory).unwrap_err();
        assert!(error.contains(reason), "{module}: {error}");
    }
}
