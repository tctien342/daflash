use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

const PIN: &str = "918fe468dbaae80bcdaf975c1b368023f2578ead";
const MANIFEST_SHA: &str = "dfef6e2c470d1b86e94c2d5ca54ea2cbace3bae653002f988e6cbdadabffe6e9";
const VECTORS_SHA: &str = "a7cdeb3124b1e7688b8b2c25e8485795e20cb485916eccfb70d1ccfae1773767";
const RECEIPT_SHA: &str = "9f02683998362dbccb884a3d581aa89987373fd5a7f434db67d17f80a6887bd8";
// Synthetic fixture criterion only. Native NEON uses a different reduction.
const MAC_ABS_LIMIT: f64 = 2.0e-5;

fn authenticate(bytes: &[u8], expected: &str) {
    assert_eq!(format!("{:x}", Sha256::digest(bytes)), expected);
}

fn q6k(data: &Value) -> &Value {
    data["types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["type"] == "q6_K")
        .unwrap()
}

fn checked_slice<'a>(
    blob: &'a [u8],
    desc: &Value,
    expected_len: usize,
    expected_sha: &Value,
) -> &'a [u8] {
    let offset = usize::try_from(desc["offset"].as_u64().unwrap()).unwrap();
    let len = usize::try_from(desc["len"].as_u64().unwrap()).unwrap();
    assert_eq!(len, expected_len);
    let bytes = blob.get(offset..offset.checked_add(len).unwrap()).unwrap();
    assert_eq!(desc["sha256"], *expected_sha);
    authenticate(bytes, expected_sha.as_str().unwrap());
    bytes
}

#[test]
#[ignore = "requires the retained authenticated synthetic bundle; see q6k_projection/README.md"]
fn replay_retained_q6k_vectors() {
    let root = PathBuf::from(env::var_os("DAFLASH_QDOT_ROOT").expect("set DAFLASH_QDOT_ROOT"));
    let bundle = root.join("quant-dot-vectors-v2");
    let manifest = fs::read(bundle.join("manifest.json")).unwrap();
    let blob = fs::read(bundle.join("vectors.bin")).unwrap();
    let receipt = fs::read(root.join("quant-dot-run-final/quant-dot-results.json")).unwrap();
    authenticate(&manifest, MANIFEST_SHA);
    authenticate(&blob, VECTORS_SHA);
    authenticate(&receipt, RECEIPT_SHA);
    let m: Value = serde_json::from_slice(&manifest).unwrap();
    let r: Value = serde_json::from_slice(&receipt).unwrap();
    assert_eq!(m["format"], "qfn-quant-dot-vectors/1");
    assert_eq!(m["pin"]["commit"], PIN);
    assert_eq!(m["host"]["os"], r["host_os"]);
    assert_eq!(m["host"]["caps"], r["host_caps"]);
    assert_eq!(m["vectors"]["bytes"], blob.len());
    assert_eq!(m["vectors"]["sha256"], VECTORS_SHA);
    assert_eq!(r["llama_commit"], PIN);
    assert_eq!(r["controls_ok"], true);

    let (m, r) = (q6k(&m), q6k(&r));
    for key in [
        "vec_dot_type",
        "n",
        "blck",
        "type_size",
        "weight_packed_sha256",
    ] {
        assert_eq!(m[key], r[key], "{key}");
    }
    assert_eq!(r["type_id"], 14);
    assert_eq!(m["vec_dot_type"], "q8_K");
    assert_eq!(m["vec_dot_blck"], 256);
    assert_eq!(m["vec_dot_type_size"], 292);
    assert_eq!(m["blck"], 256);
    assert_eq!(m["type_size"], 210);
    let n = usize::try_from(m["n"].as_u64().unwrap()).unwrap();
    assert!(n >= 3 * 256 && n.is_multiple_of(256));
    let blocks = n / 256;
    let rows = m["cases"].as_array().unwrap();
    let old = r["cases"].as_array().unwrap();
    let cases = [
        "dyadic_grid",
        "q8_ties",
        "zero_scale",
        "signed_extremes",
        "random",
    ];
    assert_eq!(rows.len(), cases.len());
    assert_eq!(old.len(), cases.len());
    let mut max_mac = 0.0f64;
    let mut max_oracle = 0.0f64;
    for ((case, row), old) in cases.into_iter().zip(rows).zip(old) {
        assert_eq!(row["case"], case);
        assert_eq!(old["case"], case);
        let weights = checked_slice(
            &blob,
            &row["weights"],
            blocks * 210,
            &m["weight_packed_sha256"],
        );
        let act = checked_slice(&blob, &row["act"], n * 4, &old["act_sha256"]);
        let native = checked_slice(&blob, &row["act_q"], blocks * 292, &old["act_q_sha256"]);
        let input: Vec<_> = act
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        // Keep the authenticated row first for the GGML comparison. Reverse
        // the block order for a distinct second row using the same input.
        let mut matrix = weights.to_vec();
        matrix.extend(weights.chunks_exact(210).rev().flatten());
        let projection = Q6KProjection::new(case, DType::Q6K, n, 2, &matrix).unwrap();
        let prepared = projection.prepare(&input).unwrap();
        assert_eq!(
            activation_bytes(&prepared),
            native,
            "{case}: prepared bytes"
        );
        let values = projection.project(&prepared).unwrap();
        assert_eq!(values.len(), 2);
        let oracle = assert_oracle(values[0], weights, native);
        let oracle_reversed = assert_oracle(values[1], &matrix[weights.len()..], native);
        max_oracle = max_oracle.max((f64::from(values[0]) - oracle).abs());
        max_oracle = max_oracle.max((f64::from(values[1]) - oracle_reversed).abs());
        let deq = row["expected_dot_deq_f64"].as_f64().unwrap();
        assert_eq!(row["expected_dot_deq_f64"], old["dot_deq_f64"]);
        // At most decimal parsing roundoff in the saved C f64 result.
        assert!(
            (oracle - deq).abs() <= 2.0 * f64::EPSILON * deq.abs(),
            "{case}: decoded operands"
        );
        let mac = row["expected_upstream"].as_f64().unwrap();
        assert_eq!(mac as f32, old["upstream"].as_f64().unwrap() as f32);
        let delta = (f64::from(values[0]) - mac).abs();
        assert!(delta <= MAC_ABS_LIMIT, "{case}: native difference {delta}");
        max_mac = max_mac.max(delta);
        if case == "zero_scale" {
            assert_eq!(values, [0.0; 2]);
            assert_eq!(mac, 0.0);
        }
        println!(
            "{case}: packed={:.9e} Mac={mac:.9e} C_decode_f64={deq:.9e}",
            values[0]
        );
    }
    println!(
        "5 Q6_K vectors / 10 rows; {blocks} blocks per row; 5/5 prepared encodings matched; max abs Mac={max_mac:.9e}, oracle={max_oracle:.9e}"
    );
}
