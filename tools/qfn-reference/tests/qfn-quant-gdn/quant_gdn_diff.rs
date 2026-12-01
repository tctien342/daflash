//! Private DEV-02 / KER-04 harness; copied only into an isolated test crate.

use std::{
    cell::Cell,
    env,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
};

use sha2::{Digest, Sha256};

use crate::{kernels::decode_row, loader::VerifiedShard, manifest::DType};

use super::{QfnCpu, f32_diff::reduced_config};

const PROJECTION: &str = "blk.0.ssm_out.weight";
const TOKENS: [u32; 12] = [7, 3, 11, 7, 5, 19, 2, 22, 7, 13, 3, 5];

thread_local! {
    static PREPARED: Cell<bool> = const { Cell::new(false) };
    static HITS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn use_prepared(name: &str, dtype: DType) -> bool {
    if !PREPARED.get() || name != PROJECTION {
        return false;
    }
    assert_eq!(dtype, DType::Q8_0);
    HITS.set(HITS.get() + 1);
    true
}

fn open_fixture(env_name: &str) -> VerifiedShard {
    let path = PathBuf::from(env::var_os(env_name).expect(env_name));
    let len = path.metadata().unwrap().len();
    assert!(len < 8 * 1024 * 1024, "only the reduced synthetic fixture");
    let hash = Sha256::digest(fs::read(&path).unwrap());
    VerifiedShard::open(&path, len, hash.into()).unwrap()
}

fn verify(base: &VerifiedShard, packed: &VerifiedShard, twin: &VerifiedShard) {
    let original = base.index();
    assert_eq!(original.tensors.len(), 1224);
    for fixture in [packed, twin] {
        assert_eq!(fixture.index().metadata, original.metadata);
        assert_eq!(fixture.index().tensors.len(), original.tensors.len());
    }
    let mut unchanged = 0;
    for ((a, b), c) in original
        .tensors
        .iter()
        .zip(&packed.index().tensors)
        .zip(&twin.index().tensors)
    {
        assert_eq!(a.name, b.name);
        assert_eq!(a.name, c.name);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.shape, c.shape);
        assert_eq!(a.dtype, DType::F32);
        assert_eq!(c.dtype, DType::F32);
        let av = base.tensor(&a.name).unwrap();
        let bv = packed.tensor(&a.name).unwrap();
        let cv = twin.tensor(&a.name).unwrap();
        if a.name == PROJECTION {
            assert_eq!(a.shape, [64, 32]);
            assert_eq!(b.dtype, DType::Q8_0);
            assert_eq!(bv.bytes().len(), 32 * 68);
            assert_eq!(cv.bytes().len(), 32 * 256);
            assert_ne!(av.bytes(), cv.bytes());
            for (brow, crow) in bv
                .bytes()
                .chunks_exact(68)
                .zip(cv.bytes().chunks_exact(256))
            {
                let mut decoded = [0.0; 64];
                decode_row(DType::Q8_0, brow, &mut decoded).unwrap();
                for (v, raw) in decoded.into_iter().zip(crow.chunks_exact(4)) {
                    assert!(0.0 < v.abs() && v.abs() <= 0.078125);
                    assert_eq!(v.to_le_bytes().as_slice(), raw);
                }
            }
        } else {
            assert_eq!(b.dtype, DType::F32);
            assert_eq!(av.bytes(), bv.bytes(), "{} (packed)", a.name);
            assert_eq!(av.bytes(), cv.bytes(), "{} (twin)", a.name);
            unchanged += 1;
        }
    }
    assert_eq!(unchanged, 1223);
    println!("verified unchanged={unchanged} metadata=equal exact_twin=2048");
}

#[test]
#[ignore = "run with the frozen qfn-quant-gdn harness"]
fn capture_reduced_qfn_quant_gdn() {
    let base = open_fixture("QFN_GDN_BASE");
    let packed = open_fixture("QFN_GDN_PACKED");
    let twin = open_fixture("QFN_GDN_TWIN");
    verify(&base, &packed, &twin);
    let arm = env::var("QFN_GDN_ARM").unwrap();
    let (shard, prepared) = match arm.as_str() {
        "rust-twin" => (&twin, false),
        "rust-raw" => (&packed, false),
        "rust-prepared" => (&packed, true),
        _ => panic!("unknown capture arm {arm}"),
    };
    assert_eq!(HITS.get(), 0);
    PREPARED.set(prepared);
    let source = |name: &str| shard.tensor(name);
    let native_ple = source("per_layer_token_embd.weight").unwrap();
    let config = reduced_config();
    let mut graph = QfnCpu::bind(&config, native_ple.info(), &source).unwrap();
    assert_eq!(graph.position(), 0);
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open("logits.f32le")
        .unwrap();
    for (pos, id) in TOKENS.into_iter().enumerate() {
        let logits = graph
            .step(id)
            .unwrap_or_else(|e| panic!("position {pos}, token {id}: {e}"));
        assert_eq!(graph.position(), pos as u64 + 1);
        assert_eq!(logits.len(), 64);
        assert!(logits.iter().all(|v| v.is_finite()));
        let hits = HITS.replace(0);
        assert_eq!(hits, usize::from(prepared));
        for value in logits {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("checked position={pos} token={id} width=64 prepared_calls={hits}");
    }
    PREPARED.set(false);
}
