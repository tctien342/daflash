//! KER-04 / DEV-02 / MOD-02: compare head activation inputs on one packed Q8_0 fixture.

use std::{fs, io::Write, path::Path};

use sha2::{Digest, Sha256};

use crate::{
    kernels::{dot_row, prepare_projection_input},
    loader::VerifiedShard,
    manifest::DType,
};

use super::{QfnCpu, f32_diff::reduced_config};

const HEAD: &str = "output.weight";
const WIDTH: usize = 32;
const VOCAB: usize = 64;
const TOKENS: [u32; 12] = [7, 3, 11, 7, 5, 19, 2, 22, 7, 13, 3, 5];

fn open_fixture(path: &str) -> VerifiedShard {
    let path = Path::new(path);
    let len = path.metadata().unwrap().len();
    assert!(len < 8 * 1024 * 1024, "expected a reduced synthetic GGUF");
    let digest = Sha256::digest(fs::read(path).unwrap());
    VerifiedShard::open(path, len, digest.into()).unwrap()
}

// Verify trunk identity using the real loader, independently of the fixture writer.
fn check_trunk(base: &VerifiedShard, fixture: &VerifiedShard, head_dtype: DType) {
    assert_eq!(base.index().metadata, fixture.index().metadata);
    assert_eq!(base.index().tensors.len(), fixture.index().tensors.len());
    for (a, b) in base.index().tensors.iter().zip(&fixture.index().tensors) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.shape, b.shape, "{}", a.name);
        assert_eq!(a.dtype, DType::F32, "{}", a.name);
        if a.name == HEAD {
            assert_eq!(b.dtype, head_dtype);
            assert_eq!(b.shape, [WIDTH as u64, VOCAB as u64]);
        } else {
            assert_eq!(b.dtype, DType::F32, "{}", b.name);
            assert!(
                base.tensor(&a.name).unwrap().bytes() == fixture.tensor(&b.name).unwrap().bytes(),
                "changed trunk bytes: {}",
                a.name
            );
        }
    }
}

fn write_f32le(file: &mut fs::File, values: &[f32]) {
    for value in values {
        file.write_all(&value.to_le_bytes()).unwrap();
    }
}

#[test]
#[ignore = "run via tools/qfn-reference/tests/qfn-quant-head/run.py with synthetic fixtures"]
fn capture_reduced_qfn_quant_head() {
    let base = open_fixture("../base.gguf");
    let quant = open_fixture("../q8_head.gguf");
    let identity = open_fixture("../identity_head.gguf");
    check_trunk(&base, &quant, DType::Q8_0);
    check_trunk(&base, &identity, DType::F32);

    let id_head = identity.tensor(HEAD).unwrap();
    assert_eq!(id_head.bytes().len(), WIDTH * VOCAB * 4);
    for (i, lane) in id_head.bytes().chunks_exact(4).enumerate() {
        let expected: f32 = if i / WIDTH == i % WIDTH { 1.0 } else { 0.0 };
        assert_eq!(lane, expected.to_le_bytes());
    }

    let cfg = reduced_config();
    let ple = "per_layer_token_embd.weight";
    let mut q_graph = QfnCpu::bind(&cfg, quant.tensor(ple).unwrap().info(), &|name| {
        quant.tensor(name)
    })
    .unwrap();
    let mut id_graph = QfnCpu::bind(&cfg, identity.tensor(ple).unwrap().info(), &|name| {
        identity.tensor(name)
    })
    .unwrap();

    let head = quant.tensor(HEAD).unwrap();
    let dtype = head.info().dtype;
    let stride = dtype.row_bytes(WIDTH as u64).unwrap();
    assert_eq!(head.bytes().len(), VOCAB * stride);
    let mut raw_file = fs::File::create_new("raw.f32le").unwrap();
    let mut prepared_file = fs::File::create_new("prepared.f32le").unwrap();
    let mut hidden_file = fs::File::create_new("hidden.f32le").unwrap();
    for (pos, id) in TOKENS.into_iter().enumerate() {
        assert_eq!(id_graph.position(), pos as u64);
        assert_eq!(q_graph.position(), pos as u64);
        let readout = id_graph.step(id).unwrap();
        let ordinary = q_graph.step(id).unwrap();
        assert_eq!(id_graph.position(), pos as u64 + 1);
        assert_eq!(q_graph.position(), pos as u64 + 1);
        assert_eq!(ordinary.len(), VOCAB);
        assert_eq!(readout.len(), VOCAB);
        assert!(readout[WIDTH..].iter().all(|&v| v == 0.0));
        let hidden = &readout[..WIDTH];
        let prepared = prepare_projection_input(dtype, hidden).unwrap();
        write_f32le(&mut hidden_file, hidden);
        for (vocab, packed) in head.bytes().chunks_exact(stride).enumerate() {
            let raw = dot_row(dtype, packed, hidden).unwrap();
            let scored = prepared.dot_row(packed).unwrap();
            assert_eq!(
                scored.to_bits(),
                ordinary[vocab].to_bits(),
                "prepared replay mismatch: position {pos}, token {id}, vocab {vocab}"
            );
            write_f32le(&mut raw_file, &[raw]);
            write_f32le(&mut prepared_file, &[scored]);
        }
        println!("checked position={pos} token={id} prepared_bitwise={VOCAB}");
    }
}
