//! Physical configured admission and handoff witness. The launcher supplies the
//! immutable original pack, the scalar-transitive frozen prefix, and the lease.
use super::*;
use crate::{
    gpu_experts::HybridOptions,
    serving::{CpuPoolConfig, NumaPolicy},
};
use std::{fs::File, io::Read, path::PathBuf, time::Instant};

const PROMPT: usize = 1024;
const DECODE: usize = 16;
const TILE: usize = 512;
const VOCAB: usize = 248320;

fn required(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("missing {key}")))
}

fn same(pos: usize, row: &[f32], expected: &[u8]) {
    assert_eq!(row.len(), VOCAB);
    assert_eq!(expected.len(), VOCAB * 4);
    for (i, (&x, y)) in row.iter().zip(expected.chunks_exact(4)).enumerate() {
        if x.to_le_bytes() != y {
            panic!("logits differ at position {pos}, vocabulary coordinate {i}");
        }
    }
}

#[test]
#[ignore = "requires original pack, scalar-transitive logits and leased CUDA pair"]
fn configured_layer_handoff_frozen1024_plus16() {
    let mode = std::env::var("DAFLASH_M25_MODE").unwrap();
    assert!(matches!(
        mode.as_str(),
        "scalar" | "layer-all" | "layer-last" | "stock-chunk"
    ));
    let short: Vec<u32> = std::fs::read_to_string(required("DAFLASH_HANDOFF_TOKENS"))
        .unwrap()
        .trim()
        .split(',')
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(short.len(), 128);
    let ids = short.repeat(8);
    let suffix = &short[..DECODE];
    // SAFETY: the launcher supplies the approved, already verified immutable pack.
    let pack =
        unsafe { QfnPack::open_trusted_file_backed(&required("DAFLASH_HANDOFF_PACK"), 88 << 30) }
            .unwrap();
    let options = HybridOptions::for_serve(Some(&required("DAFLASH_HANDOFF_IMAGES"))).unwrap();
    let pool = CpuPoolConfig::new(6, NumaPolicy::Local)
        .unwrap()
        .build()
        .unwrap();
    let execution = Some(pool.execution());
    let mut oracle = File::open(required("DAFLASH_M25_PREFIX")).unwrap();
    assert_eq!(
        oracle.metadata().unwrap().len(),
        (PROMPT * VOCAB * 4) as u64
    );
    let capacity = PROMPT + DECODE;
    let admit = Instant::now();
    let mut graph = match mode.as_str() {
        "scalar" => GpuMixerEval::open_configured(&pack, capacity, &options, execution),
        "stock-chunk" => {
            GpuMixerEval::open_configured_prefill(&pack, capacity, &options, TILE, execution)
        }
        _ => GpuMixerEval::open_configured_layer_prefill(
            &pack, capacity, &options, PROMPT, TILE, execution,
        ),
    }
    .unwrap();
    let admission = admit.elapsed();
    let prompt = Instant::now();
    let mut expected = vec![0; VOCAB * 4];
    let mut prompt_ns = None;
    match mode.as_str() {
        "scalar" => {
            for (pos, &id) in ids.iter().enumerate() {
                let row = graph.step(id).unwrap();
                oracle.read_exact(&mut expected).unwrap();
                same(pos, &row, &expected);
            }
        }
        "layer-all" => {
            assert!(graph.step(ids[0]).is_err());
            let schedule = handoff_schedule(graph.dense_prompt, PROMPT, TILE).unwrap();
            let rows = graph
                .prefill_inner(&ids, schedule, PromptLogits::All)
                .unwrap();
            let after_rows = prompt.elapsed();
            graph.promote_prompt(PROMPT).unwrap();
            prompt_ns = Some((after_rows, prompt.elapsed()));
            assert_eq!(rows.len(), PROMPT);
            for (pos, row) in rows.iter().enumerate() {
                oracle.read_exact(&mut expected).unwrap();
                same(pos, row, &expected);
            }
        }
        _ => {
            let (next, last) = graph.prefill_for_decode(&ids, TILE).unwrap();
            let ready = prompt.elapsed();
            graph = next;
            use std::io::{Seek, SeekFrom};
            oracle.seek(SeekFrom::End(-((VOCAB * 4) as i64))).unwrap();
            oracle.read_exact(&mut expected).unwrap();
            same(PROMPT - 1, &last, &expected);
            prompt_ns = Some((ready, ready));
        }
    }
    assert_eq!(graph.position(), PROMPT as u64);
    let mut decode_rows = Vec::with_capacity(DECODE);
    let mut step_ns = Vec::with_capacity(DECODE);
    let decode = Instant::now();
    for &id in suffix {
        let start = Instant::now();
        decode_rows.push(graph.step(id).unwrap());
        step_ns.push(start.elapsed().as_nanos());
    }
    let decode_ns = decode.elapsed().as_nanos();
    assert_eq!(graph.position(), capacity as u64);
    graph.finish().unwrap();
    let ref_path = required("DAFLASH_M25_SUFFIX");
    if mode == "scalar" {
        use std::io::{BufWriter, Write};
        let mut bytes = BufWriter::new(File::create_new(ref_path).unwrap());
        for row in &decode_rows {
            for x in row {
                bytes.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        bytes.flush().unwrap();
    } else {
        let mut bytes = File::open(ref_path).unwrap();
        assert_eq!(bytes.metadata().unwrap().len(), (DECODE * VOCAB * 4) as u64);
        for (offset, row) in decode_rows.iter().enumerate() {
            bytes.read_exact(&mut expected).unwrap();
            same(PROMPT + offset, row, &expected);
        }
    }
    let checked = if matches!(mode.as_str(), "scalar" | "layer-all") {
        PROMPT + DECODE
    } else {
        1 + DECODE
    };
    let (logits_ns, ready_ns) = prompt_ns.map_or((0, 0), |(logits, ready)| {
        (logits.as_nanos(), ready.as_nanos())
    });
    println!(
        "m25_handoff mode={mode} checked_rows={checked} admission_ns={} all_prompt_logits_ns={logits_ns} post_admission_ready_ns={ready_ns} decode_ns={decode_ns} first_decode_ns={} decode_step_ns={step_ns:?}",
        admission.as_nanos(),
        step_ns[0]
    );
}
