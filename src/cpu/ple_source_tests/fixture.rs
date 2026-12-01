//! Generated, split GGUF fixture; no original model or external reference needed.
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use sha2::{Digest, Sha256};

use crate::{
    loader::{VerifiedShard, parse_header},
    manifest::{DType, TensorInfo},
    model::{Attention, NATIVE_PLE_NAME, QfnConfig},
};

pub(super) const PROMPT: [u32; 7] = [0, 11, 7, 7, 7, 5, 3];
const WIDTH: u64 = 512;
const VOCAB: u64 = 16;
const ROWS_PER_HEAD: u64 = 257;
const EOS: u32 = 5;
const M: [u64; 3] = [1, 2, u64::MAX - 4];

pub(super) struct Fixture {
    pub config: QfnConfig,
    dir: PathBuf,
    pub(super) weights: (u64, [u8; 32]),
    pub(super) ple: (u64, [u8; 32]),
    pub(super) total_tensors: u32,
    info: TensorInfo,
}

impl Fixture {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "daflash-ple-cpu-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let cfg = config();
        let descriptors = non_ple(&cfg);
        let total_tensors = u32::try_from(descriptors.len() + 1).unwrap();
        let mut weights = Gguf::new(0, total_tensors, descriptors.len());
        for (j, (name, shape)) in descriptors.into_iter().enumerate() {
            weights.add(&name, &shape, DType::F32);
            for i in 0..shape.iter().product::<u64>() as usize {
                let v = if name == "output.weight" {
                    match i / WIDTH as usize {
                        1 => pattern(j, i % WIDTH as usize),
                        2 => -pattern(j, i % WIDTH as usize),
                        _ => 0.0,
                    }
                } else if name.ends_with("ssm_a") {
                    -0.4 - i as f32 * 0.1
                } else if name.contains("norm") {
                    1.0 + (i % 19) as f32 * 0.002
                } else {
                    pattern(j, i)
                };
                weights.data.extend(v.to_le_bytes());
            }
        }
        let mut ple = Gguf::new(1, total_tensors, 1);
        let rows = ROWS_PER_HEAD * 16;
        ple.add(NATIVE_PLE_NAME, &[WIDTH / 16, rows], DType::IQ4NL);
        for row in 0..rows as usize {
            ple.data.extend(row_bytes(row));
        }
        let (ple, header) = ple.finish();
        let info = parse_header(&ple[..header], ple.len() as u64)
            .unwrap()
            .tensors
            .pop()
            .unwrap();
        let (weights, _) = weights.finish();
        let f = Self {
            config: cfg,
            dir,
            weights: pin(&weights),
            ple: pin(&ple),
            total_tensors,
            info,
        };
        fs::write(f.weights_path(), weights).unwrap();
        fs::write(f.ple_path(), ple).unwrap();
        f
    }

    pub(super) fn weights_path(&self) -> PathBuf {
        self.dir.join("reduced-weights.gguf")
    }
    pub(super) fn ple_path(&self) -> PathBuf {
        self.dir.join("generated-ple.gguf")
    }
    pub(super) fn ple_info(&self) -> TensorInfo {
        self.info.clone()
    }
    pub(super) fn open_weights(&self) -> VerifiedShard {
        let shard = open(&self.weights_path(), self.weights);
        assert_eq!(shard.index().tensors.len() + 1, self.total_tensors as usize);
        shard
    }
    pub(super) fn open_ple_oracle(&self) -> VerifiedShard {
        open(&self.ple_path(), self.ple)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

pub(super) fn config() -> QfnConfig {
    let mut cfg = crate::cpu::tests::fixture_config();
    cfg.embedding_width = WIDTH;
    cfg.vocab_size = VOCAB;
    cfg.context_length = 32;
    cfg.qsa.indexer_top_k = 3;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    cfg.ple.head_width = WIDTH / 16;
    cfg.ple.eos_token_id = EOS.into();
    cfg.ple.image_token_id = VOCAB - 1;
    cfg.ple.layer_multipliers = M;
    cfg.ple.head_vocab_sizes = [ROWS_PER_HEAD; 16];
    cfg.ple.head_offsets = std::array::from_fn(|i| i as u64 * ROWS_PER_HEAD);
    cfg
}

fn pin(bytes: &[u8]) -> (u64, [u8; 32]) {
    (bytes.len() as u64, Sha256::digest(bytes).into())
}
fn open(path: &Path, (len, digest): (u64, [u8; 32])) -> VerifiedShard {
    VerifiedShard::open(path, len, digest).unwrap()
}
fn pattern(tensor: usize, i: usize) -> f32 {
    (((i * 23 + (i / 11) * 13 + tensor * 7) % 41) as i32 - 20) as f32 * 0.004
}

pub(super) fn oracle_rows(tokens: impl IntoIterator<Item = u32>) -> Vec<usize> {
    let mut sequence = vec![EOS; 2];
    sequence.extend(tokens);
    let low64 = |a, b| ((u128::from(a) * u128::from(b)) & u128::from(u64::MAX)) as u64;
    sequence
        .windows(3)
        .flat_map(|ids| {
            let [prev2, prev1, current] = [ids[0], ids[1], ids[2]];
            let a = low64(u64::from(current), M[0]);
            let b = low64(u64::from(prev1), M[1]);
            let c = low64(u64::from(if prev1 == EOS { EOS } else { prev2 }), M[2]);
            (0..16).map(move |head| {
                (ROWS_PER_HEAD * head + (a ^ b ^ if head < 8 { 0 } else { c }) % ROWS_PER_HEAD)
                    as usize
            })
        })
        .collect()
}

fn code(row: usize, lane: usize) -> u8 {
    ((row * 3 + (row / 16) * (lane + 1) + lane * 7 + lane / 16) & 15) as u8
}
pub(super) fn row_bytes(row: usize) -> [u8; 18] {
    let [a, b] = (if row & 1 == 0 { 0x2400_u16 } else { 0xa400 }).to_le_bytes();
    std::array::from_fn(|i| match i {
        0 => a,
        1 => b,
        i => code(row, i - 2) | (code(row, i + 14) << 4),
    })
}
pub(super) fn row_values(row: usize) -> [f32; 32] {
    const IQ4: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let scale = if row & 1 == 0 {
        1.0 / 64.0
    } else {
        -1.0 / 64.0
    };
    std::array::from_fn(|i| scale * f32::from(IQ4[code(row, i) as usize]))
}

struct Gguf {
    header: Vec<u8>,
    data: Vec<u8>,
}
impl Gguf {
    fn new(ordinal: u16, total: u32, tensors: usize) -> Self {
        let mut header = b"GGUF".to_vec();
        header.extend(3_u32.to_le_bytes());
        header.extend((tensors as u64).to_le_bytes());
        header.extend(3_u64.to_le_bytes());
        for (key, v) in [("split.no", ordinal), ("split.count", 2)] {
            string(&mut header, key);
            header.extend(2_u32.to_le_bytes());
            header.extend(v.to_le_bytes());
        }
        string(&mut header, "split.tensors.count");
        header.extend(5_u32.to_le_bytes());
        header.extend(i32::try_from(total).unwrap().to_le_bytes());
        Self {
            header,
            data: Vec::new(),
        }
    }
    fn add(&mut self, name: &str, shape: &[u64], dtype: DType) {
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        string(&mut self.header, name);
        self.header.extend((shape.len() as u32).to_le_bytes());
        for n in shape {
            self.header.extend(n.to_le_bytes());
        }
        self.header.extend(dtype.ggml().to_le_bytes());
        self.header.extend((self.data.len() as u64).to_le_bytes());
    }
    fn finish(mut self) -> (Vec<u8>, usize) {
        self.header
            .resize(self.header.len().next_multiple_of(32), 0);
        let end = self.header.len();
        self.header.extend(self.data);
        (self.header, end)
    }
}
fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn non_ple(cfg: &QfnConfig) -> Vec<(String, Vec<u64>)> {
    let w = cfg.embedding_width;
    let h = w * cfg.hc_count;
    let r = cfg.hc_rank;
    let e = cfg.moe.expert_count;
    let x = cfg.moe.expert_width;
    let s = cfg.moe.shared_expert_width;
    let mut out = Vec::new();
    let globals: [(&str, &[u64]); 5] = [
        ("token_embd.weight", &[w, cfg.vocab_size]),
        ("output.weight", &[w, cfg.vocab_size]),
        ("output_hc_norm.weight", &[h]),
        ("output_hc_down.weight", &[h, r]),
        ("output_hc_up.weight", &[r, h]),
    ];
    out.extend(globals.map(|(name, dims)| (name.into(), dims.to_vec())));
    for (i, kind) in cfg.layers.iter().enumerate() {
        let mut add =
            |name: &str, dims: &[u64]| out.push((format!("blk.{i}.{name}"), dims.to_vec()));
        for phase in ["attn", "ffn"] {
            for (suffix, dims) in [
                ("norm", &[h][..]),
                ("down", &[h, r]),
                ("up", &[r, h]),
                ("inject", &[h, cfg.hc_count]),
            ] {
                add(&format!("hc_{phase}_{suffix}.weight"), dims);
            }
        }
        for (name, dims) in [
            ("ffn_gate_inp.weight", &[w, e][..]),
            ("ffn_gate_exps.weight", &[w, x, e]),
            ("ffn_up_exps.weight", &[w, x, e]),
            ("ffn_down_exps.weight", &[x, w, e]),
            ("ffn_gate_inp_shexp.weight", &[w]),
            ("ffn_gate_shexp.weight", &[w, s]),
            ("ffn_up_shexp.weight", &[w, s]),
            ("ffn_down_shexp.weight", &[s, w]),
        ] {
            add(name, dims);
        }
        if matches!(kind, Attention::Gdn) {
            for (name, dims) in [
                ("attn_qkv.weight", &[w, 8][..]),
                ("attn_gate.weight", &[w, 4]),
                ("ssm_alpha.weight", &[w, 2]),
                ("ssm_beta.weight", &[w, 2]),
                ("ssm_a", &[2]),
                ("ssm_dt.bias", &[2]),
                ("ssm_conv1d.weight", &[2, 8]),
                ("ssm_norm.weight", &[2]),
                ("ssm_out.weight", &[4, w]),
            ] {
                add(name, dims);
            }
        } else {
            for (name, dims) in [
                ("attn_q.weight", &[w, 8][..]),
                ("attn_k.weight", &[w, 2]),
                ("attn_v.weight", &[w, 2]),
                ("attn_output.weight", &[4, w]),
                ("attn_q_norm.weight", &[2]),
                ("attn_k_norm.weight", &[2]),
                ("indexer.q_proj.weight", &[w, 4]),
                ("indexer.k_proj.weight", &[w, 2]),
                ("indexer.q_norm.weight", &[2]),
                ("indexer.k_norm.weight", &[2]),
            ] {
                add(name, dims);
            }
        }
        if i == cfg.ple.layer as usize {
            for (name, dims) in [
                ("ple_key.weight", &[w, h][..]),
                ("ple_value.weight", &[w, w]),
                ("ple_norm_key.weight", &[h]),
                ("ple_norm_query.weight", &[h]),
                ("ple_norm_conv.weight", &[h]),
                ("ple_conv1d.weight", &[cfg.ple.conv_kernel, h]),
            ] {
                add(name, dims);
            }
        }
    }
    out
}
