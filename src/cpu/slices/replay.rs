//! Replay one operator site at a time with its own reconstructed causal state.
#[cfg(test)]
mod tests;
use std::{
    collections::BTreeSet,
    ops::Range,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use super::super::{
    Binding, Gdn, Layer, LayerState, Mixer, Packed, Pending, Qsa, QsaState, QsaUpdate,
    moe::Moe,
    numa::CpuExecution,
    ple::{Ple, PleUpdate},
    ple_source::TableSource,
};
use super::{archive::Archive, pack_digest, site};
use crate::{
    manifest::TensorInfo,
    model::{Attention, QfnConfig},
    pack::QfnPack,
};

/// Validated metadata, before the CLI opens the recorded immutable pack.
pub struct SliceSource(Archive);

impl SliceSource {
    pub fn open(path: &Path) -> Result<Self, String> {
        let archive = Archive::open(path)?;
        if archive.identity.pack_sha256 != pack_digest() {
            return Err("slice archive names a different weight digest".into());
        }
        Ok(Self(archive))
    }

    pub fn pack_dir(&self) -> &Path {
        &self.0.identity.pack_dir
    }
    pub fn threads(&self) -> usize {
        self.0.identity.threads
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Selection {
    Layer(usize),
    Gdn(usize),
    Qsa(usize),
    Moe(usize),
    HcAttn(usize),
    HcFfn(usize),
    Ple,
    Head,
}

impl Selection {
    fn name(self) -> String {
        match self {
            Self::Layer(i) => site(i, "layer"),
            Self::Gdn(i) => site(i, "gdn"),
            Self::Qsa(i) => site(i, "qsa"),
            Self::Moe(i) => site(i, "moe"),
            Self::HcAttn(i) => site(i, "hc-attn"),
            Self::HcFfn(i) => site(i, "hc-ffn"),
            Self::Ple => "ple".into(),
            Self::Head => "head".into(),
        }
    }
}

fn selections(text: &str, cfg: &QfnConfig) -> Result<Vec<Selection>, String> {
    let mut chosen = BTreeSet::new();
    for field in text.split(',') {
        let (name, id) = match field.split_once(':') {
            Some((name, id)) => (name, Some(id.parse::<usize>().map_err(|_| "bad layer ID")?)),
            None => match field.parse::<usize>() {
                Ok(id) => ("layer", Some(id)),
                Err(_) => (field, None),
            },
        };
        if let ("ple" | "head", None) = (name, id) {
            chosen.insert(if name == "ple" {
                Selection::Ple
            } else {
                Selection::Head
            });
            continue;
        }
        let mut any = false;
        for (index, kind) in cfg
            .layers
            .iter()
            .enumerate()
            .filter(|(index, _)| id.is_none_or(|i| i == *index))
        {
            let selection = match name {
                "layer" if id.is_some() => Selection::Layer(index),
                "gdn" if matches!(kind, Attention::Gdn) => Selection::Gdn(index),
                "qsa" if matches!(kind, Attention::Qsa { .. }) => Selection::Qsa(index),
                "moe" => Selection::Moe(index),
                "hc-attn" => Selection::HcAttn(index),
                "hc-ffn" => Selection::HcFfn(index),
                _ => continue,
            };
            chosen.insert(selection);
            any = true;
        }
        if !any {
            return Err(format!("unknown or inapplicable layer selector {field:?}"));
        }
    }
    Ok(chosen.into_iter().collect())
}

struct Compare {
    exact: bool,
    max_rel_l2: f64,
}

impl Compare {
    fn check(&mut self, got: &[f32], want: &[f32], label: &str) -> Result<(), String> {
        if got.len() != want.len() {
            return Err(format!("{label}: mismatched output extent"));
        }
        let (mut diff, mut norm) = (0.0, 0.0);
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            if !a.is_finite() || !b.is_finite() {
                return Err(format!("{label}: nonfinite element {i}"));
            }
            if self.exact && a.to_bits() != b.to_bits() {
                return Err(format!(
                    "{label}: mismatch at {i}: {:08x} != {:08x}",
                    a.to_bits(),
                    b.to_bits()
                ));
            }
            let (a, b) = (f64::from(a), f64::from(b));
            diff += (a - b) * (a - b);
            norm += b * b;
        }
        let rel = if diff == 0.0 {
            0.0
        } else {
            diff.sqrt() / norm.sqrt()
        };
        if rel > 1e-5 {
            return Err(format!("{label}: rel-L2 {rel:.6e} exceeds 1e-5"));
        }
        self.max_rel_l2 = self.max_rel_l2.max(rel);
        Ok(())
    }
}

struct Replay<'a> {
    archive: &'a Archive,
    native_ple: &'a TensorInfo,
    cfg: &'a QfnConfig,
    binding: Binding<'a>,
    pos: Range<usize>,
    compare: Compare,
}

impl Replay<'_> {
    fn parts<const N: usize>(
        &self,
        site: &str,
        pos: usize,
        lengths: [usize; N],
    ) -> Result<[Vec<f32>; N], String> {
        self.archive
            .read(site, pos, &lengths)?
            .try_into()
            .map_err(|_| "slice segment count mismatch".into())
    }

    fn width(&self) -> usize {
        self.cfg.embedding_width as usize
    }
    fn hc(&self) -> usize {
        self.width() * self.cfg.hc_count as usize
    }
    fn eps(&self) -> f32 {
        self.cfg.rms_epsilon as f32
    }

    fn gdn_entry(&self, i: usize, state: &mut super::super::GdnState) -> Result<(), String> {
        if self.pos.start != 0 {
            let parts = self.parts(
                &site(i, "gdn-state"),
                self.pos.start - 1,
                state.slice_parts().map(<[_]>::len),
            )?;
            state.set_slice_parts(parts)?;
        }
        Ok(())
    }

    fn qsa_parts(&self, i: usize, pos: usize) -> Result<[Vec<f32>; 4], String> {
        let Attention::Qsa { compression_ratio } = self.cfg.layers[i] else {
            return Err("QSA archive site does not match the bound layer".into());
        };
        let q = &self.cfg.qsa;
        let kv = (q.kv_head_count * q.key_width) as usize;
        let key = q.indexer_key_width as usize;
        let pooled = if (pos + 1).is_multiple_of(compression_ratio as usize) {
            key
        } else {
            0
        };
        self.parts(&site(i, "qsa-state"), pos, [kv, kv, key, pooled])
    }

    fn qsa_entry(&self, i: usize, state: &mut QsaState) -> Result<(), String> {
        for pos in 0..self.pos.start {
            state.commit(QsaUpdate::from_slice(self.qsa_parts(i, pos)?));
        }
        Ok(())
    }

    fn check_transition(&mut self, i: usize, pos: usize, delta: &Pending) -> Result<(), String> {
        match delta {
            Pending::Gdn(next) => self.check_gdn(i, pos, next),
            Pending::Qsa(next) => self.check_qsa(i, pos, next),
            #[allow(unreachable_patterns)]
            _ => Err("slice replay requires a CPU transition".into()),
        }
    }

    fn check_gdn(
        &mut self,
        i: usize,
        pos: usize,
        state: &super::super::GdnState,
    ) -> Result<(), String> {
        let actual = state.slice_parts();
        let expect = self.parts(&site(i, "gdn-state"), pos, actual.map(<[_]>::len))?;
        for (part, want) in actual.into_iter().zip(&expect) {
            self.compare.check(part, want, "GDN state")?;
        }
        Ok(())
    }

    fn check_qsa(&mut self, i: usize, pos: usize, delta: &QsaUpdate) -> Result<(), String> {
        let expect = self.qsa_parts(i, pos)?;
        for (part, want) in delta.slice_parts().into_iter().zip(&expect) {
            self.compare.check(part, want, "QSA append")?;
        }
        Ok(())
    }

    fn run(&mut self, selection: Selection) -> Result<Duration, String> {
        let mut total = Duration::ZERO;
        let width = self.width();
        let hc = self.hc();
        let eps = self.eps();
        let name = selection.name();
        let map_error = |e: super::super::CpuError| e.to_string();
        match selection {
            Selection::Layer(i) => {
                let (layer, mut state) = Layer::load(self.binding, self.cfg, i, self.cfg.layers[i])
                    .map_err(map_error)?;
                match &mut state {
                    LayerState::Gdn(state) => self.gdn_entry(i, state)?,
                    LayerState::Qsa(state) => self.qsa_entry(i, state)?,
                }
                for pos in self.pos.clone() {
                    let [mut x, want] = self.parts(&name, pos, [hc, hc])?;
                    let t = Instant::now();
                    let delta = layer
                        .prepare(
                            &mut state,
                            &mut x,
                            width,
                            eps,
                            None, // Archived slices contain only text positions.
                            None,
                            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                            None,
                        )
                        .map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&x, &want, &name)?;
                    self.check_transition(i, pos, &delta)?;
                    let t = Instant::now();
                    state.commit(delta);
                    total += t.elapsed();
                }
            }
            Selection::Gdn(i) => {
                let gdn = Gdn::load(self.binding, i, self.cfg).map_err(map_error)?;
                let mut state = gdn.state().map_err(map_error)?;
                self.gdn_entry(i, &mut state)?;
                for pos in self.pos.clone() {
                    let [x, want] = self.parts(&name, pos, [width; 2])?;
                    let t = Instant::now();
                    let (y, next) = gdn.prepare(&state, &x).map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&y, &want, &name)?;
                    self.check_gdn(i, pos, &next)?;
                    state = next;
                }
            }
            Selection::Qsa(i) => {
                let Attention::Qsa { compression_ratio } = self.cfg.layers[i] else {
                    return Err("not a QSA layer".into());
                };
                let qsa = Qsa::load(self.binding, i, self.cfg, compression_ratio as usize)
                    .map_err(map_error)?;
                let mut state = QsaState::default();
                self.qsa_entry(i, &mut state)?;
                for pos in self.pos.clone() {
                    let [x, want] = self.parts(&name, pos, [width; 2])?;
                    let t = Instant::now();
                    let (y, next) = qsa
                        .prepare(
                            &mut state,
                            &x,
                            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                            None,
                        )
                        .map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&y, &want, &name)?;
                    self.check_qsa(i, pos, &next)?;
                    let t = Instant::now();
                    state.commit(next);
                    total += t.elapsed();
                }
            }
            Selection::Moe(i) => {
                let m = &self.cfg.moe;
                let moe = Moe::load(
                    self.binding,
                    i,
                    width,
                    m.expert_width as usize,
                    m.shared_expert_width as usize,
                    m.expert_count as usize,
                    m.top_k as usize,
                )
                .map_err(map_error)?;
                for pos in self.pos.clone() {
                    let [x, want] = self.parts(&name, pos, [width; 2])?;
                    let t = Instant::now();
                    let y = moe.run(&x).map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&y, &want, &name)?;
                }
            }
            Selection::HcAttn(i) | Selection::HcFfn(i) => {
                let kind = if matches!(selection, Selection::HcAttn(_)) {
                    "attn"
                } else {
                    "ffn"
                };
                let mixer = Mixer::load(
                    self.binding,
                    &format!("blk.{i}.hc_{kind}_"),
                    width,
                    self.cfg.hc_count as usize,
                    self.cfg.hc_rank as usize,
                    false,
                )
                .map_err(map_error)?;
                for pos in self.pos.clone() {
                    let [x, want, inject] =
                        self.parts(&name, pos, [hc, width, self.cfg.hc_count as usize])?;
                    let t = Instant::now();
                    let (y, weights) = mixer.mix(&x, width, eps).map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&y, &want, &name)?;
                    self.compare.check(&weights, &inject, "HC injection")?;
                }
            }
            Selection::Ple => {
                let ple = Ple::load(
                    self.binding,
                    TableSource::Mapped(self.native_ple),
                    self.cfg.ple,
                    width,
                    self.cfg.hc_count as usize,
                )
                .map_err(map_error)?;
                let mut state = ple.state().map_err(map_error)?;
                for pos in 0..self.pos.start {
                    let [_, _, row] = self.parts("ple", pos, [hc; 3])?;
                    state.commit(PleUpdate::from_slice(
                        self.archive.identity.tokens[pos],
                        row,
                    ));
                }
                for pos in self.pos.clone() {
                    let [mut x, want, expected_state] = self.parts("ple", pos, [hc; 3])?;
                    let t = Instant::now();
                    let next = ple
                        .prepare(
                            &state,
                            self.archive.identity.tokens[pos],
                            &mut x,
                            width,
                            eps,
                        )
                        .map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&x, &want, &name)?;
                    self.compare
                        .check(next.slice_row(), &expected_state, "PLE history")?;
                    let t = Instant::now();
                    state.commit(next);
                    total += t.elapsed();
                }
            }
            Selection::Head => {
                let vocab = self.cfg.vocab_size as usize;
                let mixer = Mixer::load(
                    self.binding,
                    "output_hc_",
                    width,
                    self.cfg.hc_count as usize,
                    self.cfg.hc_rank as usize,
                    true,
                )
                .map_err(map_error)?;
                let output = Packed::bind(self.binding, "output.weight", &[width, vocab])
                    .map_err(map_error)?;
                for pos in self.pos.clone() {
                    let [x, want] = self.parts("head", pos, [hc, vocab])?;
                    let t = Instant::now();
                    let (mixed, _) = mixer.mix(&x, width, eps).map_err(map_error)?;
                    let y = output.mv(&mixed).map_err(map_error)?;
                    total += t.elapsed();
                    self.compare.check(&y, &want, &name)?;
                }
            }
        }
        Ok(total)
    }
}

/// Compare each selected site over a contiguous range. All recorded boundary
/// inputs (except causal state within the selected range) come from the capture.
pub fn replay(
    source: SliceSource,
    pack: &QfnPack,
    execution: Option<&Arc<CpuExecution>>,
    layers: &str,
    positions: Option<Range<usize>>,
    repeat: usize,
) -> Result<(), String> {
    let archive = &source.0;
    let threads = execution.map_or(1, |e| e.worker_count());
    let cfg = &pack.schema().config;
    let pos = positions.unwrap_or(0..archive.identity.tokens.len());
    if archive
        .identity
        .tokens
        .iter()
        .any(|&id| u64::from(id) >= cfg.vocab_size)
        || pos.is_empty()
        || pos.end > archive.identity.tokens.len()
        || !(1..=1000).contains(&repeat)
    {
        return Err("invalid slice token IDs, position range or repeat".into());
    }
    let get = |name: &str| pack.tensor(name);
    let binding = Binding {
        source: &get,
        execution,
        homes: None,
    };
    let chosen = selections(layers, cfg)?;
    let exact = threads == source.threads();
    let n = pos.len() * repeat;
    let mut runner = Replay {
        archive,
        native_ple: &pack.schema().native_ple,
        cfg,
        binding,
        pos,
        compare: Compare {
            exact,
            max_rel_l2: 0.0,
        },
    };
    let elapsed = Instant::now();
    let mut total = Duration::ZERO;
    println!(
        "slice capture_commit={} replay_commit={} capture_threads={} replay_threads={} positions={}..{} repeat={} comparison={}",
        archive.identity.commit,
        super::commit(),
        source.threads(),
        threads,
        runner.pos.start,
        runner.pos.end,
        repeat,
        if exact { "bitwise" } else { "rel-l2" }
    );
    for selection in chosen {
        runner.compare.max_rel_l2 = 0.0;
        let mut compute = Duration::ZERO;
        let begin = Instant::now();
        for _ in 0..repeat {
            compute += runner
                .run(selection)
                .map_err(|error| format!("{}: {error}", selection.name()))?;
        }
        println!(
            "site={} steps={} compute_s={:.6} wall_s={:.6} max_rel_l2={:.6e}",
            selection.name(),
            n,
            compute.as_secs_f64(),
            begin.elapsed().as_secs_f64(),
            runner.compare.max_rel_l2
        );
        total += compute;
    }
    println!(
        "slice result=match estimated_selected_tok_s={:.6} summed_compute_s={:.6} wall_s={:.6}",
        n as f64 / total.as_secs_f64(),
        total.as_secs_f64(),
        elapsed.elapsed().as_secs_f64()
    );
    Ok(())
}
