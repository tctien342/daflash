//! Fresh hybrid prompt transactions. Only a settled, promoted session can
//! execute scalar decode; a failed transaction returns neither state nor logits.
use super::{
    CpuError, DeviceMixers, EvalDevice, GpuExperts, GpuMixerEval, Layer, LayerState, Op, Pending,
    finite, layer_error, measure, zeros,
};
#[cfg(test)]
use crate::pack::QfnPack;

#[derive(Clone, Copy)]
enum PromptLogits {
    All,
    Last,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Schedule {
    Chunks(usize),
    // Only configured admission pins an exact prompt length and allows decode.
    LayerMajor {
        tile: usize,
        decode_prompt: Option<usize>,
    },
}

impl Schedule {
    pub(super) fn tile(self) -> usize {
        match self {
            Self::Chunks(tile) | Self::LayerMajor { tile, .. } => tile,
        }
    }

    pub(super) fn decode_prompt(self) -> Option<usize> {
        match self {
            Self::LayerMajor { decode_prompt, .. } => decode_prompt,
            Self::Chunks(_) => None,
        }
    }

    fn group(self, tokens: usize) -> usize {
        match self {
            Self::Chunks(tile) => tile,
            Self::LayerMajor { .. } => tokens,
        }
    }

    fn max_prompt(self) -> usize {
        match self {
            Self::Chunks(_) => GpuMixerEval::PREFILL_MAX_PROMPT,
            Self::LayerMajor { .. } => GpuMixerEval::LAYER_PROMPT_MAX,
        }
    }
}

pub(super) fn validate_layer_capacity(
    prompt: usize,
    capacity: usize,
    context: u64,
) -> Result<(), String> {
    if !(1..=GpuMixerEval::LAYER_PROMPT_MAX).contains(&prompt) {
        return Err("configured layer-major prefill requires 1–4096 prompt tokens".into());
    }
    if capacity <= prompt || capacity as u64 > context {
        return Err(
            "configured layer-major capacity must cover the prompt and decode within context"
                .into(),
        );
    }
    Ok(())
}

fn handoff_schedule(
    admission: Option<Schedule>,
    ids: usize,
    tile: usize,
) -> Result<Schedule, String> {
    match admission {
        Some(schedule @ Schedule::Chunks(width)) if tile == width => Ok(schedule),
        Some(
            schedule @ Schedule::LayerMajor {
                tile: width,
                decode_prompt: Some(prompt),
            },
        ) if tile == width && ids == prompt => Ok(schedule),
        _ => Err(
            "decode handoff requires the admitted schedule, width and layer-major prompt length"
                .into(),
        ),
    }
}

struct PromptRow {
    token: u32,
    residual: Vec<f32>,
}

type ExpertInput = (Vec<f32>, Vec<f32>);

fn validate_prompt(
    ids: &[u32],
    schedule: Schedule,
    position: u64,
    limit: u64,
    vocab: u64,
) -> Result<(), CpuError> {
    if position != 0 {
        return Err(CpuError::Graph("hybrid prefill requires a fresh session"));
    }
    if !(2..=GpuMixerEval::PREFILL_MAX_CHUNK).contains(&schedule.tile())
        || ids.is_empty()
        || ids.len() > schedule.max_prompt()
    {
        return Err(CpuError::Graph(match schedule {
            Schedule::Chunks(_) => "hybrid prefill requires 1–2048 tokens and chunk width 2–512",
            Schedule::LayerMajor { .. } => {
                "layer-major prefill requires 1–4096 tokens and mixer tile width 2–512"
            }
        }));
    }
    if (ids.len() as u64) > limit {
        return Err(CpuError::ContextFull { limit });
    }
    if let Some(&token_id) = ids.iter().find(|&&id| u64::from(id) >= vocab) {
        return Err(CpuError::InvalidToken {
            token_id,
            vocab_size: vocab,
        });
    }
    Ok(())
}

impl GpuMixerEval<'_> {
    /// Largest admitted layer group for dense text prompts.
    pub const PREFILL_MAX_CHUNK: usize = 512;
    /// Maximum text IDs admitted to a fresh dense prompt.
    pub const PREFILL_MAX_PROMPT: usize = 2048;
    /// Maximum prompt length for a single layer-major group.
    pub const LAYER_PROMPT_MAX: usize = 4096;

    /// Execute one layer-major prompt. Return the settled eval owner for
    /// measured retirement; its dense state is intentionally not promoted to decode.
    #[doc(hidden)]
    pub fn prefill_layer_major(
        mut self,
        ids: &[u32],
        all_logits: bool,
    ) -> Result<(Self, Vec<Vec<f32>>), String> {
        let Some(
            schedule @ Schedule::LayerMajor {
                decode_prompt: None,
                ..
            },
        ) = self.dense_prompt
        else {
            return Err("layer-major eval requires explicit admission".into());
        };
        if all_logits && ids.len() > Self::PREFILL_MAX_PROMPT {
            return Err("layer-major eval above 2048 tokens requires final-only logits".into());
        }
        let rows = self
            .prefill_inner(
                ids,
                schedule,
                if all_logits {
                    PromptLogits::All
                } else {
                    PromptLogits::Last
                },
            )
            .map_err(|error| error.to_string())?;
        Ok((self, rows))
    }

    /// Consume a fresh eval session and return the complete prompt's logits.
    /// Loss of any stage destroys the private state. Neither scalar decode nor
    /// a partial result can follow a successful or failed call.
    pub fn prefill(mut self, ids: &[u32], chunk: usize) -> Result<Vec<Vec<f32>>, String> {
        let rows = self
            .prefill_inner(ids, Schedule::Chunks(chunk), PromptLogits::All)
            .map_err(|error| error.to_string())?;
        self.finish()?;
        Ok(rows)
    }

    /// Consume a fresh dense session. Return its final prompt decision and
    /// the same live session, advanced to the first scalar decode position.
    /// No session or partial output is returned on any failure.
    pub fn prefill_for_decode(
        mut self,
        ids: &[u32],
        chunk: usize,
    ) -> Result<(Self, Vec<f32>), String> {
        let mut rows = self.prefill_decode_inner(ids, chunk, PromptLogits::Last)?;
        let logits = rows.pop().ok_or("dense prompt returned no decision")?;
        Ok((self, logits))
    }

    // This may irreversibly change private banks before failing. Only a
    // consuming caller may use it; the failure branch must drop the owner.
    fn prefill_decode_inner(
        &mut self,
        ids: &[u32],
        chunk: usize,
        output: PromptLogits,
    ) -> Result<Vec<Vec<f32>>, String> {
        let schedule = handoff_schedule(self.dense_prompt, ids.len(), chunk)?;
        let rows = self
            .prefill_inner(ids, schedule, output)
            .map_err(|error| error.to_string())?;
        self.promote_prompt(ids.len())?;
        Ok(rows)
    }

    // The prompt rows are settled, but private until every promotion succeeds.
    fn promote_prompt(&mut self, end: usize) -> Result<(), String> {
        if self.position() != end as u64 {
            return Err("CPU prompt frontier is not settled".into());
        }
        let gdn = self.devices.gdn.as_mut().expect("validated GDN");
        let qsa = self.devices.qsa.as_mut().expect("validated QSA");
        gdn.promote_prefill(end)
            .map_err(|err| format!("CUDA GDN: {err}"))?;
        qsa.promote_prefill(end)
            .map_err(|err| format!("CUDA QSA: {err}"))?;
        if self
            .dense_prompt
            .and_then(Schedule::decode_prompt)
            .is_some()
        {
            gdn.release_prefill()?;
            qsa.release_prefill()?;
            self.devices
                .hc
                .as_mut()
                .expect("validated HC")
                .release_prefill()?;
            self.devices
                .experts
                .as_mut()
                .expect("validated long experts")
                .promote_long()
                .map_err(|err| format!("promote layer-major experts: {err}"))?;
        } else {
            // The prompt boundary settles every grouped expert wave, so tokenwise
            // decode can take the stock workspace and its smaller staging.
            self.devices
                .experts
                .as_mut()
                .expect("validated experts")
                .promote_experts();
        }
        self.dense_prompt = None;
        Ok(())
    }

    fn prefill_inner(
        &mut self,
        ids: &[u32],
        schedule: Schedule,
        output: PromptLogits,
    ) -> Result<Vec<Vec<f32>>, CpuError> {
        let cfg = self.cpu.cfg.as_ref();
        validate_prompt(
            ids,
            schedule,
            self.cpu.position(),
            cfg.context_length,
            cfg.vocab_size,
        )?;
        let tile = schedule.tile();
        let group = schedule.group(ids.len());
        let dense = self.dense_prompt.is_some();
        if dense && self.dense_prompt != Some(schedule) {
            return Err(CpuError::Graph("dense prefill differs from admission"));
        }
        let devices = &mut self.devices;
        let (Some(gdn), Some(qsa), Some(_), Some(_), Some(_)) = (
            devices.gdn.as_mut(),
            devices.qsa.as_mut(),
            devices.experts.as_ref(),
            devices.hc.as_ref(),
            devices.head.as_ref(),
        ) else {
            return Err(CpuError::Graph(
                "GPU prompt prefill requires full mixers, HC, head, and experts",
            ));
        };
        if !qsa.is_full()
            || !self
                .cpu
                .frontier
                .layers
                .iter()
                .enumerate()
                .all(|(i, layer)| match layer {
                    LayerState::Gdn(_) => gdn.manages(i),
                    LayerState::Qsa(_) => qsa.manages(i),
                })
        {
            return Err(CpuError::Graph(
                "GPU prompt prefill requires all GDN and full QSA layers",
            ));
        }
        let width = cfg.embedding_width as usize;
        let eps = cfg.rms_epsilon as f32;
        let vocab = cfg.vocab_size as usize;
        let graph = &self.cpu.graph;
        let frontier = &mut self.cpu.frontier;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(match output {
                PromptLogits::All => ids.len(),
                PromptLogits::Last => 1,
            })
            .map_err(|_| CpuError::Allocation)?;
        gdn.begin_prefill().map_err(CpuError::GpuGdn)?;
        qsa.begin_prefill().map_err(CpuError::GpuQsa)?;
        for (batch, tokens) in ids.chunks(group).enumerate() {
            let first = batch * group;
            let mut rows = Vec::with_capacity(tokens.len());
            for &token in tokens {
                let embedding =
                    measure(Op::Embedding, || graph.embedding.read_row(token as usize))?;
                finite(&embedding, "token embedding")?;
                let mut residual = zeros(width * cfg.hc_count as usize)?;
                for stream in residual.chunks_exact_mut(width) {
                    stream.copy_from_slice(&embedding);
                }
                rows.push(PromptRow { token, residual });
            }
            let mut operands: Vec<ExpertInput> = Vec::with_capacity(rows.len());
            for (i, (layer, state)) in graph.layers.iter().zip(&mut frontier.layers).enumerate() {
                let mut apply_ple = |row: &mut PromptRow| -> Result<(), CpuError> {
                    if i == cfg.ple.layer as usize {
                        let delta = measure(Op::Ple, || {
                            graph.ple.prepare(
                                &frontier.ple,
                                row.token,
                                &mut row.residual,
                                width,
                                eps,
                            )
                        })
                        .map_err(|error| layer_error(i, error))?;
                        // The session is consumed; this writable history is private.
                        frontier.ple.commit(delta);
                    }
                    Ok(())
                };
                if dense {
                    for row in &mut rows {
                        apply_ple(row)?;
                    }
                    for (at, part) in rows.chunks_mut(tile).enumerate() {
                        let inputs =
                            prepare_dense_layer(i, first + at * tile, state, part, eps, devices)
                                .map_err(|error| layer_error(i, error))?;
                        operands.extend(inputs);
                    }
                } else {
                    for (offset, row) in rows.iter_mut().enumerate() {
                        apply_ple(row)?;
                        let (pending, mixed, injection) = layer
                            .prepare_expert_input::<true>(
                                state,
                                &mut row.residual,
                                width,
                                eps,
                                None, // text-only prompt; no media rotary axes
                                None,
                                Some((first + offset, i, EvalDevice::Mixers(devices))),
                            )
                            .map_err(|error| layer_error(i, error))?;
                        if !matches!(pending, Pending::GdnDevice | Pending::QsaDevice) {
                            return Err(CpuError::Graph("unmanaged mixer in GPU prompt prefill"));
                        }
                        operands.push((mixed, injection));
                    }
                }
                project_expert_group(i, layer, &mut rows, &operands, schedule, devices)
                    .map_err(|error| layer_error(i, error))?;
                operands.clear();
            }
            let end = first + tokens.len();
            let last = end - 1; // the mixer readiness API takes the inclusive position
            if !devices
                .gdn
                .as_ref()
                .is_some_and(|gdn| gdn.prefill_ready(last))
                || !devices
                    .qsa
                    .as_ref()
                    .is_some_and(|qsa| qsa.prefill_ready(last))
            {
                return Err(CpuError::Graph("incomplete private GPU prompt chunk"));
            }
            for (offset, row) in rows.into_iter().enumerate() {
                if matches!(output, PromptLogits::Last) && first + offset + 1 != ids.len() {
                    continue;
                }
                let (mixed, _) =
                    measure(Op::HeadMix, || graph.head.mix(&row.residual, width, eps))?;
                logits.push(graph.project_head(&mixed, vocab, devices.head.as_mut())?);
            }
            frontier.pos = end as u64;
        }
        Ok(logits)
    }
}

// The layer-major expert backend sees every route of the layer, independent of
// the mixer workspace's tile width. The existing path keeps its admitted group.
fn project_expert_group(
    index: usize,
    layer: &Layer,
    rows: &mut [PromptRow],
    operands: &[ExpertInput],
    schedule: Schedule,
    devices: &mut DeviceMixers<'_>,
) -> Result<(), CpuError> {
    if operands.len() != rows.len() {
        return Err(CpuError::Graph("GPU prefill expert input row count"));
    }
    let experts = devices.experts.as_mut().expect("validated experts");
    let inputs: Vec<_> = operands.iter().map(|(mixed, _)| mixed.as_slice()).collect();
    let outputs = layer.moe.run_gpu_prefill(
        &inputs,
        index,
        experts,
        devices.hc.as_mut().filter(|hc| hc.has_router()),
        matches!(schedule, Schedule::LayerMajor { .. }),
    )?;
    if outputs.len() != rows.len() {
        return Err(CpuError::Graph("GPU prefill expert row count"));
    }
    for ((row, (_, injection)), output) in rows.iter_mut().zip(operands).zip(outputs) {
        Layer::scatter_expert(&mut row.residual, &output, injection)?;
    }
    Ok(())
}

/// Stateless HC phases surround one layer-local causal mixer transaction.
/// Every borrowed row belongs to this chunk, and each scatter uses the same
/// original injection and order as the scalar path.
fn prepare_dense_layer(
    layer: usize,
    first: usize,
    state: &LayerState,
    rows: &mut [PromptRow],
    eps: f32,
    devices: &mut DeviceMixers<'_>,
) -> Result<Vec<ExpertInput>, CpuError> {
    let hc = devices.hc.as_mut().expect("dense HC was validated");
    let views: Vec<_> = rows.iter().map(|row| row.residual.as_slice()).collect();
    let attention =
        measure(Op::CudaHc, || hc.mix_prefill(layer, false, &views)).map_err(CpuError::GpuHc)?;
    if attention.len() != rows.len() {
        return Err(CpuError::Graph("dense HC attention row count"));
    }
    let inputs: Vec<_> = attention
        .iter()
        .map(|(mixed, _)| mixed.as_slice())
        .collect();
    let outputs = match state {
        LayerState::Gdn(_) => measure(Op::CudaGdn, || {
            devices
                .gdn
                .as_mut()
                .expect("dense GDN was validated")
                .prefill_chunk(layer, first, &inputs, eps)
        })
        .map_err(CpuError::GpuGdn)?,
        LayerState::Qsa(_) => measure(Op::CudaQsa, || {
            devices
                .qsa
                .as_mut()
                .expect("dense QSA was validated")
                .prefill_chunk(layer, first, &inputs, eps)
        })
        .map_err(CpuError::GpuQsa)?,
    };
    if outputs.len() != rows.len() {
        return Err(CpuError::Graph("dense token mixer row count"));
    }
    for ((row, (_, injection)), output) in rows.iter_mut().zip(attention).zip(outputs) {
        measure(Op::HcScatter, || {
            super::scatter(&mut row.residual, &output, &injection)
        });
    }
    let views: Vec<_> = rows.iter().map(|row| row.residual.as_slice()).collect();
    let ffn =
        measure(Op::CudaHc, || hc.mix_prefill(layer, true, &views)).map_err(CpuError::GpuHc)?;
    if ffn.len() != rows.len() {
        return Err(CpuError::Graph("dense HC FFN row count"));
    }
    Ok(ffn)
}

#[cfg(test)]
mod m25_qualification;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the original pack, sealed M21 images and the leased CUDA pair"]
    fn dense_prompt_handoff_matches_scalar_decode() {
        use crate::{gpu_experts::HybridOptions, pack::QfnPack};
        use std::path::PathBuf;

        let pack_dir = PathBuf::from(std::env::var_os("DAFLASH_HANDOFF_PACK").unwrap());
        let images = PathBuf::from(std::env::var_os("DAFLASH_HANDOFF_IMAGES").unwrap());
        let corpus = PathBuf::from(std::env::var_os("DAFLASH_HANDOFF_TOKENS").unwrap());
        let mut ids: Vec<u32> = std::fs::read_to_string(corpus)
            .unwrap()
            .trim()
            .split(',')
            .map(|id| id.parse().unwrap())
            .collect();
        assert_eq!(ids.len(), 128);
        ids.extend_from_within(..16);
        // SAFETY: the operator supplies the previously verified immutable original pack.
        let pack = unsafe { QfnPack::open_trusted_file_backed(&pack_dir, 88 << 30) }.unwrap();
        let options = HybridOptions::for_serve(Some(&images)).unwrap();
        let open_dense =
            || GpuMixerEval::open_configured_prefill(&pack, ids.len(), &options, 32, None).unwrap();
        let same = |pos: usize, expected: &[f32], actual: &[f32]| {
            assert_eq!(expected.len(), actual.len());
            if let Some(i) = expected
                .iter()
                .zip(actual)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                panic!("different logit at position {pos} vocabulary coordinate {i}");
            }
        };
        let expected = {
            let mut scalar =
                GpuMixerEval::open_configured(&pack, ids.len(), &options, None).unwrap();
            let rows: Vec<_> = ids.iter().map(|&id| scalar.step(id).unwrap()).collect();
            scalar.finish().unwrap();
            rows
        };
        {
            let mut dense = open_dense();
            assert!(dense.step(ids[0]).is_err());
            let rows = dense
                .prefill_decode_inner(&ids[..128], 32, PromptLogits::All)
                .unwrap();
            assert_eq!(dense.position(), 128);
            assert_eq!(rows.len(), 128);
            for (pos, row) in rows.iter().enumerate() {
                same(pos, &expected[pos], row);
            }
            for pos in 128..ids.len() {
                same(pos, &expected[pos], &dense.step(ids[pos]).unwrap());
            }
            assert_eq!(dense.position(), 144);
            dense.finish().unwrap();
        }
        // Cover the public API, odd parity and the one-row short prompt.
        for (prompt, decode) in [(128, 16), (33, 3), (1, 3)] {
            let (mut dense, last) = open_dense().prefill_for_decode(&ids[..prompt], 32).unwrap();
            assert_eq!(dense.position(), prompt as u64);
            same(prompt - 1, &expected[prompt - 1], &last);
            for pos in prompt..prompt + decode {
                same(pos, &expected[pos], &dense.step(ids[pos]).unwrap());
            }
            dense.finish().unwrap();
        }
        assert!(open_dense().prefill_for_decode(&[u32::MAX], 32).is_err());
        println!(
            "dense_decode_handoff prompt=128 chunk=32 decode=16 rows=144 bitwise=true odd=33 short=1"
        );
    }

    #[test]
    fn layer_major_handoff_requires_the_reserved_prompt_and_a_decode_seat() {
        assert!(validate_layer_capacity(1024, 1040, 262144).is_ok());
        assert!(validate_layer_capacity(4096, 4097, 262144).is_ok());
        for (prompt, capacity, context) in
            [(0, 16, 64), (16, 16, 64), (16, 17, 16), (4097, 4098, 8192)]
        {
            assert!(validate_layer_capacity(prompt, capacity, context).is_err());
        }
        let admitted = Schedule::LayerMajor {
            tile: 512,
            decode_prompt: Some(1024),
        };
        assert!(handoff_schedule(Some(admitted), 1024, 512).is_ok());
        for (ids, tile) in [(1023, 512), (1025, 512), (1024, 511)] {
            assert!(handoff_schedule(Some(admitted), ids, tile).is_err());
        }
        assert!(
            handoff_schedule(
                Some(Schedule::LayerMajor {
                    tile: 512,
                    decode_prompt: None
                }),
                1024,
                512
            )
            .is_err()
        );
        assert!(handoff_schedule(Some(Schedule::Chunks(512)), 1024, 512).is_ok());
        assert!(handoff_schedule(None, 1024, 512).is_err());
    }

    #[test]
    fn prefill_rejects_invalid_prompt_before_execution() {
        assert!(validate_prompt(&[2, 5, 2], Schedule::Chunks(2), 0, 3, 6).is_ok());
        assert!(matches!(
            validate_prompt(&[2, 6], Schedule::Chunks(2), 0, 2, 6),
            Err(CpuError::InvalidToken { token_id: 6, .. })
        ));
        assert!(matches!(
            validate_prompt(&[2, 5], Schedule::Chunks(2), 0, 1, 6),
            Err(CpuError::ContextFull { limit: 1 })
        ));
        for (ids, chunk, pos) in [
            (&[][..], 2, 0),
            (&[2][..], 1, 0),
            (&[2][..], 513, 0),
            (&[2][..], 2, 1),
        ] {
            assert!(validate_prompt(ids, Schedule::Chunks(chunk), pos, 128, 6).is_err());
        }
        assert!(validate_prompt(&[2; 128], Schedule::Chunks(32), 0, 128, 6).is_ok());
        let stock = Schedule::Chunks(512);
        assert!(validate_prompt(&[2; 1024], stock, 0, 2048, 6).is_ok());
        assert!(validate_prompt(&[2; 2048], stock, 0, 2048, 6).is_ok());
        assert!(validate_prompt(&[2; 2049], stock, 0, 2049, 6).is_err());
    }

    #[test]
    fn layer_major_keeps_one_group_with_bounded_tiles() {
        let mode = Schedule::LayerMajor {
            tile: 512,
            decode_prompt: None,
        };
        assert!(validate_prompt(&[2; 4096], mode, 0, 4096, 6).is_ok());
        assert!(validate_prompt(&[2; 4097], mode, 0, 4097, 6).is_err());
        assert!(validate_prompt(&[2; 513], mode, 0, 512, 6).is_err());
        assert!(validate_prompt(&[2; 513], mode, 1, 4096, 6).is_err());
        assert_eq!(mode.group(513), 513);
        assert_eq!(mode.tile(), 512);
        let mut ids = [2; 513];
        ids[512] = 6;
        assert!(matches!(
            validate_prompt(&ids, mode, 0, 4096, 6),
            Err(CpuError::InvalidToken { token_id: 6, .. })
        ));
    }
}
