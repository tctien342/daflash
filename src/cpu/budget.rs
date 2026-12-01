//! Logical CPU sequence-state payload for admission and next-step growth (DEV-02 / SCH-03 / SLT-01).
use core::{fmt, mem::size_of};

use crate::model::{Attention, GdnConfig, QfnConfig, QsaConfig};

/// A CPU step's state payload could not be projected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuStateBudgetError {
    ContextFull { limit: u64 },
    InvalidGeometry,
    Overflow,
}

impl fmt::Display for CpuStateBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContextFull { limit } => write!(f, "QFN native context limit {limit} reached"),
            Self::InvalidGeometry => f.write_str("invalid CPU state geometry"),
            Self::Overflow => f.write_str("CPU state payload byte count overflow"),
        }
    }
}

impl std::error::Error for CpuStateBudgetError {}

use super::{LayerState, QfnCpu};
use CpuStateBudgetError::{ContextFull, InvalidGeometry, Overflow};

impl QfnCpu<'_> {
    /// Absolute next-step charge for this executor's own geometry and committed position.
    pub fn next_step_state_bytes(&self) -> Result<usize, CpuStateBudgetError> {
        next_step_state_bytes(self.cfg.as_ref(), self.position())
    }

    /// Logical payload retained at the committed position, including at full context.
    /// Counts GDN recurrent and convolution state, QSA KV and both kinds of index rows,
    /// and PLE history and its two predecessor IDs. Excludes weights, logits, pending
    /// updates, scalar bookkeeping, vector capacity and allocator overhead. This
    /// measures neither RSS nor a serialized checkpoint, and does not reserve bytes.
    pub fn committed_state_bytes(&self) -> usize {
        // These are lengths of distinct live storage, not products of untrusted dimensions.
        self.frontier.layers.iter().fold(
            self.frontier.ple.logical_payload_bytes(),
            |bytes, layer| {
                let floats = match layer {
                    LayerState::Gdn(state) => state.logical_f32_len(),
                    LayerState::Qsa(state) => state.logical_f32_lengths().into_iter().sum(),
                };
                bytes + floats * size_of::<f32>()
            },
        )
    }
}

/// Peak logical state bytes for one CPU step at `position`, the number of already committed tokens.
/// Call with the validated pack's [`QfnConfig`] at zero before constructing the executor, and at
/// [`super::QfnCpu::position`] before each subsequent step. This is an absolute, next-step total,
/// not a delta or an alias-wide reservation. The calculation does not allocate or run operators.
///
/// Counts retained and staged GDN, QSA and PLE f32 state, including QSA append overlap and PLE
/// token IDs. Excludes operator scratch (including activations, QSA scores and logits), weights
/// (mapped and decoded), vector metadata and spare capacity, reallocation copies, and allocator
/// overhead. This is not a bound on the process's RAM or RSS.
pub fn next_step_state_bytes(cfg: &QfnConfig, position: u64) -> Result<usize, CpuStateBudgetError> {
    if position >= cfg.context_length {
        return Err(ContextFull {
            limit: cfg.context_length,
        });
    }
    let next = position + 1; // position < context_length <= u64::MAX
    let gdn = gdn_elements(&cfg.gdn)?;
    let (kv, index) = qsa_widths(&cfg.qsa)?;
    let ple_channels = mul(cfg.embedding_width, cfg.hc_count)?;
    let ple_taps = cfg.ple.conv_kernel.checked_sub(1).ok_or(InvalidGeometry)?;
    if ple_channels == 0 || cfg.ple.ngram_size != 3 {
        return Err(InvalidGeometry);
    }
    let ple_history = mul(ple_channels, mul(ple_taps, cfg.ple.ngram_size)?)?;
    let mut prepared = add(ple_history, ple_channels)?;
    let mut released = 0;
    let mut commit_extra = 0;
    for &layer in &cfg.layers {
        match layer {
            Attention::Gdn => {
                prepared = add(prepared, mul(gdn, 2)?)?;
                // Replacing the recurrent state moves the staged buffers and drops the old ones.
                released = add(released, gdn)?;
            }
            Attention::Qsa {
                compression_ratio: pool,
            } => {
                if pool < 2 {
                    return Err(InvalidGeometry);
                }
                let tail = position % pool;
                let completes = next.is_multiple_of(pool);
                // Include both the staged raw key and the pooled key on a block's last cell.
                let index_rows = add(add(position / pool, tail)?, 1 + u64::from(completes))?;
                prepared = add(prepared, add(mul(next, kv)?, mul(index_rows, index)?)?)?;

                // commit appends K/V and one raw or pooled key before dropping the source rows.
                // At pool completion the old raw tail is still live when the pooled row is copied.
                // Only the overlap not offset by an earlier layer's release raises the peak.
                let append = add(kv, index)?;
                commit_extra = commit_extra.max(append.saturating_sub(released));
                if completes {
                    // The old raw tail and the staged raw key are both discarded.
                    released = add(released, mul(tail + 1, index)?)?;
                }
            }
        }
    }
    // The PLE commit copies into its allocated ring in place; no additional elements become live.
    let floats = mul(add(prepared, commit_extra)?, size_of::<f32>() as u64)?;
    let ple_ids = (size_of::<[u32; 2]>() + size_of::<u32>()) as u64;
    usize::try_from(add(floats, ple_ids)?).map_err(|_| Overflow)
}

fn gdn_elements(gdn: &GdnConfig) -> Result<u64, CpuStateBudgetError> {
    let width = gdn.state_size;
    let value = mul(width, gdn.time_step_rank)?;
    let channels = add(mul(mul(width, gdn.group_count)?, 2)?, value)?;
    let taps = gdn.conv_kernel.checked_sub(1).ok_or(InvalidGeometry)?;
    if width == 0
        || gdn.group_count == 0
        || gdn.time_step_rank == 0
        || value != gdn.inner_size
        || channels != gdn.conv_width
    {
        return Err(InvalidGeometry);
    }
    add(mul(width, value)?, mul(channels, taps)?)
}

fn qsa_widths(qsa: &QsaConfig) -> Result<(u64, u64), CpuStateBudgetError> {
    if qsa.key_width == 0
        || qsa.key_width != qsa.value_width
        || qsa.kv_head_count == 0
        || qsa.indexer_key_width == 0
    {
        return Err(InvalidGeometry);
    }
    let kv = mul(mul(qsa.kv_head_count, qsa.key_width)?, 2)?;
    Ok((kv, qsa.indexer_key_width))
}

fn add(a: u64, b: u64) -> Result<u64, CpuStateBudgetError> {
    a.checked_add(b).ok_or(Overflow)
}

fn mul(a: u64, b: u64) -> Result<u64, CpuStateBudgetError> {
    a.checked_mul(b).ok_or(Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{
        LayerState, Pending, QfnCpu,
        tests::{fixture_config, fixture_weights},
    };

    #[test]
    fn committed_payload_counts_only_live_rows_even_after_a_failed_pool_completion() {
        let mut cfg = fixture_config();
        cfg.layers[3] = Attention::Qsa {
            compression_ratio: 2,
        };
        let shard = fixture_weights(&cfg);
        let source = |name: &str| shard.tensor(name);
        let native = source("per_layer_token_embd.weight").unwrap();
        let mut cpu = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
        // 47 GDN layers: 8 recurrent + 8 conv floats each. PLE: 3 × 32 floats + 2 IDs.
        let base = 4 * (47 * (8 + 8) + 3 * 32 + 2);
        assert_eq!(cpu.committed_state_bytes(), base);
        // QSA holds 4 K/V floats per token and 2 floats per pooled or raw index row.
        for (p, (id, qsa_floats)) in [(0, 6), (2, 10), (1, 16), (0, 20)].into_iter().enumerate() {
            let before = cpu.committed_state_bytes();
            if p == 1 {
                let mut bad =
                    crate::cpu::packed::Packed::load(&source, "test_bad_output.weight", &[16, 3])
                        .unwrap();
                cpu.swap_test_output(&mut bad);
                assert!(matches!(
                    cpu.step(id),
                    Err(crate::cpu::CpuError::NonFinite("output logits"))
                ));
                cpu.swap_test_output(&mut bad);
                assert_eq!(cpu.position(), p as u64);
                assert_eq!(cpu.committed_state_bytes(), before);
            }
            let pending = cpu.prepare_step(id).unwrap();
            assert_eq!(cpu.committed_state_bytes(), before);
            let peak = cpu.next_step_state_bytes().unwrap();
            assert_eq!(peak, next_step_state_bytes(&cfg, p as u64).unwrap());
            cpu.commit_step(pending);
            assert_eq!(cpu.committed_state_bytes(), base + 4 * qsa_floats);
            assert!(cpu.committed_state_bytes() < peak);
        }
        assert_eq!(cpu.position(), cfg.context_length);
        assert_eq!(cpu.committed_state_bytes(), base + 80);
        assert_eq!(cpu.next_step_state_bytes(), Err(ContextFull { limit: 4 }));
    }

    #[test]
    fn projected_peak_matches_real_state_through_two_qsa_pools() {
        for leading_qsa in [false, true] {
            let qsa = Attention::Qsa {
                compression_ratio: 2,
            };
            let mut cfg = fixture_config();
            cfg.layers[3] = qsa;
            if leading_qsa {
                // Exercise an append that increases the graph peak: no prior GDN was freed.
                cfg.layers[0] = qsa;
            }
            let shard = fixture_weights(&cfg);
            let source = |name: &str| shard.tensor(name);
            let native = source("per_layer_token_embd.weight").unwrap();
            let mut cpu = QfnCpu::bind(&cfg, native.info(), &source).unwrap();

            for (p, (id, old_pooled, old_tail, new_pooled, new_tail)) in [
                (0, 0, 0, 0, 2), // first raw key and no completed pool
                (2, 0, 2, 2, 0), // first pool completes; raw tail is consumed
                (1, 2, 0, 2, 2), // keep the pooled key and start a new tail
                (0, 2, 2, 4, 0), // next pooling boundary
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(cpu.position(), p as u64);
                let bytes = next_step_state_bytes(&cfg, cpu.position()).unwrap();
                let prepared = cpu.prepare_step(id).unwrap();
                assert_eq!(cpu.position(), p as u64);
                let mut live_bytes =
                    cpu.frontier.ple.logical_payload_bytes() + prepared.ple.logical_payload_bytes();
                let mut first_append = 0;
                for (i, (layer, pending)) in
                    cpu.frontier.layers.iter().zip(&prepared.layers).enumerate()
                {
                    let live_floats = match (layer, pending) {
                        (LayerState::Gdn(state), Pending::Gdn(next)) => {
                            assert_eq!(state.logical_f32_len(), next.logical_f32_len());
                            state.logical_f32_len() + next.logical_f32_len()
                        }
                        (LayerState::Qsa(state), Pending::Qsa(next)) => {
                            let old = state.logical_f32_lengths();
                            let add = next.logical_f32_lengths();
                            assert_eq!(old, [p * 2, p * 2, old_pooled, old_tail]);
                            assert_eq!(add, [2, 2, new_pooled - old_pooled, 2]);
                            if i == 0 {
                                // Before the first QSA drops its sources, commit has appended both
                                // KV rows and either the raw key or the fresh pooled key.
                                let copied_index = if add[2] > 0 { add[2] } else { add[3] };
                                first_append = add[0] + add[1] + copied_index;
                            }
                            old.into_iter().chain(add).sum()
                        }
                        _ => panic!("pending state does not match the live mixer"),
                    };
                    live_bytes += live_floats * size_of::<f32>();
                }
                // Every later QSA append is already offset by an earlier GDN release in this
                // fixture. Compare against the actual old + pending buffers, not reserved capacity.
                assert_eq!(
                    bytes,
                    live_bytes + first_append * size_of::<f32>(),
                    "position {p}"
                );

                let logits = cpu.commit_step(prepared);
                assert!(crate::cpu::greedy(&logits).is_some());
                for layer in &cpu.frontier.layers {
                    if let LayerState::Qsa(state) = layer {
                        assert_eq!(
                            state.logical_f32_lengths(),
                            [(p + 1) * 2, (p + 1) * 2, new_pooled, new_tail]
                        );
                    }
                }
            }
            assert_eq!(
                next_step_state_bytes(&cfg, cpu.position()),
                Err(ContextFull { limit: 4 })
            );
        }
    }

    #[test]
    fn projection_checks_geometry_growth_and_byte_overflow() {
        let mut cfg = fixture_config();
        cfg.layers[3] = Attention::Qsa {
            compression_ratio: 0,
        };
        assert_eq!(next_step_state_bytes(&cfg, 0), Err(InvalidGeometry));

        cfg.layers[3] = Attention::Qsa {
            compression_ratio: 2,
        };
        cfg.context_length = u64::MAX;
        assert_eq!(next_step_state_bytes(&cfg, u64::MAX - 1), Err(Overflow));
        assert_eq!(
            next_step_state_bytes(&cfg, u64::MAX),
            Err(ContextFull { limit: u64::MAX })
        );

        // The f32 element count fits in u64, but its byte count does not.
        cfg.gdn.conv_kernel = 1 << 53;
        assert_eq!(next_step_state_bytes(&cfg, 0), Err(Overflow));
        cfg.gdn.state_size = u64::MAX;
        assert_eq!(next_step_state_bytes(&cfg, 0), Err(Overflow));
    }
}
