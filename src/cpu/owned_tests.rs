//! A committed DEV-02 executor can move across a lifetime and thread boundary (SLT-03/04, CAC-03/04).
use super::{CpuError, LayerState, QfnCpu, packed::Packed, qsa::QsaState, tests};
use crate::model::{Attention, QfnConfig};

const PREFIX: [u32; 4] = [0, 2, 0, 2];
const SUFFIX: [u32; 5] = [2, 0, 1, 2, 0];
const POOL: usize = 3;

#[test]
fn mapped_frontier_rows_and_failed_steps() {
    let cfg = config();
    let shard = tests::fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    let mut cpu = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut clean = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut retained_prefix_row = None;

    for (p, id) in PREFIX.into_iter().chain(SUFFIX).enumerate() {
        let frontier = || (p as u64, [p * 2, p * 2, 2 * (p / POOL), 2 * (p % POOL)]);
        let bytes = cpu.committed_state_bytes();
        let next_peak = cpu.next_step_state_bytes().unwrap();
        assert_eq!(
            (cpu.position(), qsa_state(&cpu).logical_f32_lengths()),
            frontier()
        );
        if p == 0 {
            assert!(matches!(cpu.step(3), Err(CpuError::InvalidToken { .. })));
        }
        if p == 5 {
            let mut bad = Packed::load(&source, "test_bad_output.weight", &[16, 3]).unwrap();
            cpu.swap_test_output(&mut bad);
            // Fails after every mixer and PLE have prepared, at a QSA pool completion.
            assert!(matches!(
                cpu.step(id),
                Err(CpuError::NonFinite("output logits"))
            ));
            cpu.swap_test_output(&mut bad);
        }
        assert_eq!(
            (cpu.position(), qsa_state(&cpu).logical_f32_lengths()),
            frontier()
        );
        assert_eq!(cpu.committed_state_bytes(), bytes);
        assert_eq!(cpu.next_step_state_bytes().unwrap(), next_peak);

        let logits = cpu.step(id).unwrap();
        let expected = clean.step(id).unwrap();
        let bits: [u32; 3] = std::array::from_fn(|j| logits[j].to_bits());
        assert_eq!(logits.len(), bits.len());
        assert_eq!(expected.len(), bits.len());
        assert!(bits.into_iter().eq(expected.into_iter().map(f32::to_bits)));
        assert_eq!(cpu.position(), p as u64 + 1);
        println!(
            "frontier={} id={id} live={} step_peak={next_peak} bits={bits:08x?}",
            cpu.position(),
            cpu.committed_state_bytes(),
        );
        if p == 4 {
            retained_prefix_row = Some((logits, bits));
        }
    }

    let position = cpu.position();
    let bytes = cpu.committed_state_bytes();
    assert_eq!(position, cfg.context_length);
    assert!(matches!(cpu.step(0), Err(CpuError::ContextFull { limit }) if limit == position));
    assert_eq!(cpu.position(), position);
    assert_eq!(cpu.committed_state_bytes(), bytes);
    let (row, bits) = retained_prefix_row.unwrap();
    assert_eq!(bits, std::array::from_fn(|j| row[j].to_bits()));
}

fn config() -> QfnConfig {
    let mut cfg = tests::fixture_config();
    cfg.context_length = (PREFIX.len() + SUFFIX.len()) as u64;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: POOL as u64,
    };
    cfg.qsa.indexer_top_k = POOL as u64;
    cfg
}

fn qsa_state<'a>(cpu: &'a QfnCpu<'_>) -> &'a QsaState {
    let LayerState::Qsa(state) = &cpu.frontier.layers[3] else {
        unreachable!("fixture QSA layer")
    };
    state
}

#[test]
fn owned_cpu_resumes_bit_exactly_after_source_drop_and_thread_transfer() {
    let (cpu, qsa_address, next_peak, prefix_logits) = {
        let cfg = config();
        let shard = tests::fixture_weights(&cfg);
        let source = |name: &str| shard.tensor(name);
        let native = source("per_layer_token_embd.weight").unwrap();
        let mut cpu = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
        assert!(std::ptr::eq(cpu.cfg.as_ref(), &cfg));
        let logits = PREFIX.map(|id| cpu.step(id).unwrap());
        // Repeated IDs produce different logits with different histories.
        assert_ne!(logits[0], logits[2]);
        assert_ne!(logits[1], logits[3]);
        assert_eq!(cpu.position(), 4);
        assert_eq!(qsa_state(&cpu).logical_f32_lengths(), [8, 8, 2, 2]);
        // Address of committed QSA state inline in the nonempty layer allocation.
        // Only the address (not a pointer to dereference) crosses the thread boundary.
        let qsa_address = std::ptr::from_ref(qsa_state(&cpu)).addr();
        let next_peak = cpu.next_step_state_bytes().unwrap();
        (cpu.into_owned(), qsa_address, next_peak, logits)
    };

    // The config, source, native view and VerifiedShard above are gone. Unscoped
    // spawn requires the owned executor to be Send + 'static.
    let successor_logits = std::thread::spawn(move || {
        let mut cpu = cpu;
        assert_eq!(std::ptr::from_ref(qsa_state(&cpu)).addr(), qsa_address);
        assert_eq!(cpu.position(), 4);
        assert_eq!(qsa_state(&cpu).logical_f32_lengths(), [8, 8, 2, 2]);
        // GDN: 47 × (8 recurrent + 8 conv); PLE: 3 × 32 history + 2 IDs;
        // QSA: 8 K + 8 V + 2 pooled + 2 raw tail. Each element is four bytes.
        assert_eq!(cpu.committed_state_bytes(), 4 * (47 * 16 + 3 * 32 + 2 + 20));
        assert_eq!(cpu.next_step_state_bytes().unwrap(), next_peak);
        // The first suffix step reads both PLE predecessor IDs and its dilated row
        // from prefix position 1 (zero-based). QSA completes pools at positions 6 and 9.
        SUFFIX.map(|id| {
            let logits = cpu.step(id).unwrap();
            let pos = cpu.position() as usize;
            assert_eq!(
                qsa_state(&cpu).logical_f32_lengths(),
                [2 * pos, 2 * pos, 2 * (pos / POOL), 2 * (pos % POOL)]
            );
            logits
        })
    })
    .join()
    .unwrap();

    // Bind independently to another verified GGUF snapshot, then run uninterrupted
    // from zero. The suffix exercises QSA pool completion and the active PLE history.
    let cfg = config();
    let shard = tests::fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    let mut control = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    for (i, (id, observed)) in PREFIX
        .into_iter()
        .chain(SUFFIX)
        .zip(prefix_logits.into_iter().chain(successor_logits))
        .enumerate()
    {
        let expected = control.step(id).unwrap();
        assert_eq!(observed.len(), expected.len());
        for (j, (actual, reference)) in observed.into_iter().zip(expected).enumerate() {
            assert_eq!(actual.to_bits(), reference.to_bits(), "step {i}, logit {j}");
        }
    }
}
