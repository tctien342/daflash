//! CPU-level checks on the real mapped fixture; authorization and slot drain belong to serving.
use crate::{
    cpu::{
        CpuCheckpoint, CpuCheckpointCounters, CpuCheckpointError, CpuCheckpointLayout,
        CpuGeneration, CpuStateSchema, RestoredCpu, charged_session_tests::bind_reduced,
        checkpoint_cpu_counters, greedy, tests as fixtures, with_checkpoint_copy_hook,
    },
    model::{Attention, QfnConfig},
};

use super::*;

const PREFIX: [u32; 5] = [0, 2, 0, 2, 2];
const SOURCE: usize = 6644;
const ROW: usize = 12;
const SEAL: usize = 3536;
const RESTORE: usize = 6688;
const FIRST_STEP: usize = 6700;
const THROUGH_EIGHT: usize = 6724;

fn config() -> QfnConfig {
    let mut cfg = fixtures::fixture_config();
    cfg.context_length = 9;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    cfg.qsa.indexer_top_k = 3;
    cfg
}

fn bits(row: &[f32]) -> [u32; 3] {
    assert_eq!(row.len(), 3);
    std::array::from_fn(|i| row[i].to_bits())
}

#[test]
fn attach_same_generation_without_steps_then_diverge_across_pool_boundary() {
    let cfg = config();
    let weights = fixtures::fixture_weights(&cfg);
    let mut source = bind_reduced(&cfg, &weights).unwrap().into_owned();
    let generation: CpuGeneration = source.checkpoint_generation();
    assert_eq!(generation.vocab_size(), 3);
    assert_eq!(generation.native_context(), 9);
    assert!(
        !generation.same(
            &bind_reduced(&cfg, &weights)
                .unwrap()
                .into_owned()
                .checkpoint_generation()
        )
    );
    let mut controls = [
        bind_reduced(&cfg, &weights).unwrap(),
        bind_reduced(&cfg, &weights).unwrap(),
    ];
    drop(weights);

    let ledger = CpuByteBudget::new(2 * THROUGH_EIGHT + SEAL);
    let mut permit = ledger
        .try_reserve(source.next_step_state_bytes().unwrap())
        .unwrap();
    let source_row_permit = ledger.try_reserve(ROW).unwrap();
    for id in PREFIX[..4].iter().copied() {
        permit
            .try_grow_to(source.next_step_state_bytes().unwrap())
            .unwrap();
        source.step(id).unwrap();
    }
    permit
        .try_grow_to(source.next_step_state_bytes().unwrap())
        .unwrap();
    let row = source.step(PREFIX[4]).unwrap();
    for control in &mut controls {
        for id in PREFIX[..4].iter().copied() {
            control.step(id).unwrap();
        }
        assert_eq!(bits(&row), bits(&control.step(PREFIX[4]).unwrap()));
    }
    assert_eq!(ledger.used_bytes(), SOURCE + ROW);
    let layout: CpuCheckpointLayout = source.checkpoint_layout().unwrap();
    assert_eq!(layout.schema, CpuStateSchema::TypedV1);
    assert_eq!(layout.schema.version(), 1);
    assert_eq!(layout.live_state_bytes, 3504);
    assert_eq!(layout.next_step_state_bytes, 6676);
    assert_eq!(layout.row_bytes, ROW);
    assert_eq!(layout.seal_bytes().unwrap(), SEAL);
    assert_eq!(layout.restore_bytes().unwrap(), RESTORE);
    let seal = ledger.try_reserve(SEAL).unwrap();
    let snapshot: CpuCheckpoint = source
        .try_seal(&permit, &ledger, seal, &PREFIX, &row)
        .unwrap();
    assert_eq!(ledger.used_bytes(), SOURCE + ROW + SEAL);
    assert_eq!(snapshot.layout().unwrap(), layout);
    assert!(snapshot.generation().same(&generation));
    assert!(snapshot.on_ledger(&ledger));
    assert_eq!(snapshot.prefix(), PREFIX);
    let checkpoint_bits = bits(&row);
    assert_eq!(bits(snapshot.row()), checkpoint_bits);
    drop(source);
    drop(permit);
    drop(row);
    drop(source_row_permit);
    assert_eq!(ledger.used_bytes(), SEAL);

    let start: CpuCheckpointCounters = checkpoint_cpu_counters();
    let mut children: [RestoredCpu; 2] = std::array::from_fn(|_| {
        snapshot
            .try_restore(&ledger, ledger.try_reserve(RESTORE).unwrap())
            .unwrap()
    });
    let end = checkpoint_cpu_counters();
    assert_eq!(end.step_attempts, start.step_attempts);
    assert_eq!(end.step_prepares, start.step_prepares);
    assert_eq!(end.step_commits, start.step_commits);
    assert_eq!(end.copy_attempts - start.copy_attempts, 2);
    assert_eq!(ledger.used_bytes(), SEAL + 2 * RESTORE);

    for ((child, control), suffix) in children.iter_mut().zip(&mut controls).zip([[0, 2], [2, 0]]) {
        assert_eq!(child.position(), 5);
        assert_eq!(child.committed_state_bytes(), 3504);
        assert_eq!(bits(child.row()), bits(snapshot.row()));
        for id in suffix {
            assert_eq!(
                bits(child.step(id).unwrap()),
                bits(&control.step(id).unwrap())
            );
        }
        let greedy_id = greedy(child.row()).unwrap();
        assert_eq!(
            bits(child.step(greedy_id).unwrap()),
            bits(&control.step(greedy_id).unwrap())
        );
        assert_eq!(child.position(), 8);
    }
    assert_ne!(bits(children[0].row()), bits(children[1].row()));
    assert_eq!(bits(snapshot.row()), checkpoint_bits);
    assert_eq!(ledger.used_bytes(), SEAL + 2 * THROUGH_EIGHT);
    drop(snapshot);
    assert_eq!(ledger.used_bytes(), 2 * THROUGH_EIGHT);
    drop(children);
    assert_eq!(ledger.used_bytes(), 0);
}

#[test]
fn reject_before_copy_and_release_partial_copy_charge() {
    let cfg = config();
    let weights = fixtures::fixture_weights(&cfg);
    let mut source = bind_reduced(&cfg, &weights).unwrap().into_owned();
    let ledger = CpuByteBudget::new(SOURCE + ROW + SEAL + FIRST_STEP - 1);
    let other = CpuByteBudget::new(ledger.limit_bytes());
    let permit = ledger.try_reserve(SOURCE).unwrap();
    let row_permit = ledger.try_reserve(ROW).unwrap();
    for &id in &PREFIX[..4] {
        source.step(id).unwrap();
    }
    let row = source.step(PREFIX[4]).unwrap();
    let quiet = checkpoint_cpu_counters();
    // Neither a mismatched layer type nor a missing layer may enter copying.
    source.frontier.layers.swap(0, 3);
    assert!(matches!(
        source.try_seal(
            &permit,
            &ledger,
            ledger.try_reserve(SEAL).unwrap(),
            &PREFIX,
            &row
        ),
        Err(CpuCheckpointError::InvalidFrontier)
    ));
    source.frontier.layers.swap(0, 3);
    let last = source.frontier.layers.pop().unwrap();
    assert!(matches!(
        source.try_seal(
            &permit,
            &ledger,
            ledger.try_reserve(SEAL).unwrap(),
            &PREFIX,
            &row
        ),
        Err(CpuCheckpointError::InvalidFrontier)
    ));
    source.frontier.layers.push(last);
    for dest in [
        ledger.try_reserve(SEAL - 1).unwrap(),
        other.try_reserve(SEAL).unwrap(),
    ] {
        assert!(matches!(
            source.try_seal(&permit, &ledger, dest, &PREFIX, &row),
            Err(CpuCheckpointError::InvalidReservation)
        ));
    }
    for invalid in [&row[..2], &[f32::NAN, 0.0, 0.0]] {
        let dest = ledger.try_reserve(SEAL).unwrap();
        assert!(matches!(
            source.try_seal(&permit, &ledger, dest, &PREFIX, invalid),
            Err(CpuCheckpointError::InvalidFrontier)
        ));
    }
    let mut invalid_prefix = PREFIX;
    invalid_prefix[4] = 1;
    let dest = ledger.try_reserve(SEAL).unwrap();
    assert!(matches!(
        source.try_seal(&permit, &ledger, dest, &invalid_prefix, &row),
        Err(CpuCheckpointError::InvalidFrontier)
    ));
    assert_eq!(checkpoint_cpu_counters(), quiet);
    assert_eq!(ledger.used_bytes(), SOURCE + ROW);
    assert_eq!(other.used_bytes(), 0);

    let failure = with_checkpoint_copy_hook(
        |n| {
            if n == 2 {
                Err(CpuCheckpointError::Cpu(CpuError::Allocation))
            } else {
                Ok(())
            }
        },
        || {
            source.try_seal(
                &permit,
                &ledger,
                ledger.try_reserve(SEAL).unwrap(),
                &PREFIX,
                &row,
            )
        },
    );
    assert!(matches!(
        failure,
        Err(CpuCheckpointError::Cpu(CpuError::Allocation))
    ));
    let partial = checkpoint_cpu_counters();
    assert_eq!(partial.copy_attempts - quiet.copy_attempts, 1);
    assert_eq!(partial.copy_allocations - quiet.copy_allocations, 3); // layer Vec + two buffers
    assert_eq!(partial.copied_buffers - quiet.copied_buffers, 2);
    assert_eq!(ledger.used_bytes(), SOURCE + ROW);
    assert_eq!(source.position(), 5);
    let snapshot = source
        .try_seal(
            &permit,
            &ledger,
            ledger.try_reserve(SEAL).unwrap(),
            &PREFIX,
            &row,
        )
        .unwrap();
    let quiet = checkpoint_cpu_counters();
    assert!(!snapshot.on_ledger(&other));
    for dest in [
        ledger.try_reserve(RESTORE - 1).unwrap(),
        other.try_reserve(RESTORE).unwrap(),
    ] {
        assert!(matches!(
            snapshot.try_restore(&ledger, dest),
            Err(CpuCheckpointError::InvalidReservation)
        ));
    }
    assert_eq!(checkpoint_cpu_counters(), quiet);
    assert_eq!(ledger.used_bytes(), SOURCE + ROW + SEAL);
    assert_eq!(other.used_bytes(), 0);

    let failure = with_checkpoint_copy_hook(
        |_| Err(CpuCheckpointError::Cpu(CpuError::Allocation)),
        || snapshot.try_restore(&ledger, ledger.try_reserve(RESTORE).unwrap()),
    );
    assert!(matches!(
        failure,
        Err(CpuCheckpointError::Cpu(CpuError::Allocation))
    ));
    assert_eq!(
        checkpoint_cpu_counters().copied_buffers - quiet.copied_buffers,
        1
    );
    assert_eq!(ledger.used_bytes(), SOURCE + ROW + SEAL);

    let mut restored = snapshot
        .try_restore(&ledger, ledger.try_reserve(RESTORE).unwrap())
        .unwrap();
    let before = checkpoint_cpu_counters();
    assert!(matches!(
        restored.step(0),
        Err(CpuCheckpointError::Budget(_))
    ));
    assert_eq!(checkpoint_cpu_counters(), before);
    assert_eq!(ledger.used_bytes(), SOURCE + ROW + SEAL + RESTORE);
    assert_eq!(restored.position(), 5);
    assert_eq!(bits(restored.row()), bits(&row));
    drop(snapshot);
    assert!(matches!(
        restored.step(3),
        Err(CpuCheckpointError::Cpu(CpuError::InvalidToken { .. }))
    ));
    assert_eq!(restored.position(), 5);
    assert_eq!(bits(restored.row()), bits(&row));
    assert_eq!(ledger.used_bytes(), SOURCE + ROW + FIRST_STEP);
    assert!(restored.step(0).is_ok());
    drop(restored);
    assert_eq!(ledger.used_bytes(), SOURCE + ROW);
    drop(source);
    drop(permit);
    drop(row);
    drop(row_permit);
    assert_eq!(ledger.used_bytes(), 0);
}
