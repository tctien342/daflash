//! Synchronous fallback at the CPU-model ragged wave boundary.
use crate::cpu::{CpuError, QfnCpu};

pub(super) struct CpuStepRow<'row, 'pack> {
    pub cpu: &'row mut QfnCpu<'pack>,
    pub expected_position: u64,
    pub token: u32,
    pub keep_logits: bool,
}

pub(super) enum CpuRowOutcome {
    Committed {
        position_after: u64,
        logits: Option<Vec<f32>>,
    },
    Failed(CpuError),
    Poisoned,
}

pub(super) struct BatchReject;

/// All loans are distinct, as enforced by Rust. Reject stale positions before
/// any graph is touched; the dispatcher stops a failed slot's causal suffix.
/// Spawn from the dispatcher, not from a worker of the shared CPU pool.
pub(super) fn step_rows(
    rows: &mut [CpuStepRow<'_, '_>],
) -> Result<Vec<CpuRowOutcome>, BatchReject> {
    if rows
        .iter()
        .any(|row| row.cpu.position() != row.expected_position)
    {
        return Err(BatchReject);
    }
    if let [row] = rows {
        return Ok(vec![
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(row)))
                .unwrap_or(CpuRowOutcome::Poisoned),
        ]);
    }
    Ok(std::thread::scope(|scope| {
        let handles: Vec<_> = rows
            .iter_mut()
            .map(|row| {
                // A rejected spawn never ran the operation. Treat that slot as
                // non-reusable as an execution result, not as a committed row.
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || one(row))
                    .ok()
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .and_then(|join| join.join().ok())
                    .unwrap_or(CpuRowOutcome::Poisoned)
            })
            .collect()
    }))
}

fn one(row: &mut CpuStepRow<'_, '_>) -> CpuRowOutcome {
    match row.cpu.step(row.token) {
        Ok(logits) => CpuRowOutcome::Committed {
            position_after: row.cpu.position(),
            logits: row.keep_logits.then_some(logits),
        },
        Err(error) => CpuRowOutcome::Failed(error),
    }
}
