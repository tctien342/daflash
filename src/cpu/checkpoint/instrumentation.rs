//! Test-only witnesses on the actual step and destination-copy paths.
use std::cell::{Cell, RefCell};

use super::CpuCheckpointError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuCheckpointCounters {
    pub(crate) step_attempts: usize,
    pub(crate) step_prepares: usize,
    pub(crate) step_commits: usize,
    pub(crate) copy_attempts: usize,
    pub(crate) copy_allocations: usize,
    pub(crate) copied_buffers: usize,
}

type Hook = dyn FnMut(usize) -> Result<(), CpuCheckpointError>;

thread_local! {
    static COUNTERS: Cell<CpuCheckpointCounters> = const { Cell::new(CpuCheckpointCounters {
        step_attempts: 0,
        step_prepares: 0,
        step_commits: 0,
        copy_attempts: 0,
        copy_allocations: 0,
        copied_buffers: 0,
    }) };
    static COPY_HOOK: RefCell<Option<Box<Hook>>> = const { RefCell::new(None) };
}

pub(crate) fn checkpoint_cpu_counters() -> CpuCheckpointCounters {
    COUNTERS.get()
}

pub(crate) fn with_checkpoint_copy_hook<T>(
    hook: impl FnMut(usize) -> Result<(), CpuCheckpointError> + 'static,
    run: impl FnOnce() -> T,
) -> T {
    struct Reset(Option<Box<Hook>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            COPY_HOOK.replace(self.0.take());
        }
    }
    let _reset = Reset(COPY_HOOK.replace(Some(Box::new(hook))));
    run()
}

fn count(update: impl FnOnce(&mut CpuCheckpointCounters)) {
    let mut counters = COUNTERS.get();
    update(&mut counters);
    COUNTERS.set(counters);
}

pub(in crate::cpu) fn step_attempt() {
    count(|c| c.step_attempts += 1);
}

pub(in crate::cpu) fn step_prepare() {
    count(|c| c.step_prepares += 1);
}

pub(in crate::cpu) fn step_commit() {
    count(|c| c.step_commits += 1);
}

pub(super) fn copy_attempt() {
    count(|c| c.copy_attempts += 1);
}

pub(super) fn copy_allocation() {
    count(|c| c.copy_allocations += 1);
}

pub(super) fn after_buffer(copied: usize) -> Result<(), CpuCheckpointError> {
    count(|c| c.copied_buffers += 1);
    COPY_HOOK.with_borrow_mut(|hook| match hook {
        Some(hook) => hook(copied),
        None => Ok(()),
    })
}
