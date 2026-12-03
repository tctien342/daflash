//! Eval-only residual CPU attribution. The single graph coordinator owns the
//! counters; process CPU time includes work on its shared worker pools.
use std::{cell::RefCell, time::Instant};

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum Op {
    Embedding,
    Ple,
    HcAttention,
    HcFfn,
    HcScatter,
    HeadMix,
    HeadProjection,
    Router,
    ExpertMiss,
    HostCombine,
    CudaExpert,
    CudaQsa,
    CudaGdn,
    CpuQsa,
    CpuGdn,
    Commit,
    CpuRoutedExperts,
    CpuSharedExpert,
    CudaHc,
}

const NAMES: [&str; 19] = [
    "embedding",
    "ple",
    "hc_attn_and_norms",
    "hc_ffn_and_norms",
    "hc_scatter",
    "head_hc_and_norms",
    "head_projection",
    "expert_router",
    "expert_misses",
    "expert_host_combine",
    "cuda_experts",
    "cuda_qsa",
    "cuda_gdn",
    "cpu_qsa",
    "cpu_gdn",
    "commit",
    "cpu_routed_experts",
    "cpu_shared_expert",
    "cuda_hc",
];

#[derive(Clone, Copy, Default)]
struct Count {
    calls: u64,
    wall_ns: u128,
    process_cpu_ns: u128,
}

thread_local! {
    static PROFILE: RefCell<Option<[Count; NAMES.len()]>> = const { RefCell::new(None) };
}

pub(super) fn enable() {
    PROFILE.with(|c| *c.borrow_mut() = Some([Count::default(); NAMES.len()]));
}

pub(super) fn emit() {
    PROFILE.with(|c| {
        if let Some(counts) = c.borrow_mut().take() {
            for (op, count) in NAMES.into_iter().zip(counts) {
                println!(
                    "hybrid_profile op={op} calls={} wall_ns={} process_cpu_ns={}",
                    count.calls, count.wall_ns, count.process_cpu_ns
                );
            }
        }
    });
}

/// Runs one disjoint phase, or invokes the closure directly if profiling is off.
pub(super) fn measure<T>(op: Op, f: impl FnOnce() -> T) -> T {
    if !PROFILE.with(|c| c.borrow().is_some()) {
        return f();
    }
    let wall = Instant::now();
    let cpu = process_cpu_ns();
    let value = f();
    let cpu = process_cpu_ns().saturating_sub(cpu);
    let wall = wall.elapsed().as_nanos();
    PROFILE.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            let count = &mut c[op as usize];
            count.calls += 1;
            count.wall_ns += wall;
            count.process_cpu_ns += cpu;
        }
    });
    value
}

fn process_cpu_ns() -> u128 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: one initialized timespec, cast-free, process-local POSIX clock.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) };
    assert_eq!(status, 0, "cannot sample process CPU clock");
    time.tv_sec as u128 * 1_000_000_000 + time.tv_nsec as u128
}
