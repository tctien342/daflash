//! Combined reduced-graph fixture: a verified positional source, one cache, fresh process.
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Barrier,
        mpsc::{self, TrySendError},
    },
    thread,
};

use serde::{Deserialize, Serialize};

use crate::{
    cache::ple_ranges::{Budget, Config},
    loader::ple_backing::{self, BackingPin, SourcePin, SplitPin},
    manifest::{DType, ShardIndex},
    model::{NATIVE_PLE_NAME, QfnSchema, QfnTokenizer},
    pack::disk_ple::{CachedDiskPlePack, DiskPlePack, ShardPin, ShardSource, ordered_revision},
    request::{ChatEnd, Delta, FinishReason},
    scheduler::CpuByteBudget,
    serving::generate_disk_ple_for_test,
    slots::{SlotEvent, SlotPool},
};

use super::{Bits, Fixture, PROMPT, bits, expected, oracle_rows, row_bytes, row_values, slot_job};

const CAP: usize = 4_128 + 4 * 18;
const HELPER: &str = "cpu::ple_source_tests::restart::ple_restart_child";
const SPEC_ENV: &str = "DAFLASH_GENERATED_PLE_RESTART_SPEC";
const STARTUP_ENV: &str = "DAFLASH_GENERATED_PLE_STARTUP_ONLY";

#[derive(Serialize, Deserialize)]
struct Probe {
    weights_path: PathBuf,
    backing_path: PathBuf,
    corrupt_path: PathBuf,
    weights: (u64, [u8; 32]),
    ple: (u64, [u8; 32]),
    footer: (u64, [u8; 32]),
    expected: (Vec<Bits>, u32),
}

#[test]
fn ple_restart_authenticated_reduced_graph_commits() {
    let f = Fixture::new();
    let reference = expected(&f.open_weights(), &f.open_ple_oracle(), &f);
    let weights_path = f.weights_path();
    let backing_path = weights_path.with_file_name("packed.backing");
    let spec_path = weights_path.with_file_name("trusted-probe.json");
    let source_pin = SourcePin {
        revision: ordered_revision([f.weights, f.ple].into_iter()),
        shard_sha256: f.ple.1,
        shard_len: f.ple.0,
        topology: SplitPin::Split {
            ordinal: 1,
            count: 2,
            total_tensors: f.total_tensors,
        },
    };
    let pin = ple_backing::import(&f.ple_path(), &backing_path, source_pin, 4096).unwrap();
    // Create a distinct generated negative input. Keep the good backing and
    // the external footer pin unchanged, but damage the first prompt row.
    let corrupt_path = backing_path.with_file_name("bad-proof.backing");
    let mut corrupt = fs::read(&backing_path).unwrap();
    let first = oracle_rows(PROMPT)[0];
    corrupt[f.ple_info().range.start + first * 18] ^= 1;
    fs::write(&corrupt_path, corrupt).unwrap();
    let probe = Probe {
        weights_path,
        backing_path,
        corrupt_path,
        weights: f.weights,
        ple: f.ple,
        footer: (pin.shard_len, pin.footer_sha256),
        expected: reference,
    };
    // The pin and oracle are passed outside the backing. Remove only the generated
    // import input after closing the full snapshot oracle, before starting the child.
    fs::write(&spec_path, serde_json::to_vec(&probe).unwrap()).unwrap();
    fs::remove_file(f.ple_path()).unwrap();
    child(&spec_path, true, "isolated restart first commit");
    child(&spec_path, false, "authenticated reduced restart passed");
}

fn child(spec_path: &Path, startup_only: bool, marker: &str) {
    let result = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", HELPER, "--nocapture"])
        .env(SPEC_ENV, spec_path)
        .env(STARTUP_ENV, if startup_only { "yes" } else { "no" })
        .output()
        .unwrap();
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert!(
        result.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(stdout.contains(marker), "{stdout}");
    print!("{stdout}");
}

fn reduced_schema(indexes: &[&ShardIndex]) -> Result<QfnSchema, String> {
    let [weights, ple] = indexes else {
        return Err("expected two reduced shards".into());
    };
    if weights.tensors.iter().any(|t| t.dtype != DType::F32) {
        return Err("unexpected reduced weight dtype".into());
    }
    let [native] = ple.tensors.as_slice() else {
        return Err("expected PLE-only split".into());
    };
    let config = super::fixture::config();
    if native.name != NATIVE_PLE_NAME
        || native.dtype != DType::IQ4NL
        || native.shape
            != [
                config.ple.head_width,
                config.ple.head_vocab_sizes.iter().sum(),
            ]
    {
        return Err("unexpected reduced PLE geometry".into());
    }
    Ok(QfnSchema {
        config,
        native_ple_shard: 1,
        native_ple: native.clone(),
    })
}

fn shards<'a>(probe: &'a Probe, path: &'a Path) -> [ShardPin<'a>; 2] {
    [
        ShardPin {
            length: probe.weights.0,
            sha256: probe.weights.1,
            source: ShardSource::Snapshot(&probe.weights_path),
        },
        ShardPin {
            length: probe.ple.0,
            sha256: probe.ple.1,
            source: ShardSource::Ple {
                path,
                pin: BackingPin {
                    shard_len: probe.footer.0,
                    footer_sha256: probe.footer.1,
                },
            },
        },
    ]
}

#[test]
#[ignore = "invoked by the authenticated reduced restart fixture with generated inputs"]
fn ple_restart_child() {
    let path: PathBuf = std::env::var_os(SPEC_ENV)
        .expect("generated restart probe")
        .into();
    let probe: Probe = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    if std::env::var(STARTUP_ENV).as_deref() == Ok("yes") {
        return startup_first_commit(&probe);
    }
    let budget = Budget::new(CAP);
    let snapshot_limit = probe.weights.0;
    let expected_table_bytes = super::fixture::config()
        .ple
        .head_vocab_sizes
        .iter()
        .sum::<u64>()
        * 18;
    assert!((CAP as u64) < expected_table_bytes && snapshot_limit < probe.ple.0 + snapshot_limit);
    let pins = shards(&probe, &probe.backing_path);
    let fail = |pins, limit| {
        DiskPlePack::open(pins, limit, reduced_schema)
            .err()
            .expect("reject invalid generation")
    };
    assert!(fail(&pins[..], snapshot_limit - 1).contains("non-PLE snapshots"));
    let mut swapped = shards(&probe, &probe.backing_path);
    swapped.swap(0, 1);
    assert!(fail(&swapped[..], snapshot_limit).contains("ordered generation"));
    let mut foreign = shards(&probe, &probe.backing_path);
    foreign[0].sha256[0] ^= 1;
    assert!(fail(&foreign[..], snapshot_limit).contains("ordered generation"));
    let missing = probe.backing_path.with_file_name("no-such-backing");
    assert!(fail(&shards(&probe, &missing)[..], snapshot_limit).contains("reopen authenticated"));
    let pack = DiskPlePack::open(&pins, snapshot_limit, reduced_schema).unwrap();
    assert!(pack.footer_bytes() > 0 && pack.footer_bytes() < expected_table_bytes);
    let (pack, dispatch) = dispatch(pack, budget.clone());
    let before = budget.snapshot();
    let mut canary = pack.bind().unwrap().into_owned();
    let a = pack.bind().unwrap().into_owned();
    let b = pack.bind().unwrap().into_owned();
    assert_eq!(before.used, 0);
    assert_eq!(pack.cache().stats().requested, 0);
    assert_eq!(pack.cache().stats().explicit_fetched, 0);
    assert_eq!(
        budget.snapshot().peak,
        0,
        "binding must not read or stage PLE"
    );
    assert_eq!(
        bits(canary.step(pack.config().ple.eos_token_id as u32).unwrap()).len(),
        16
    );
    let canary_stats = pack.cache().stats();
    assert_eq!(canary_stats.requested, 16 * 18);
    assert_eq!(canary_stats.delivered, canary_stats.requested);
    assert!(canary_stats.explicit_fetched > canary_stats.delivered);
    assert!(canary_stats.fills_started <= 16);

    let start = Arc::new(Barrier::new(2));
    let runs = thread::scope(|s| {
        let first = s.spawn(|| {
            start.wait();
            slot_job(a)
        });
        let second = s.spawn(|| {
            start.wait();
            slot_job(b)
        });
        [first.join().unwrap(), second.join().unwrap()]
    });
    for (out, (position, logit_bits)) in runs {
        assert_eq!(out, [probe.expected.1]);
        assert_eq!(position, PROMPT.len() as u64 + 1);
        assert_eq!(logit_bits.unwrap(), probe.expected.0);
    }
    let cross_slot = pack.cache().stats();
    assert_eq!(
        cross_slot.delivered - canary_stats.delivered,
        2 * (PROMPT.len() + 1) as u64 * 16 * 18
    );
    assert!(cross_slot.evictions > 0 && cross_slot.demand_denied == 0);
    // Prove a repeat hits even if concurrent requests happen to run serially.
    let first = oracle_rows(PROMPT)[0];
    for _ in 0..2 {
        pack.with_row(first, &mut |_| Ok(())).unwrap();
    }
    assert!(pack.cache().stats().hits > cross_slot.hits);
    check_serving_and_rows(Arc::clone(&pack), &probe);
    let peak = budget.snapshot();
    assert!(
        peak.peak > 4_128 && peak.peak <= CAP && peak.peak_staging >= 4_128,
        "{peak:?}"
    );
    let last = pack.cache().stats();
    println!(
        "authenticated reduced restart passed cap={} peak={} staging_peak={} table={} requested={} delivered={} explicit_fetched={} hits={} joins={} evictions={}",
        CAP,
        peak.peak,
        peak.peak_staging,
        expected_table_bytes,
        last.requested,
        last.delivered,
        last.explicit_fetched,
        last.hits,
        last.joins,
        last.evictions
    );
    drop(canary);
    drop(pack);
    dispatch.join().unwrap();
    assert_eq!(budget.snapshot().used, 0);

    negative(&probe, &probe.corrupt_path, CAP, "Proof");
    negative(&probe, &probe.backing_path, 4_128 + 18 - 1, "Budget");
}

fn dispatch(pack: DiskPlePack, budget: Budget) -> (Arc<CachedDiskPlePack>, thread::JoinHandle<()>) {
    let (notify, work) = mpsc::sync_channel(1);
    let pack = pack.with_cache(
        budget,
        Config {
            max_flights: 8,
            demand_headroom: 0,
        },
        move || match notify.try_send(()) {
            Ok(()) | Err(TrySendError::Full(())) => Ok(()),
            Err(TrySendError::Disconnected(())) => Err("fixture dispatcher stopped".into()),
        },
    );
    let cache = pack.cache().clone();
    let dispatch = thread::spawn(move || {
        while work.recv().is_ok() {
            while let Some(fill) = cache.next_fill() {
                fill.run();
            }
        }
    });
    (Arc::new(pack), dispatch)
}

fn startup_first_commit(probe: &Probe) {
    let pins = shards(probe, &probe.backing_path);
    let disk = DiskPlePack::open(&pins, probe.weights.0, reduced_schema).unwrap();
    let snapshots = disk.snapshot_bytes();
    let footer = disk.footer_bytes();
    assert_eq!(snapshots, probe.weights.0);
    assert!(footer > 0 && footer < probe.ple.0);

    let budget = Budget::new(CAP);
    let (pack, worker) = dispatch(disk, budget.clone());
    let mut canary = pack.bind().unwrap();
    let bound = pack.cache().stats();
    assert_eq!((bound.requested, bound.explicit_fetched), (0, 0));
    assert_eq!(budget.snapshot().peak, 0);
    let logits = canary.step(pack.config().ple.eos_token_id as u32).unwrap();
    assert_eq!(logits.len(), 16);
    assert!(super::greedy(&logits).is_some());
    drop(canary);
    let canary = pack.cache().stats();
    assert_eq!(canary.requested, 16 * 18);
    assert_eq!(canary.delivered, canary.requested);
    assert!(canary.explicit_fetched > 0);

    // No failed opens, oracle reads, or other requests occur in this process
    // before the first output. The output limit is one, so no later step reads.
    let first = check_first_served(Arc::clone(&pack), probe.expected.1);
    let requested = first.requested - canary.requested;
    let delivered = first.delivered - canary.delivered;
    let fetched = first.explicit_fetched - canary.explicit_fetched;
    assert_eq!(requested, (PROMPT.len() + 1) as u64 * 16 * 18);
    assert_eq!(delivered, requested);
    assert!(fetched >= delivered);
    let peak = budget.snapshot();
    assert!(peak.peak <= CAP && peak.peak_staging >= 4_128);
    println!(
        "isolated restart first commit snapshots={snapshots} footer={footer} bind_fetched={} canary_requested={} canary_delivered={} canary_fetched={} request_requested={requested} request_delivered={delivered} request_fetched={fetched} committed=1 output_id={} cap={CAP} peak={}",
        bound.explicit_fetched,
        canary.requested,
        canary.delivered,
        canary.explicit_fetched,
        probe.expected.1,
        peak.peak
    );
    drop(pack);
    worker.join().unwrap();
    assert_eq!(budget.snapshot().used, 0);
}

fn check_first_served(pack: Arc<CachedDiskPlePack>, id: u32) -> crate::cache::ple_ranges::Stats {
    // Use the actual serving prefill/materialize/publication loop for the
    // first visible token. Rendering is intentionally replaced by explicit IDs.
    let slots = SlotPool::new(1, 2);
    let state_budget = CpuByteBudget::new(8 << 20);
    let mut rx = slots
        .try_submit({
            let pack = Arc::clone(&pack);
            let state_budget = state_budget.clone();
            move |slot| {
                generate_disk_ple_for_test(
                    pack,
                    &state_budget,
                    &QfnTokenizer::for_reduced_cpu(*b"ABC"),
                    PROMPT.to_vec(),
                    slot,
                )
                .unwrap_or_else(ChatEnd::Failed)
            }
        })
        .unwrap();
    let timeout = std::time::Duration::from_secs(15);
    let output_id = usize::try_from(id).unwrap();
    let text = char::from(b"ABC"[output_id]).to_string();
    assert!(matches!(rx.recv_timeout(timeout).unwrap(),
        SlotEvent::Delta(Delta::Reasoning(actual)) if actual == text));
    let first = pack.cache().stats();
    rx.ack();
    assert!(matches!(
        rx.recv_timeout(timeout).unwrap(),
        SlotEvent::End(ChatEnd::Finished {
            reason: FinishReason::Length,
            completion_tokens: 1
        })
    ));
    rx.ack();
    drop(rx);
    drop(slots);
    assert_eq!(state_budget.used_bytes(), 0);
    first
}

fn check_serving_and_rows(pack: Arc<CachedDiskPlePack>, probe: &Probe) {
    check_first_served(Arc::clone(&pack), probe.expected.1);
    let demand = oracle_rows(PROMPT.into_iter().chain([probe.expected.1]));
    for row in demand {
        pack.with_row(row, &mut |bytes| {
            assert_eq!(bytes, row_bytes(row));
            let mut decoded = [0.; 32];
            crate::kernels::decode_row(DType::IQ4NL, bytes, &mut decoded).unwrap();
            assert_eq!(decoded.map(f32::to_bits), row_values(row).map(f32::to_bits));
            Ok(())
        })
        .unwrap();
    }
}

fn negative(probe: &Probe, path: &Path, cap: usize, reason: &str) {
    let pins = shards(probe, path);
    let opened = DiskPlePack::open(&pins, probe.weights.0, reduced_schema).unwrap();
    let budget = Budget::new(cap);
    let (pack, worker) = dispatch(opened, budget.clone());
    let cpu = pack.bind().unwrap().into_owned();
    let (out, (position, err)) = slot_job(cpu);
    assert!(out.is_empty());
    assert_eq!(position, 0);
    assert!(err.unwrap_err().contains(reason));
    let stats = pack.cache().stats();
    assert_eq!(stats.requested, 18);
    assert_eq!(stats.delivered, 0);
    if reason == "Budget" {
        assert_eq!(stats.explicit_fetched, 0);
        assert_eq!(stats.demand_denied, 1);
        assert_eq!(budget.snapshot().peak, 0);
    } else {
        assert!(stats.explicit_fetched >= 4096);
    }
    println!(
        "rejected {reason} before CPU commit; requested={} delivered={} explicit_fetched={}",
        stats.requested, stats.delivered, stats.explicit_fetched
    );
    drop(pack);
    worker.join().unwrap();
    assert_eq!(budget.snapshot().used, 0);
}
