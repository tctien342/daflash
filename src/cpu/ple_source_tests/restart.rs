//! Combined reduced-graph fixture: a verified positional source, one cache, fresh process.
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    os::unix::{fs::OpenOptionsExt, process::ExitStatusExt},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    cache::ple_ranges::{Budget, Config, Stats},
    loader::ple_backing::{self, BackingPin, SourcePin, SplitPin},
    manifest::{DType, ShardIndex},
    model::{NATIVE_PLE_NAME, QfnSchema, QfnTokenizer},
    pack::disk_ple::{
        CachedDiskPlePack, DiskPlePack, ManagedPleOwner, ShardPin, ShardSource, ordered_revision,
    },
    request::{ChatEnd, Delta, FinishReason},
    scheduler::CpuByteBudget,
    serving::generate_disk_ple_for_test,
    slots::{SlotEvent, SlotPool},
};

use super::{
    Bits, Fixture, PROMPT, SLOT_EVENT_LIMIT, bits, expected, oracle_rows, row_bytes, row_values,
    slot_job,
};

const CAP: usize = 4_128 + 4 * 18;
const HELPER: &str = "cpu::ple_source_tests::restart::ple_restart_child";
const SPEC_ENV: &str = "DAFLASH_GENERATED_PLE_RESTART_SPEC";
const STARTUP_ENV: &str = "DAFLASH_GENERATED_PLE_STARTUP_ONLY";
const CHILD_OUTPUT_ENV: &str = "DAFLASH_GENERATED_PLE_CHILD_OUTPUT";
// The reduced child runs multiple slot jobs. Leave their event watchdogs
// time to fire and report which publication was missing before killing it.
const CHILD_LIMIT: Duration = Duration::from_secs(360);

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
    child(
        &spec_path,
        true,
        &[
            "isolated restart first commit",
            "managed restart retired p0 canary with live reader",
        ],
    );
    child(
        &spec_path,
        false,
        &[
            "authenticated reduced restart passed",
            "rejected Proof before CPU commit",
            "rejected Budget before CPU commit",
        ],
    );
}

fn child(spec_path: &Path, startup_only: bool, markers: &[&str]) {
    let mode = if startup_only { "startup" } else { "reduced" };
    let output_dir = std::env::var_os(CHILD_OUTPUT_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| spec_path.parent().unwrap().to_path_buf());
    let out_path = output_dir.join(format!("{mode}.stdout"));
    let err_path = output_dir.join(format!("{mode}.stderr"));
    let create_output = |path: &Path| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .unwrap()
    };
    let mut process = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", HELPER, "--nocapture"])
        .env(SPEC_ENV, spec_path)
        .env(STARTUP_ENV, if startup_only { "yes" } else { "no" })
        .stdin(Stdio::null())
        .stdout(create_output(&out_path))
        .stderr(create_output(&err_path))
        .spawn()
        .unwrap();
    let (status, expired) = wait_child(&mut process).unwrap_or_else(|error| {
        panic!(
            "restart child mode={mode} pid={} wait/cleanup failed: {error}; stdout={} stderr={}",
            process.id(),
            out_path.display(),
            err_path.display()
        )
    });
    let stdout = fs::read(&out_path).unwrap();
    let stderr = fs::read(&err_path).unwrap();
    println!(
        "restart child mode={mode} pid={} exit={:?} signal={:?} raw={} expired={expired}",
        process.id(),
        status.code(),
        status.signal(),
        status.into_raw()
    );
    io::stdout().write_all(&stdout).unwrap();
    io::stderr().write_all(&stderr).unwrap();
    assert!(
        !expired && status.success(),
        "restart child mode={mode} failed: {status}"
    );
    for marker in markers {
        assert!(
            stdout
                .windows(marker.len())
                .any(|bytes| bytes == marker.as_bytes()),
            "restart child mode={mode} missing marker: {marker}"
        );
    }
}

fn wait_child(child: &mut Child) -> io::Result<(ExitStatus, bool)> {
    let deadline = Instant::now() + CHILD_LIMIT;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok((status, false));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            match child.kill() {
                Ok(()) => return child.wait().map(|status| (status, true)),
                // An exit can race the signal. Reap and preserve the real
                // status, but expiry still fails this fixture.
                Err(error) => {
                    return match child.try_wait()? {
                        Some(status) => Ok((status, true)),
                        None => Err(error),
                    };
                }
            }
        }
        thread::sleep(remaining.min(Duration::from_millis(10)));
    }
}

fn assert_bind_did_not_read(stats: Stats, budget: &Budget) {
    assert_eq!(
        (
            stats.requested,
            stats.delivered,
            stats.fills_started,
            stats.explicit_fetched
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(budget.snapshot().peak, 0);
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
    let (pack, owner) = managed(pack, budget.clone());
    let mut canary = pack.bind().unwrap().into_owned();
    let a = pack.bind().unwrap().into_owned();
    let b = pack.bind().unwrap().into_owned();
    assert_bind_did_not_read(pack.cache().stats(), &budget);
    assert_eq!(
        bits(canary.step(pack.config().ple.eos_token_id as u32).unwrap()).len(),
        16
    );
    let canary_stats = pack.cache().stats();
    assert_eq!(canary_stats.requested, 16 * 18);
    assert_eq!(canary_stats.delivered, canary_stats.requested);
    assert!(canary_stats.explicit_fetched > canary_stats.delivered);
    assert!((1..=16).contains(&canary_stats.fills_started));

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
    owner.shutdown().unwrap();
    assert_eq!(budget.snapshot().used, 0);
    drop(pack);

    negative(&probe, &probe.corrupt_path, CAP, "Proof");
    negative(&probe, &probe.backing_path, 4_128 + 18 - 1, "Budget");
}

fn managed(pack: DiskPlePack, budget: Budget) -> (Arc<CachedDiskPlePack>, ManagedPleOwner) {
    let (pack, owner) = pack
        .with_managed_cache(
            budget,
            Config {
                max_flights: 8,
                demand_headroom: 0,
            },
        )
        .unwrap();
    (Arc::new(pack), owner)
}

fn startup_first_commit(probe: &Probe) {
    let pins = shards(probe, &probe.backing_path);
    let disk = DiskPlePack::open(&pins, probe.weights.0, reduced_schema).unwrap();
    let snapshots = disk.snapshot_bytes();
    let footer = disk.footer_bytes();
    assert_eq!(snapshots, probe.weights.0);
    assert!(footer > 0 && footer < probe.ple.0);

    let budget = Budget::new(CAP);
    let (pack, owner) = managed(disk, budget.clone());
    let mut canary = pack.bind().unwrap();
    let bound = pack.cache().stats();
    assert_bind_did_not_read(bound, &budget);
    let eos = pack.config().ple.eos_token_id as u32;
    let logits = canary.step(eos).unwrap();
    assert_eq!(logits.len(), 16);
    assert!(super::greedy(&logits).is_some());
    drop(canary);
    let canary = pack.cache().stats();
    assert_eq!(canary.requested, 16 * 18);
    assert_eq!(canary.delivered, canary.requested);
    assert!(canary.fills_started > bound.fills_started);
    assert!(canary.explicit_fetched > bound.explicit_fetched);

    // No failed opens, oracle reads, or other requests occur in this process
    // before the first output. The output limit is one, so no later step reads.
    let first = check_first_served(Arc::clone(&pack), probe.expected.1);
    let requested = first.requested - canary.requested;
    let delivered = first.delivered - canary.delivered;
    let fetched = first.explicit_fetched - canary.explicit_fetched;
    assert_eq!(requested, (PROMPT.len() + 1) as u64 * 16 * 18);
    assert_eq!(delivered, requested);
    let fills = first.fills_started - canary.fills_started;
    assert!(fills > 0 && fetched > 0 && fetched >= delivered);
    let peak = budget.snapshot();
    assert!(peak.peak <= CAP && peak.peak_staging >= 4_128);
    println!(
        "isolated restart first commit snapshots={snapshots} footer={footer} bind_fills={} bind_fetched={} canary_fills={} canary_requested={} canary_delivered={} canary_fetched={} request_fills={fills} request_requested={requested} request_delivered={delivered} request_fetched={fetched} committed=1 output_id={} cap={CAP} peak={}",
        bound.fills_started,
        bound.explicit_fetched,
        canary.fills_started - bound.fills_started,
        canary.requested,
        canary.delivered,
        canary.explicit_fetched - bound.explicit_fetched,
        probe.expected.1,
        peak.peak
    );
    // check_first_served has dropped and joined the slot pool. Deliberately
    // keep this pack and its wake sender alive: disconnection cannot explain
    // the join, and a fresh canary must see true cache retirement.
    owner.shutdown().unwrap();
    assert_eq!(budget.snapshot().used, 0);
    let after_join = pack.cache().stats();
    let mut retired_canary = pack.bind().unwrap();
    let before_bytes = retired_canary.committed_state_bytes();
    assert_eq!(retired_canary.position(), 0);
    let error = retired_canary.step(eos).unwrap_err().to_string();
    assert!(error.ends_with("submit PLE row: Retired"), "{error}");
    assert_eq!(retired_canary.position(), 0);
    assert_eq!(retired_canary.committed_state_bytes(), before_bytes);
    let refused = pack.cache().stats();
    assert_eq!(
        (
            refused.requested,
            refused.fills_started,
            refused.explicit_fetched,
            refused.delivered
        ),
        (
            after_join.requested,
            after_join.fills_started,
            after_join.explicit_fetched,
            after_join.delivered
        )
    );
    assert_eq!(budget.snapshot().used, 0);
    println!("managed restart retired p0 canary with live reader; no new fill, fetch or delivery");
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
    let output_id = usize::try_from(id).unwrap();
    let text = char::from(b"ABC"[output_id]).to_string();
    assert!(matches!(
        rx.recv_timeout(SLOT_EVENT_LIMIT).expect("restart must publish its first delta"),
        SlotEvent::Delta(Delta::Reasoning(actual)) if actual == text
    ));
    let first = pack.cache().stats();
    rx.ack();
    assert!(matches!(
        rx.recv_timeout(SLOT_EVENT_LIMIT)
            .expect("restart must publish its terminal event"),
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
    let (pack, owner) = managed(opened, budget.clone());
    let cpu = pack.bind().unwrap().into_owned();
    assert_bind_did_not_read(pack.cache().stats(), &budget);
    let (out, (position, err)) = slot_job(cpu);
    assert!(out.is_empty());
    assert_eq!(position, 0);
    assert!(err.unwrap_err().contains(reason));
    let stats = pack.cache().stats();
    assert_eq!(stats.requested, 18);
    assert_eq!(stats.delivered, 0);
    if reason == "Budget" {
        assert_eq!((stats.fills_started, stats.explicit_fetched), (0, 0));
        assert_eq!(stats.demand_denied, 1);
        assert_eq!(budget.snapshot().peak, 0);
    } else {
        assert_eq!(stats.fills_started, 1);
        assert!(stats.explicit_fetched >= 4096);
    }
    println!(
        "rejected {reason} before CPU commit; requested={} delivered={} explicit_fetched={}",
        stats.requested, stats.delivered, stats.explicit_fetched
    );
    owner.shutdown().unwrap();
    assert_eq!(budget.snapshot().used, 0);
    drop(pack);
}
