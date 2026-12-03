//! Lease-only replay and matched, single-token layer-0 FFN timings.

use super::{
    q5_plane::{FfnDevice, FfnExpert},
    residency::{Miss, Residency, Route, cpu_layer0},
    support::{EXPERTS, GATE_WIDTH, Layer0Pack, Trace, digest, env_path, env_uuids},
};
use daflash::{assets, loader::VerifiedShard};
use std::{hint::black_box, time::Instant};

const TOKENS: usize = 12;
const TOP_K: usize = 10;
const REPEATS: usize = 5;

// Ordered sums may nearly cancel. Tiny CPU expf vs rounded CUDA exp
// differences can dominate relative error there, so declare an abs+rel gate.
const ABS: f64 = 1e-7;
const REL: f64 = 1e-5;

fn match_cpu(actual: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(actual.len(), GATE_WIDTH);
    assert_eq!(reference.len(), GATE_WIDTH);
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (i, (&value, &expected)) in actual.iter().zip(reference).enumerate() {
        let (value, expected) = (f64::from(value), f64::from(expected));
        let error = (value - expected).abs();
        assert!(
            value.is_finite() && expected.is_finite() && error <= ABS + REL * expected.abs(),
            "output row {i}: actual={value:e} reference={expected:e} abs_error={error:e}"
        );
        max_abs = max_abs.max(error);
        if expected != 0.0 {
            max_rel = max_rel.max(error / expected.abs());
        }
    }
    (max_abs, max_rel)
}

struct Token<'a> {
    input: Vec<f32>,
    routed: Vec<Route<'a>>,
}

fn tokens<'a>(trace: &Trace, pack: &'a Layer0Pack) -> Vec<Token<'a>> {
    let inputs = trace.occurrences("hc_ffn_mixed-0", GATE_WIDTH);
    let pairs = trace.occurrences("ffn_router_topk-0", 2 * TOP_K);
    assert_eq!(inputs.len(), TOKENS);
    assert_eq!(pairs.len(), TOKENS);
    inputs
        .into_iter()
        .zip(pairs)
        .map(|(input, pairs)| {
            let mut seen = [false; EXPERTS];
            let routed = pairs
                .chunks_exact(2)
                .map(|p| {
                    assert!(p[0].fract() == 0.0 && p[0] >= 0.0 && p[0] < EXPERTS as f32);
                    let id = p[0] as usize;
                    assert!(!std::mem::replace(&mut seen[id], true), "duplicate id {id}");
                    assert!(p[1].is_finite() && p[1] > 0.0);
                    Route {
                        id,
                        weight: p[1],
                        expert: pack.routed(id),
                    }
                })
                .collect();
            Token { input, routed }
        })
        .collect()
}

fn open_cards() -> [FfnDevice; 2] {
    let image = env_path("DAFLASH_Q5_CUBIN");
    env_uuids().map(|uuid| FfnDevice::open(&image, uuid).unwrap())
}

fn replay(pack: &Layer0Pack, tokens: &[Token<'_>]) {
    let miss = Miss::env().unwrap();
    let mut cache = Residency::new(open_cards().map(Some), None, miss);
    let mut requests = [0; 2];
    let mut seen = [false; EXPERTS];
    let mut unique = [0; 2];
    for (position, token) in tokens.iter().enumerate() {
        for rank in &token.routed {
            let card = rank.id % 2;
            requests[card] += 1;
            if !std::mem::replace(&mut seen[rank.id], true) {
                unique[card] += 1;
            }
        }
        let reference =
            cpu_layer0(&token.input, &token.routed, pack.shared(), pack.router()).unwrap();
        let actual = cache
            .run(&token.input, &token.routed, pack.shared(), pack.router())
            .unwrap();
        let (abs, rel) = match_cpu(&actual, &reference);
        println!(
            "combined position={position} max_abs={abs:e} max_rel={rel:e} gpu_sha256={} cpu_sha256={}",
            digest(&actual),
            digest(&reference)
        );
    }
    let bytes = |expert: FfnExpert<'_>| expert.gate.len() + expert.up.len() + expert.down.len();
    let routed_bytes = bytes(pack.routed(0));
    for (card, stats) in cache.stats().into_iter().enumerate() {
        let mem = stats.memory.unwrap();
        println!(
            "replay card={card} requests={} hits={} misses={} cold_gpu={} hit_rate={:.6} evictions={} gpu_errors={} unavailable={} weight_upload_bytes={} initial_free={} budget={} live={} peak={} min_free={}",
            stats.requests,
            stats.hits,
            stats.misses,
            stats.cold_gpu,
            stats.hits as f64 / stats.requests as f64,
            stats.evictions,
            stats.gpu_errors,
            stats.unavailable,
            mem.weight_upload_bytes,
            mem.initial_free,
            mem.budget,
            mem.live,
            mem.peak,
            mem.min_free,
        );
        assert_eq!(stats.requests, requests[card]);
        assert_eq!(stats.hits + stats.misses, stats.requests);
        // This twelve-token trace fits both cards; every repeated expert must hit.
        assert!(
            stats.hits > 0,
            "card {card} had no numerically checked resident hits"
        );
        assert_eq!(stats.misses, unique[card]);
        assert_eq!(
            stats.cold_gpu,
            if miss == Miss::Cpu { 0 } else { stats.misses },
            "only DAFLASH_EXPERT_MISS=device computes a miss on the card"
        );
        assert_eq!(
            (stats.evictions, stats.gpu_errors, stats.unavailable),
            (0, 0, 0)
        );
        assert_eq!(
            mem.weight_upload_bytes,
            (routed_bytes * unique[card]) as u64
        );
        assert!(mem.live <= mem.peak && mem.peak <= mem.budget);
        assert!(mem.initial_free.saturating_sub(mem.min_free) <= mem.budget);
    }
    cache.close().unwrap();
}

// Each card has room for one routed expert here. A, B, A must CPU-fallback
// three times; the following A must be a real GPU hit on the reloaded bytes.
fn pressure(pack: &Layer0Pack, tokens: &[Token<'_>]) {
    let cap = FfnDevice::routed_bytes();
    let miss = Miss::env().unwrap();
    let mut cache = Residency::new(open_cards().map(Some), Some(cap), miss);
    for card in 0..2 {
        let mut ranks = tokens
            .iter()
            .flat_map(|token| &token.routed)
            .filter(|rank| rank.id % 2 == card);
        let a = ranks.next().unwrap();
        let b = ranks.find(|rank| rank.id != a.id).unwrap();
        for rank in [a, b, a, a] {
            let one = std::slice::from_ref(rank);
            let input = &tokens[0].input;
            let expected = cpu_layer0(input, one, pack.shared(), pack.router()).unwrap();
            let actual = cache.run(input, one, pack.shared(), pack.router()).unwrap();
            match_cpu(&actual, &expected);
        }
    }
    for (card, stats) in cache.stats().into_iter().enumerate() {
        let mem = stats.memory.unwrap();
        assert_eq!(
            (stats.requests, stats.hits, stats.misses, stats.evictions),
            (4, 1, 3, 2)
        );
        assert_eq!((stats.gpu_errors, stats.unavailable), (0, 0));
        assert_eq!(stats.cold_gpu, if miss == Miss::Cpu { 0 } else { 3 });
        assert_eq!(mem.peak, cap);
        println!(
            "pressure card={card} route=ABAA misses=3 hits=1 evictions=2 cap={cap} peak={} cold_gpu={}",
            mem.peak, stats.cold_gpu
        );
    }
    cache.close().unwrap();
}

fn timed(run: impl FnOnce() -> Result<Vec<f32>, String>, reference: &[f32]) -> u128 {
    let start = Instant::now();
    let actual = black_box(run().unwrap());
    let elapsed = start.elapsed().as_nanos();
    match_cpu(&actual, reference);
    elapsed
}

fn timings(pack: &Layer0Pack, token: &Token<'_>) {
    let mut cards = open_cards();
    let x = &token.input;
    let resident: Vec<_> = token
        .routed
        .iter()
        .map(|rank| (rank.id, rank.weight))
        .collect();
    let staged: Vec<_> = token
        .routed
        .iter()
        .map(|rank| (rank.weight, pack.routed(rank.id)))
        .collect();
    let packed_bytes = |p: &FfnExpert<'_>| p.gate.len() + p.up.len() + p.down.len();
    let cold_bytes = (staged.iter().map(|(_, p)| packed_bytes(p)).sum::<usize>()
        + packed_bytes(&pack.shared())
        + pack.router().len()) as u64;
    let cpu = || cpu_layer0(x, &token.routed, pack.shared(), pack.router());
    // Untimed CPU reference and one warm-up per GPU mode. Timing starts after
    // the pack is verified and contexts, scratch and all hot weights are ready.
    let reference = cpu().unwrap();
    for device in &mut cards {
        for rank in &token.routed {
            device.admit(rank.id, pack.routed(rank.id)).unwrap();
        }
        device.admit_shared(pack.shared(), pack.router()).unwrap();
        let _ = timed(
            || device.run_cold(x, &staged, pack.shared(), pack.router()),
            &reference,
        );
        let _ = timed(|| device.run_hot(x, &resident), &reference);
    }
    let mut cpu_samples = Vec::new();
    let mut hot_samples = [Vec::new(), Vec::new()];
    let mut cold_samples = [Vec::new(), Vec::new()];
    for repeat in 0..REPEATS {
        cpu_samples.push(timed(cpu, &reference));
        // Alternate GPU order and staged vs resident order across paired rounds.
        for card in [repeat % 2, 1 - repeat % 2] {
            let device = &mut cards[card];
            for hot in [repeat % 2 == 0, repeat % 2 != 0] {
                let before = device.memory().weight_upload_bytes;
                let ns = if hot {
                    timed(|| device.run_hot(x, &resident), &reference)
                } else {
                    timed(
                        || device.run_cold(x, &staged, pack.shared(), pack.router()),
                        &reference,
                    )
                };
                let uploaded = device.memory().weight_upload_bytes - before;
                assert_eq!(uploaded, if hot { 0 } else { cold_bytes });
                println!(
                    "timing card={card} mode={} repeat={repeat} ns={ns} weight_upload_bytes={uploaded}",
                    if hot { "resident" } else { "restaged" }
                );
                if hot {
                    hot_samples[card].push(ns);
                } else {
                    cold_samples[card].push(ns);
                }
            }
        }
    }
    summarize("cpu", &cpu_samples);
    for (card, (hot, cold)) in hot_samples.iter().zip(&cold_samples).enumerate() {
        summarize(&format!("gpu{card}-resident"), hot);
        summarize(&format!("gpu{card}-restaged"), cold);
    }
    for card in cards {
        card.close().unwrap();
    }
}

fn summarize(mode: &str, samples: &[u128]) {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    println!(
        "median mode={mode} n={} ns={} raw_ns={samples:?}",
        sorted.len(),
        sorted[sorted.len() / 2]
    );
}

#[test]
#[ignore = "requires the lease-held SM120 pair, original shard 2 and twelve layer-0 FFN input/route captures"]
fn qfn_layer0_residency_sm120() {
    let trace = Trace::read(&env_path("DAFLASH_RESIDENCY_TRACE"));
    let path = env_path("DAFLASH_Q5_SHARD");
    let pin = &assets::SHARDS[1];
    assert_eq!(
        path.file_name().and_then(|name| name.to_str()),
        Some(pin.filename)
    );
    let shard = VerifiedShard::open(&path, pin.size, pin.sha256).unwrap();
    let pack = Layer0Pack::new(&shard);
    let tokens = tokens(&trace, &pack);
    replay(&pack, &tokens);
    pressure(&pack, &tokens);
    timings(&pack, &tokens[0]);
}
