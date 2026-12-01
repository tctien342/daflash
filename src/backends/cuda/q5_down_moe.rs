// Layer 0's whole MoE feed-forward over one traced operand, on each approved
// card independently: the routed IQ3_XXS gate/up and Q5_0 down, the gated
// Q6_K/Q8_0 shared expert and the F32 shared router.

/// The routed experts the trace selected, in its own rank order.
const TOP_K: usize = 10;

/// The raw up projection is not in the capture (its `ffn_expert_up` is already
/// after SiLU), so it is dotted on the CPU, and each device's own activated rows
/// are dotted against the stored down plane to separate the codec error from
/// the activation's.
#[test]
#[ignore = "requires a lease-held SM120 pair, the original shard 2 and the G1 layer-0 MoE trace"]
fn qfn_layer0_moe_ffn_sm120() {
    let shard_path = env_path("DAFLASH_Q5_SHARD");
    let cubin_path = env_path("DAFLASH_Q5_CUBIN");
    let trace = Trace::read(&env_path("DAFLASH_MOE_TRACE"));
    let [gpu0, gpu1] = env_uuids();

    // The operand and the routed choices the capture recorded for layer 0.
    let x = trace.values("hc_ffn_mixed-0", GATE_WIDTH);
    let pairs = trace.values("ffn_router_topk-0", 2 * TOP_K);
    let route: Vec<(f32, usize)> = pairs
        .chunks_exact(2)
        .map(|pair| {
            let (expert, weight) = (pair[0], pair[1]);
            assert!(
                expert.fract() == 0.0 && expert >= 0.0 && expert < EXPERTS as f32,
                "router id {expert} is not one of {EXPERTS} experts"
            );
            assert!(weight.is_finite() && weight > 0.0, "router weight {weight}");
            (weight, expert as usize)
        })
        .collect();
    let mut ranks: Vec<usize> = route.iter().map(|&(_, expert)| expert).collect();
    ranks.sort_unstable();
    assert!(
        ranks.windows(2).all(|pair| pair[0] != pair[1]),
        "the route repeats an expert: {ranks:?}"
    );

    // Shard 2 is statically confirmed to hold layer 0's MoE; the path is not
    // identity.
    let pinned = &assets::SHARDS[1];
    assert_eq!(
        shard_path.file_name().and_then(|name| name.to_str()),
        Some(pinned.filename)
    );

    // One snapshot of the original shard serves every plane; the operator
    // budgets that allocation before running this check under the GPU lease.
    let shard = VerifiedShard::open(&shard_path, pinned.size, pinned.sha256).unwrap();
    let pack = Layer0Pack::new(&shard);
    // Resolved before any context opens, so a wrong pack fails before CUDA.
    let router = pack.router();
    println!(
        "layer 0 moe {} routed planes, operand {GATE_WIDTH}, gate/up {:?} {GATE_WIDTH}->{GATE_ROWS}, \
         down {WIDTH}->{ROWS}, shared gate/up {:?}, shared down {:?}, shared router {:?}",
        route.len(),
        pack.gate().dtype,
        pack.shared_gate().dtype,
        pack.shared_down().dtype,
        DType::F32,
    );

    // The capture has no raw up: `ffn_expert_up` is already after SiLU.
    let up_reference: Vec<Vec<f32>> = route
        .iter()
        .map(|&(_, expert)| pack.up().project(expert, &x))
        .collect();
    let shexp_up_reference = pack.shared_up().project(0, &x);

    // Exactly one context and one module per approved card, and no work yet.
    let mut backend = q5_plane::ExpertBackend::open(&cubin_path, &[gpu0, gpu1]).unwrap();
    for (index, uuid) in [gpu0, gpu1].into_iter().enumerate() {
        assert_eq!(
            stats(&backend, uuid),
            q5_plane::DeviceStats {
                contexts: 1,
                modules: 1,
                uploads: 0,
                submissions: 0,
            },
            "open on device {index}"
        );
    }

    // Each card is verified on its own: one whole-layer call per device, every
    // plane compared with the same capture.
    for (index, uuid) in [gpu0, gpu1].into_iter().enumerate() {
        let routed: Vec<(f32, q5_plane::FfnExpert<'_>)> = route
            .iter()
            .map(|&(weight, expert)| (weight, pack.routed(expert)))
            .collect();
        let output = backend
            .ffn_layer0(uuid, &x, &routed, pack.shared(), router)
            .unwrap();
        assert_eq!(
            output.routed.len(),
            TOP_K,
            "device {index} returned {} routed experts",
            output.routed.len()
        );

        // The routed part alone, weighted in rank order, is the capture's
        // `ffn_moe_out`; the final value adds the gated shared expert.
        let mut weighted = vec![0.0f32; GATE_WIDTH];
        for (rank, rows) in output.routed.iter().enumerate() {
            let (weight, expert) = route[rank];
            let gate_trace = trace.values(&format!("ffn_expert_gate-0-p{expert}"), GATE_ROWS);
            let up_trace = trace.values(&format!("ffn_expert_up-0-p{expert}"), GATE_ROWS);
            let down_trace = trace.values(&format!("ffn_expert_down-0-p{expert}"), ROWS);
            // The stored down plane against the device's own activated rows has
            // no activation or weight in it, so it isolates the codec.
            let isolation = pack.down().project(expert, &rows.activated);
            report(
                rank,
                "gate",
                expert,
                &rows.gate,
                &gate_trace,
                RELATIVE_LIMIT,
            );
            report(
                rank,
                "raw up",
                expert,
                &rows.up,
                &up_reference[rank],
                RELATIVE_LIMIT,
            );
            report(
                rank,
                "activated",
                expert,
                &rows.activated,
                &up_trace,
                EFFECT_LIMIT,
            );
            report(rank, "down", expert, &rows.down, &down_trace, EFFECT_LIMIT);
            report(
                rank,
                "down isolation",
                expert,
                &rows.down,
                &isolation,
                RELATIVE_LIMIT,
            );
            for (total, value) in weighted.iter_mut().zip(&rows.down) {
                *total += weight * value;
            }
        }
        report(
            TOP_K,
            "routed weighted sum",
            0,
            &weighted,
            &trace.values("ffn_moe_out-0", GATE_WIDTH),
            EFFECT_LIMIT,
        );

        // The shared expert: its raw router dot and scale, then the same four
        // planes and its own down-plane isolation.
        let shared_down_isolation = pack.shared_down().project(0, &output.shared.activated);
        report(
            TOP_K,
            "shared logit",
            0,
            &[output.shared_logit],
            &trace.values("ffn_gate_shexp-0", 1),
            RELATIVE_LIMIT,
        );
        report(
            TOP_K,
            "shared scale",
            0,
            &[output.shared_scale],
            &trace.values("shared_expert_gate_sigmoid-0", 1),
            EFFECT_LIMIT,
        );
        report(
            TOP_K,
            "shared gate",
            0,
            &output.shared.gate,
            &trace.values("ffn_shexp_gate-0-p0", GATE_ROWS),
            RELATIVE_LIMIT,
        );
        report(
            TOP_K,
            "shared raw up",
            0,
            &output.shared.up,
            &shexp_up_reference,
            RELATIVE_LIMIT,
        );
        report(
            TOP_K,
            "shared activated",
            0,
            &output.shared.activated,
            &trace.values("ffn_shexp_up-0-p0", GATE_ROWS),
            EFFECT_LIMIT,
        );
        report(
            TOP_K,
            "shared down",
            0,
            &output.shared.down,
            &trace.values("ffn_shexp-0", ROWS),
            EFFECT_LIMIT,
        );
        report(
            TOP_K,
            "shared down isolation",
            0,
            &output.shared.down,
            &shared_down_isolation,
            RELATIVE_LIMIT,
        );
        report(
            TOP_K,
            "combined",
            0,
            &output.combined,
            &trace.values("ffn_out-0", GATE_WIDTH),
            EFFECT_LIMIT,
        );

        // One context and module per card for this backend's lifetime; the
        // whole-layer call is the only work either card has taken.
        let counters = stats(&backend, uuid);
        assert_eq!(
            (counters.contexts, counters.modules),
            (1, 1),
            "device {index} objects after its whole-layer call"
        );
        println!(
            "device {index} uuid {uuid:02x?} contexts {} modules {} uploads {} submissions {}",
            counters.contexts, counters.modules, counters.uploads, counters.submissions
        );
    }
    backend.close().unwrap();
}
