// One Q5_0 routed down plane at a time: the single-card control, both cards
// on the same resident plane, a distinct-input pairing witness and the
// remove-only mask, with the counters the whole run must produce.

const TENSOR: &str = "blk.0.ffn_down_exps.weight";
/// Three independent Q5_0 planes, each with its traced post-SiLU operand.
const CASES: usize = 3;

/// One acceptance case: a physical plane index and the trace's matching
/// post-SiLU operand, not a top-k rank.
struct Case {
    expert: usize,
    operand: Vec<f32>,
}

fn env_cases() -> Vec<Case> {
    let text = env::var("DAFLASH_Q5_CASES").expect("DAFLASH_Q5_CASES");
    let cases: Vec<Case> = text
        .split(',')
        .map(|pair| {
            let (expert, path) = pair
                .split_once(':')
                .unwrap_or_else(|| panic!("\"{pair}\" is not expert:path"));
            let expert: usize = expert
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("\"{expert}\" is not an index"));
            Case {
                expert,
                operand: read_operand(Path::new(path), WIDTH),
            }
        })
        .collect();
    assert_eq!(cases.len(), CASES, "DAFLASH_Q5_CASES is not {CASES} cases");
    let mut experts: Vec<usize> = cases.iter().map(|case| case.expert).collect();
    experts.sort_unstable();
    assert!(
        experts.windows(2).all(|pair| pair[0] != pair[1]),
        "cases repeat an expert: {experts:?}"
    );
    cases
}

#[test]
#[ignore = "requires a lease-held SM120 pair, the original shard 2 and three live post-SiLU operands"]
fn qfn_q5_down_sm120() {
    let shard_path = env_path("DAFLASH_Q5_SHARD");
    let cubin_path = env_path("DAFLASH_Q5_CUBIN");
    let cases = env_cases();
    let [gpu0, gpu1] = env_uuids();

    // Shard 2 is statically confirmed to hold the tensor; the path is not identity.
    let pinned = &assets::SHARDS[1];
    assert_eq!(
        shard_path.file_name().and_then(|name| name.to_str()),
        Some(pinned.filename)
    );
    for case in &cases {
        assert!(
            case.expert < EXPERTS,
            "expert {} exceeds {EXPERTS} planes",
            case.expert
        );
    }

    // One snapshot of the original shard serves all three planes; the operator
    // budgets that allocation before running this check under the GPU lease.
    let shard = VerifiedShard::open(&shard_path, pinned.size, pinned.sha256).unwrap();
    let bank = shard.tensor(TENSOR).expect(TENSOR);
    let info = bank.info();
    assert_eq!(info.dtype, DType::Q5_0, "stored type is not Q5_0");
    assert_eq!(info.shape, [WIDTH as u64, ROWS as u64, EXPERTS as u64]);
    let row_bytes = info.dtype.row_bytes(WIDTH as u64).expect("640-wide Q5_0");
    let plane_bytes = row_bytes * ROWS;
    assert_eq!(
        bank.bytes().len(),
        plane_bytes * EXPERTS,
        "tensor byte span"
    );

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

    let mut references: Vec<Vec<f32>> = Vec::with_capacity(CASES);
    for (case_index, case) in cases.iter().enumerate() {
        let offset = case.expert * plane_bytes;
        let plane = &bank.bytes()[offset..offset + plane_bytes];
        let reference: Vec<f32> = plane
            .chunks_exact(row_bytes)
            .map(|row| dot_row(DType::Q5_0, row, &case.operand).unwrap())
            .collect();
        assert_eq!(reference.len(), ROWS);
        println!(
            "case {case_index} expert {} offset {offset} plane_bytes {plane_bytes}",
            case.expert
        );

        // One upload per expert and card; every request below reuses it.
        for uuid in [gpu0, gpu1] {
            backend
                .upload(uuid, DType::Q5_0, case.expert, plane)
                .unwrap();
        }

        // GPU 1 alone stays the live single-card control, then both cards in
        // flight twice on the same planes.
        let single = backend
            .project(DType::Q5_0, case.expert, &[(gpu1, case.operand.as_slice())])
            .unwrap();
        assert_eq!(
            single.len(),
            1,
            "one request returned {} vectors",
            single.len()
        );
        assert_eq!(backend.last_in_flight(), 1, "single request in flight");
        report(
            case_index,
            "gpu1",
            case.expert,
            &single[0],
            &reference,
            RELATIVE_LIMIT,
        );

        let requests = [
            (gpu0, case.operand.as_slice()),
            (gpu1, case.operand.as_slice()),
        ];
        for attempt in 1..=2 {
            let both = backend
                .project(DType::Q5_0, case.expert, &requests)
                .unwrap();
            assert_eq!(
                both.len(),
                requests.len(),
                "pair attempt {attempt} returned {} vectors",
                both.len()
            );
            assert_eq!(
                backend.last_in_flight(),
                CARDS,
                "pair attempt {attempt} in flight"
            );
            for (index, readback) in both.iter().enumerate() {
                report(
                    case_index,
                    &format!("pair{attempt} device{index}"),
                    case.expert,
                    readback,
                    &reference,
                    RELATIVE_LIMIT,
                );
            }
        }
        references.push(reference);
    }

    // Distinct-input pairing witness, once: the same resident plane, but GPU 1
    // is submitted first with another real case's operand. Identical inputs on
    // both cards cannot detect a swapped readback or request order; this can,
    // and both readbacks are compared with a fresh CPU dot on their own
    // combination.
    let witness_case = CASES - 2;
    let witness = &cases[witness_case];
    let witness_operand = &cases[0].operand;
    let offset = witness.expert * plane_bytes;
    let witness_plane = &bank.bytes()[offset..offset + plane_bytes];
    let witness_reference: Vec<f32> = witness_plane
        .chunks_exact(row_bytes)
        .map(|row| dot_row(DType::Q5_0, row, witness_operand).unwrap())
        .collect();
    assert_ne!(
        witness_reference, references[witness_case],
        "the witness inputs produce the same reference, so it cannot detect a swap"
    );
    let paired = backend
        .project(
            DType::Q5_0,
            witness.expert,
            &[
                (gpu1, witness_operand.as_slice()),
                (gpu0, witness.operand.as_slice()),
            ],
        )
        .unwrap();
    assert_eq!(
        paired.len(),
        CARDS,
        "witness returned {} vectors",
        paired.len()
    );
    assert_eq!(backend.last_in_flight(), CARDS, "witness in flight");
    report(
        witness_case,
        "witness gpu1",
        witness.expert,
        &paired[0],
        &witness_reference,
        RELATIVE_LIMIT,
    );
    report(
        witness_case,
        "witness gpu0",
        witness.expert,
        &paired[1],
        &references[witness_case],
        RELATIVE_LIMIT,
    );

    // Masking is remove-only: the masked card takes no further work, and a
    // request that names it is refused before anything is staged or launched.
    backend.mask(gpu1).unwrap();
    let masked = stats(&backend, gpu1);
    let survivor = stats(&backend, gpu0);
    let last = CASES - 1;
    let expert = cases[last].expert;
    let operand = cases[last].operand.as_slice();
    let refused = backend
        .project(DType::Q5_0, expert, &[(gpu1, operand), (gpu0, operand)])
        .unwrap_err();
    assert_eq!(
        stats(&backend, gpu1),
        masked,
        "masked GPU 1 changed on a refused request"
    );
    assert_eq!(
        stats(&backend, gpu0),
        survivor,
        "GPU 0 changed on a refused request"
    );
    println!("masked GPU 1 refused a mixed request before launch: {refused}");

    let survivor_only = backend
        .project(DType::Q5_0, expert, &[(gpu0, operand)])
        .unwrap();
    assert_eq!(
        survivor_only.len(),
        1,
        "survivor request returned {} vectors",
        survivor_only.len()
    );
    let after = stats(&backend, gpu0);
    assert_eq!(
        (after.contexts, after.modules, after.uploads),
        (survivor.contexts, survivor.modules, survivor.uploads),
        "survivor request changed GPU 0 objects"
    );
    assert_eq!(
        after.submissions,
        survivor.submissions + 1,
        "survivor request did not add exactly one submission"
    );
    assert_eq!(
        stats(&backend, gpu1),
        masked,
        "masked GPU 1 took a submission"
    );
    report(
        last,
        "survivor",
        expert,
        &survivor_only[0],
        &references[last],
        RELATIVE_LIMIT,
    );

    // Final counts tied to this test: one upload per case and card; GPU 0 runs
    // both requests of each pair, the witness and the survivor, GPU 1 the
    // single control, both requests of each pair and the witness.
    let mut expected = [q5_plane::DeviceStats {
        contexts: 1,
        modules: 1,
        uploads: CASES,
        submissions: 0,
    }; CARDS];
    expected[0].submissions = 2 * CASES + 2;
    expected[1].submissions = 3 * CASES + 1;
    for (index, uuid) in [gpu0, gpu1].into_iter().enumerate() {
        let counters = stats(&backend, uuid);
        assert_eq!(counters, expected[index], "device {index} counters");
        println!(
            "device {index} uuid {uuid:02x?} contexts {} modules {} uploads {} submissions {}",
            counters.contexts, counters.modules, counters.uploads, counters.submissions
        );
    }
    backend.close().unwrap();
}
