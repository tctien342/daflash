// The six routed plane types the pack stores, one plane each: gate/up
// IQ2_S, IQ3_XXS and IQ4_XS and down Q2_0, IQ4_NL and Q5_0, uploaded once per
// card and projected on both.

/// One routed plane of the fixed matrix and the trace input it is projected with.
struct ExpertCase {
    layer: usize,
    expert: usize,
    tensor: String,
    dtype: DType,
    width: usize,
    rows: usize,
    operand: Vec<f32>,
}

fn expert_cases() -> Vec<ExpertCase> {
    let text = env::var("DAFLASH_EXPERT_CASES").expect("DAFLASH_EXPERT_CASES");
    let entries: Vec<&str> = text.split(',').collect();
    assert_eq!(
        entries.len(),
        EXPERT_MATRIX.len(),
        "DAFLASH_EXPERT_CASES is not {} cases",
        EXPERT_MATRIX.len()
    );
    entries
        .iter()
        .zip(EXPERT_MATRIX)
        .enumerate()
        .map(|(index, (entry, (layer, dtype)))| {
            let mut fields = entry.splitn(3, ':');
            let mut field = || {
                fields
                    .next()
                    .unwrap_or_else(|| panic!("\"{entry}\" is not layer:expert:path"))
                    .trim()
            };
            let named_layer: usize = field()
                .parse()
                .unwrap_or_else(|_| panic!("\"{entry}\" has no layer"));
            assert_eq!(named_layer, layer, "case {index} is not layer {layer}");
            let expert: usize = field()
                .parse()
                .unwrap_or_else(|_| panic!("\"{entry}\" has no expert"));
            assert!(
                expert < EXPERTS,
                "case {index} expert {expert} exceeds {EXPERTS} planes"
            );
            let path = field();
            let (suffix, width, rows) = geometry(dtype);
            ExpertCase {
                layer,
                expert,
                tensor: format!("blk.{layer}.{suffix}"),
                dtype,
                width,
                rows,
                operand: read_operand(Path::new(path), width),
            }
        })
        .collect()
}

#[test]
#[ignore = "requires a lease-held SM120 pair, the original shard 2 and six live operands"]
fn qfn_routed_experts_sm120() {
    let shard_path = env_path("DAFLASH_Q5_SHARD");
    let cubin_path = env_path("DAFLASH_Q5_CUBIN");
    let cases = expert_cases();
    let [gpu0, gpu1] = env_uuids();

    // Shard 2 is statically confirmed to hold every tensor in the matrix; the
    // path is not identity.
    let pinned = &assets::SHARDS[1];
    assert_eq!(
        shard_path.file_name().and_then(|name| name.to_str()),
        Some(pinned.filename)
    );

    // One snapshot of the original shard serves all six planes; the operator
    // budgets that allocation before running this check under the GPU lease.
    let shard = VerifiedShard::open(&shard_path, pinned.size, pinned.sha256).unwrap();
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

    for (case_index, case) in cases.iter().enumerate() {
        let bank = shard.tensor(&case.tensor).expect(&case.tensor);
        let info = bank.info();
        assert_eq!(info.dtype, case.dtype, "{} stored type", case.tensor);
        assert_eq!(
            info.shape,
            [case.width as u64, case.rows as u64, EXPERTS as u64],
            "{} shape",
            case.tensor
        );
        let row_bytes = case
            .dtype
            .row_bytes(case.width as u64)
            .unwrap_or_else(|| panic!("{} row does not fit {:?}", case.tensor, case.dtype));
        let plane_bytes = row_bytes * case.rows;
        assert_eq!(
            bank.bytes().len(),
            plane_bytes * EXPERTS,
            "{} byte span",
            case.tensor
        );
        let offset = case.expert * plane_bytes;
        assert!(
            offset + plane_bytes <= bank.bytes().len(),
            "{} plane at {offset} is out of bounds",
            case.tensor
        );
        let plane = &bank.bytes()[offset..offset + plane_bytes];
        let reference: Vec<f32> = plane
            .chunks_exact(row_bytes)
            .map(|row| dot_row(case.dtype, row, &case.operand).unwrap())
            .collect();
        assert_eq!(reference.len(), case.rows, "{} rows", case.tensor);
        println!(
            "case {case_index} dtype {:?} layer {} expert {} tensor {} offset {offset} \
             row_bytes {row_bytes} plane_bytes {plane_bytes} rows {}",
            case.dtype, case.layer, case.expert, case.tensor, case.rows
        );

        // One upload per plane and card, then both cards in flight on it; the
        // readbacks come back in request order.
        for uuid in [gpu0, gpu1] {
            backend
                .upload(uuid, case.dtype, case.expert, plane)
                .unwrap();
        }
        let requests = [
            (gpu0, case.operand.as_slice()),
            (gpu1, case.operand.as_slice()),
        ];
        let outputs = backend.project(case.dtype, case.expert, &requests).unwrap();
        assert_eq!(
            outputs.len(),
            requests.len(),
            "case {case_index} returned {} vectors",
            outputs.len()
        );
        assert_eq!(
            backend.last_in_flight(),
            CARDS,
            "case {case_index} in flight"
        );
        for (index, readback) in outputs.iter().enumerate() {
            report(
                case_index,
                &format!("{:?} device{index}", case.dtype),
                case.expert,
                readback,
                &reference,
                RELATIVE_LIMIT,
            );
        }
    }

    // One context and module per card for this backend's lifetime, one upload
    // and one submission per plane and card.
    let cases_len = cases.len();
    for (index, uuid) in [gpu0, gpu1].into_iter().enumerate() {
        let counters = stats(&backend, uuid);
        assert_eq!(
            (
                counters.contexts,
                counters.modules,
                counters.uploads,
                counters.submissions,
            ),
            (1, 1, cases_len, cases_len),
            "device {index} counters"
        );
        println!(
            "device {index} uuid {uuid:02x?} contexts {} modules {} uploads {} submissions {}",
            counters.contexts, counters.modules, counters.uploads, counters.submissions
        );
    }
    backend.close().unwrap();
}
