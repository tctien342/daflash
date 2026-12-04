use super::*;
use crate::manifest::{DType, Value};
use std::io::Read;

// Semantic fixtures represent already-checked indexes. Real header/EOF replay
// belongs to the loader/integration suite, not this fixture.
fn fixture() -> [ShardIndex; 4] {
    let mut shards: [ShardIndex; 4] = std::array::from_fn(|_| ShardIndex {
        metadata: Default::default(),
        tensors: Vec::new(),
    });
    config::fixture(&mut shards[0].metadata);
    tokenizer::fixture(&mut shards[0].metadata);
    let mut next = 0;
    let mut ends = [0usize; 4];
    tensors::each(|name, shape, ggml| {
        let shard = if name == NATIVE_PLE_NAME {
            3
        } else {
            next += 1;
            next % 2 + 1
        };
        let dtype = DType::from_ggml(ggml).unwrap();
        let bytes = dtype.row_bytes(shape[0]).unwrap()
            * shape[1..].iter().map(|&n| n as usize).product::<usize>();
        let start = ends[shard].next_multiple_of(32usize);
        let end = start + bytes;
        ends[shard] = end;
        shards[shard].tensors.push(TensorInfo {
            name: name.to_owned(),
            shape: shape.to_vec(),
            dtype,
            range: start..end,
        });
        Ok(())
    })
    .unwrap();
    shards
}

fn inspect(shards: &[ShardIndex; 4]) -> Result<QfnSchema, String> {
    validate(&shards.each_ref())
}

fn find<'a>(shards: &'a mut [ShardIndex; 4], name: &str) -> &'a mut TensorInfo {
    shards
        .iter_mut()
        .flat_map(|shard| &mut shard.tensors)
        .find(|tensor| tensor.name == name)
        .unwrap()
}

#[test]
fn accepts_mixed_schema_and_preserves_native_ple_location() {
    let shards = fixture();
    let schema = inspect(&shards).unwrap();
    assert_eq!(schema.native_ple_shard, 3);
    assert_eq!(schema.native_ple, shards[3].tensors[0]);
    assert_eq!(schema.native_ple.shape, [160, 320_001_536]);
    assert_eq!(schema.native_ple.dtype.row_bytes(160), Some(90));
    assert_eq!(schema.config.context_length, 262_144);
    assert_eq!(schema.config.ple.eos_token_id, 248_044);
    assert_eq!(schema.config.layers[1], Attention::Gdn);
    assert_eq!(
        schema.config.layers[3],
        Attention::Qsa {
            compression_ratio: 4
        }
    );
}

/// Cross-module admission check on the pinned model geometry, without allocating model state.
#[test]
fn pinned_geometry_four_cpu_permits_share_one_default_budget() {
    use crate::{
        cpu::next_step_state_bytes,
        scheduler::{CpuByteAdmissionError, CpuByteBudget},
        serving::DEFAULT_STATE_BUDGET_MIB,
        slots::DEFAULT_SLOT_CAP,
    };

    let cfg = inspect(&fixture()).unwrap().config;
    let budget = CpuByteBudget::new(DEFAULT_STATE_BUDGET_MIB << 20);
    let first = next_step_state_bytes(&cfg, 0).unwrap();
    assert_eq!(first, 235_804_684);
    let mut permits = (0..DEFAULT_SLOT_CAP)
        .map(|_| budget.try_reserve(first).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(budget.used_bytes(), 943_218_736);

    // Replay growth in position order: each permit retains its own high water,
    // including at QSA pool completions. No CPU step or full-context reservation.
    for pos in 1..644 {
        let peak = next_step_state_bytes(&cfg, pos).unwrap();
        for permit in &mut permits {
            permit.try_grow_to(peak).unwrap();
        }
    }
    assert_eq!(budget.used_bytes(), 4 * 268_417_036);
    let peak = next_step_state_bytes(&cfg, 644).unwrap();
    assert_eq!(peak, 268_447_756);
    permits[0].try_grow_to(peak).unwrap();
    permits[1].try_grow_to(peak).unwrap();
    let held = budget.used_bytes();
    assert_eq!(
        permits[2].try_grow_to(peak),
        Err(CpuByteAdmissionError::Full {
            additional_bytes: 30_720,
            available_bytes: 12_240,
        })
    );
    assert_eq!(budget.used_bytes(), held);
    drop(permits);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn rejects_missing_native_ple() {
    let mut shards = fixture();
    shards[3].tensors.clear();
    assert!(inspect(&shards).unwrap_err().contains("native PLE"));
}

#[test]
fn rejects_missing_other_required_tensor() {
    let mut shards = fixture();
    for shard in &mut shards {
        shard
            .tensors
            .retain(|tensor| tensor.name != "output.weight");
    }
    assert!(inspect(&shards).unwrap_err().contains("output.weight"));
}

#[test]
fn rejects_duplicate_tensor_across_shards() {
    let mut shards = fixture();
    let duplicate = shards[3].tensors[0].clone();
    shards[2].tensors.push(duplicate);
    assert!(
        inspect(&shards)
            .unwrap_err()
            .contains("duplicate QFN tensor")
    );
}

#[test]
fn rejects_wrong_output_shape_and_replacement_ple_dtype() {
    let mut shards = fixture();
    find(&mut shards, "output.weight").shape.swap(0, 1);
    assert!(
        inspect(&shards)
            .unwrap_err()
            .contains("output.weight: shape")
    );

    let mut shards = fixture();
    find(&mut shards, NATIVE_PLE_NAME).dtype = DType::Q8_0;
    let error = inspect(&shards).unwrap_err();
    assert!(error.contains(NATIVE_PLE_NAME) && error.contains("GGML type"));

    let mut shards = fixture();
    let layer_two = "blk.2.attn_qkv.weight";
    find(&mut shards, layer_two).dtype = DType::Q6K;
    assert!(inspect(&shards).unwrap_err().contains(layer_two));
}

#[test]
fn rejects_wrong_model_configuration() {
    let mut shards = fixture();
    let key = "qwen4exp.expert_used_count";
    shards[0].metadata.insert(key.into(), Value::Uint(8));
    assert!(inspect(&shards).unwrap_err().contains(key));
}

#[test]
fn rejects_wrong_tokenizer_configuration() {
    let mut shards = fixture();
    let key = "tokenizer.ggml.eos_token_id";
    shards[0].metadata.insert(key.into(), Value::Uint(248044));
    assert!(inspect(&shards).unwrap_err().contains(key));
}

// Qwen4-35B-A3B: the geometry the pack reports, every split-1 backbone descriptor and, when
// present, the native PLE table from split 2. `fixture_qwen4` transcribes the pinned pack's
// own header, so a mismatch here is a real schema difference, not a fixture echo.
fn qwen4_shard(
    metadata: crate::manifest::Metadata,
    tensors: &[(&str, &[u64], u32, &[u64])],
) -> ShardIndex {
    let mut shard = ShardIndex {
        metadata,
        tensors: Vec::new(),
    };
    let mut start = 0usize;
    for &(name, shape, ggml, blocks) in tensors {
        let dtype = DType::from_ggml(ggml).unwrap();
        let bytes = dtype.row_bytes(shape[0]).unwrap()
            * shape[1..].iter().map(|&n| n as usize).product::<usize>();
        let names: Vec<String> = if blocks.is_empty() {
            vec![name.to_owned()]
        } else {
            blocks
                .iter()
                .map(|&block| format!("blk.{block}.{name}"))
                .collect()
        };
        for name in names {
            let range = start.next_multiple_of(32)..start.next_multiple_of(32) + bytes;
            start = range.end;
            shard.tensors.push(TensorInfo {
                name,
                shape: shape.to_vec(),
                dtype,
                range,
            });
        }
    }
    shard
}

fn qwen4_split1() -> ShardIndex {
    qwen4_shard(fixture_qwen4::metadata(), fixture_qwen4::SPLIT1_TENSORS)
}

fn qwen4_split2() -> ShardIndex {
    let mut metadata = fixture_qwen4::metadata();
    metadata.insert("split.no".into(), Value::Uint(1));
    let ple: Vec<_> = fixture_qwen4::SPLIT2_TENSORS
        .iter()
        .map(|&(name, shape, ggml)| (name, shape, ggml, &[][..]))
        .collect();
    qwen4_shard(metadata, &ple)
}

/// The offline Qwen4 path. The public entry point also checks the tokenizer dialect, whose
/// vocabulary and template the compact fixture intentionally omits.
fn qwen4(shards: &[ShardIndex]) -> Result<Qwen4Schema, String> {
    super::inspect_qwen4_geometry(&shards.iter().collect::<Vec<_>>())
}

#[test]
fn split_one_validates_the_backbone_and_withholds_native_ple() {
    let schema = qwen4(&[qwen4_split1()]).unwrap();
    assert_eq!(schema.config.block_count(), 41);
    assert_eq!(schema.config.layers.len(), 40);
    assert_eq!(
        schema.config.layers[39],
        Attention::Qsa {
            compression_ratio: 4
        }
    );
    assert_eq!(schema.config.draft_attention, schema.config.layers[39]);
    assert_eq!(schema.config.draft_layer_count, 1);
    assert_eq!(schema.config.moe.expert_count, 256);
    assert_eq!(schema.config.ple.head_width, 128);
    assert_eq!(schema.config.context_length, 1_048_576);
    assert_eq!(
        schema.inventory,
        Inventory::FirstSplitOnly {
            declared: 912,
            checked: 911
        }
    );
}

#[test]
fn complete_pack_checks_the_native_ple_table_in_split_two() {
    let schema = qwen4(&[qwen4_split1(), qwen4_split2()]).unwrap();
    let Inventory::Complete {
        native_ple_shard,
        native_ple,
    } = &schema.inventory
    else {
        panic!("expected a complete inventory");
    };
    assert_eq!(*native_ple_shard, 1);
    assert_eq!(native_ple.name, NATIVE_PLE_NAME);
    assert_eq!(native_ple.shape, [128, 160_003_584]);
    assert_eq!(native_ple.dtype, DType::IQ4NL);
}

#[test]
fn legacy_qfn_validation_rejects_the_qwen4_pack_by_name() {
    let split1 = qwen4_split1();
    let error = validate(&[&split1]).unwrap_err();
    assert!(
        error.contains("Qwen4-35B-A3B")
            && error.contains("model::validate checks only the pinned QFN variant"),
        "{error}"
    );
}

#[test]
fn variant_selection_rejects_an_unlisted_block_or_expert_count() {
    let mut shard = qwen4_split1();
    shard
        .metadata
        .insert("qwen4exp.expert_count".into(), Value::Uint(512));
    let error = super::inspect(&[&shard]).unwrap_err();
    assert!(error.contains("qwen4exp.expert_count"), "{error}");

    let shards = fixture();
    let selected = super::inspect(&shards.each_ref()).unwrap();
    assert!(matches!(selected, VariantSchema::Qfn(_)));

    let mut shards = fixture();
    shards[0]
        .metadata
        .insert("qwen4exp.block_count".into(), Value::Uint(41));
    let error = super::inspect(&shards.each_ref()).unwrap_err();
    assert!(error.contains("qwen4exp.block_count"), "{error}");
}

#[test]
fn rejects_wrong_qwen4_metadata_value() {
    for (key, value) in [
        ("qwen4exp.attention.indexer.top_k", Value::Uint(4_096)),
        ("general.file_type", Value::Uint(30)),
        ("general.quantization_version", Value::Uint(1)),
    ] {
        let mut shard = qwen4_split1();
        shard.metadata.insert(key.into(), value);
        let error = qwen4(&[shard]).unwrap_err();
        assert!(error.contains(key), "{error}");
    }
}

#[test]
fn rejects_missing_and_unexpected_qwen4_tensors() {
    let mut shard = qwen4_split1();
    shard
        .tensors
        .retain(|t| t.name != "blk.40.nextn.eh_proj.weight");
    let error = qwen4(&[shard]).unwrap_err();
    assert!(error.contains("blk.40.nextn.eh_proj.weight"), "{error}");

    let mut shard = qwen4_split1();
    let duplicate = shard.tensors[0].clone();
    shard.tensors.push(duplicate);
    assert!(
        qwen4(&[shard])
            .unwrap_err()
            .contains("duplicate Qwen4 tensor")
    );

    let mut shard = qwen4_split1();
    let mut extra = shard.tensors[0].clone();
    extra.name = "blk.0.ffn_gate_shexp.extra".into();
    shard.tensors.push(extra);
    let error = qwen4(&[shard]).unwrap_err();
    assert!(error.contains("unexpected Qwen4 tensor"), "{error}");
}

#[test]
fn rejects_a_wrong_qwen4_shape_or_type() {
    let mut shard = qwen4_split1();
    shard
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.attn_q.weight")
        .unwrap()
        .shape = vec![2_048, 4_096];
    let error = qwen4(&[shard]).unwrap_err();
    assert!(error.contains("blk.3.attn_q.weight: shape"), "{error}");

    let mut shard = qwen4_split1();
    shard
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.ple_key.weight")
        .unwrap()
        .dtype = DType::Q8_0;
    let error = qwen4(&[shard]).unwrap_err();
    assert!(
        error.contains("blk.1.ple_key.weight") && error.contains("GGML type"),
        "{error}"
    );

    // The built-in draft block carries its own mixture.
    let mut shard = qwen4_split1();
    shard
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.40.attn_q.weight")
        .unwrap()
        .dtype = DType::Q8_0;
    let error = qwen4(&[shard]).unwrap_err();
    assert!(error.contains("blk.40.attn_q.weight"), "{error}");
}

#[test]
fn rejects_a_split_set_that_is_neither_first_split_nor_complete() {
    let error = qwen4(&[qwen4_split1(), qwen4_split2(), qwen4_split2()]).unwrap_err();
    assert!(error.contains("shards supplied"), "{error}");

    for (key, value) in [
        ("split.no", Value::Uint(1)),
        ("split.count", Value::Uint(4)),
        ("split.tensors.count", Value::Int(911)),
    ] {
        let mut shard = qwen4_split1();
        shard.metadata.insert(key.into(), value);
        let error = qwen4(&[shard]).unwrap_err();
        assert!(error.contains(key), "{error}");
    }
}

#[test]
fn rejects_a_backbone_tensor_in_the_wrong_split() {
    let mut split1 = qwen4_split1();
    let mut split2 = qwen4_split2();
    let moved = split1.tensors.pop().unwrap();
    split2.tensors.push(moved);
    let error = qwen4(&[split1, split2]).unwrap_err();
    assert!(
        error.contains("expected the first split") || error.contains("backbone"),
        "{error}"
    );
}

#[test]
fn rejects_a_native_ple_table_that_departs_from_the_pinned_one() {
    for shape in [
        vec![128, 160_003_585],
        vec![128, 160_003_086],
        vec![160, 160_003_584],
    ] {
        let mut split2 = qwen4_split2();
        split2.tensors[0].shape = shape.clone();
        let error = qwen4(&[qwen4_split1(), split2]).unwrap_err();
        assert!(error.contains(NATIVE_PLE_NAME), "{shape:?}: {error}");
    }

    let mut split2 = qwen4_split2();
    split2.tensors[0].dtype = DType::BF16;
    let error = qwen4(&[qwen4_split1(), split2]).unwrap_err();
    assert!(
        error.contains(NATIVE_PLE_NAME) && error.contains("GGML type"),
        "{error}"
    );
}

/// Opt-in against the pinned pack's own headers: the public variant path, including the
/// tokenizer dialect, over split 1 and split 2. No vocabulary or weight is committed to the
/// tree; run `DAFLASH_QWEN4_PACK=<pack dir> cargo test -- --ignored`.
#[test]
#[ignore = "reads the pinned Qwen4 pack from DAFLASH_QWEN4_PACK"]
fn pinned_pack_headers_take_the_public_qwen4_path() {
    let root = std::env::var("DAFLASH_QWEN4_PACK").expect("DAFLASH_QWEN4_PACK");
    let files = [
        (
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            24_719_106_144u64,
        ),
        (
            "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            11_520_258_240,
        ),
    ];
    let mut indexes = Vec::new();
    for (file, length) in files {
        let path = std::path::Path::new(&root).join(file);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), length);
        let mut header = Vec::new();
        std::fs::File::open(&path)
            .unwrap()
            .take(64 << 20)
            .read_to_end(&mut header)
            .unwrap();
        indexes.push(crate::loader::parse_header(&header, length).unwrap());
    }
    let indexes: Vec<&ShardIndex> = indexes.iter().collect();
    let schema = super::inspect(&indexes).unwrap();
    let VariantSchema::Qwen4(schema) = schema else {
        panic!("expected the Qwen4 variant");
    };
    assert!(matches!(schema.inventory, Inventory::Complete { .. }));
    assert_eq!(schema.config.block_count(), 41);
}
