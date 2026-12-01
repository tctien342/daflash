use super::*;
use crate::manifest::{DType, Value};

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
