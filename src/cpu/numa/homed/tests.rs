use super::*;
use crate::cpu::{
    CpuExecution, QfnCpu,
    numa::allowed_cpus,
    packed::Binding,
    ple_source::TableSource,
    tests::{fixture_config, fixture_weights},
};

#[test]
fn relocated_dense_rows_and_experts_keep_the_sequence_bits() {
    let cpus = allowed_cpus().unwrap();
    if cpus.len() < 2 {
        return;
    }
    // Isolate data-path qualification from the kernel's NUMA permissions.
    // Two logical groups, not a claim that this fixture uses two physical nodes.
    let execution = Arc::new(CpuExecution::with_pools(&[&cpus[..1], &cpus[1..2]]).unwrap());
    let cfg = fixture_config();
    let shard = fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source(crate::model::NATIVE_PLE_NAME).unwrap();
    let mut serial = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let map = |pool: usize, bytes: &[u8]| HomeSlice {
        arena: Arc::new(Arena::copied_without_policy(0, bytes.len(), &[(0, bytes)]).unwrap()),
        pool,
        start: 0,
    };
    let mut homes = BTreeMap::new();
    let out = source("output.weight").unwrap();
    let row_bytes = out.bytes().len() / 3;
    homes.insert(
        "output.weight".into(),
        Arc::new(TensorHomes::Dense(vec![
            RowHome {
                rows: 0..1,
                slice: map(0, &out.bytes()[..row_bytes]),
            },
            RowHome {
                rows: 1..3,
                slice: map(1, &out.bytes()[row_bytes..]),
            },
        ])),
    );
    for suffix in ["gate", "up", "down"] {
        let name = format!("blk.0.ffn_{suffix}_exps.weight");
        let source = source(&name).unwrap();
        let planes = source
            .bytes()
            .chunks_exact(source.bytes().len() / 3)
            .enumerate()
            .map(|(i, bytes)| map(i % 2, bytes))
            .collect();
        homes.insert(name, Arc::new(TensorHomes::Experts(planes)));
    }
    let mut copied = QfnCpu::bind_with_table(
        &cfg,
        TableSource::Mapped(native.info()),
        Binding {
            source: &source,
            execution: Some(&execution),
            homes: Some(&homes),
        },
    )
    .unwrap();
    drop(homes);
    for id in [0, 1, 2, 1] {
        let expected: Vec<_> = serial
            .step(id)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let actual: Vec<_> = copied
            .step(id)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(serial.position(), copied.position());
        assert_eq!(
            serial.committed_state_bytes(),
            copied.committed_state_bytes()
        );
    }
}
