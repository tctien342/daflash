use super::*;
use crate::cpu::{
    QfnCpu,
    slices::{Capture, archive::Archive},
    tests as fixture,
};

#[test]
fn replay_nonzero_positions_and_reject_partial_capture() {
    let root = std::env::temp_dir().join(format!("daflash-slice-t0-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());
    let mut cfg = fixture::fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    let weights = fixture::fixture_weights(&cfg);
    let source = |name: &str| weights.tensor(name);
    let native_ple = source("per_layer_token_embd.weight").unwrap();
    let binding = Binding::serial(&source);
    let make_cpu = || QfnCpu::bind(&cfg, native_ple.info(), &source).unwrap();
    let ids = [0, 1, 2, 1];
    let partial_dir = root.join("partial");
    let mut partial = Capture::create(&partial_dir, root.clone(), 1, &ids).unwrap();
    partial.step(&mut make_cpu(), 0).unwrap();
    assert!(partial.finish().is_err());
    assert!(Archive::open(&partial_dir).is_err());

    let dir = root.join("complete");
    let mut capture = Capture::create(&dir, root.clone(), 1, &ids).unwrap();
    let (mut ordinary, mut observed) = (make_cpu(), make_cpu());
    for token in ids {
        let x = ordinary.step(token).unwrap();
        let y = capture.step(&mut observed, token).unwrap();
        assert_eq!(x.len(), y.len());
        assert!(x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    capture.finish().unwrap();
    let archive = Archive::open(&dir).unwrap();
    let mut replay = Replay {
        archive: &archive,
        native_ple: native_ple.info(),
        cfg: &cfg,
        binding,
        pos: 1..4,
        compare: Compare {
            exact: true,
            max_rel_l2: 0.0,
        },
    };
    let selections = selections("gdn:0,qsa:3,moe:3,3,hc-attn:0,hc-ffn:3,ple,head", &cfg).unwrap();
    assert_eq!(selections.len(), 8);
    for selection in selections {
        assert!(replay.run(selection).unwrap() > Duration::ZERO);
        assert_eq!(replay.compare.max_rel_l2, 0.0);
    }
    assert!(super::selections("qsa:0", &cfg).is_err());
}
