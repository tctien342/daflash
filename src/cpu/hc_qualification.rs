//! Same-operand check for the 96 resident HC ingress blocks.
use super::*;
use std::{env, path::PathBuf, time::Instant};

fn rel_l2(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (mut residual, mut norm) = (0f64, 0f64);
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite());
        residual += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(b).powi(2);
    }
    (residual / norm.max(f64::MIN_POSITIVE)).sqrt()
}

#[test]
#[ignore = "requires authenticated original model and a leased SM120"]
fn qfn_hc_and_qsa_sm120() {
    let dir = PathBuf::from(env::var_os("DAFLASH_QSA_OPERATOR_PACK").expect("pack path"));
    let image = PathBuf::from(env::var_os("DAFLASH_HC_CUBIN").expect("HC cubin"));
    // SAFETY: the operator guarantees the originals stay immutable during the run.
    let pack = unsafe { QfnPack::open_file_backed(&dir, 88 << 30) }.unwrap();
    let cards = crate::gpu_experts::mixer_cards(false).unwrap();
    assert_eq!(cards.len(), 1);
    let qsa_image = PathBuf::from(env::var_os("DAFLASH_QSA_CUBIN").expect("QSA cubin"));
    attention::qsa_full_qualification::qualify(&pack, &qsa_image, cards[0]);
    let mut hc = HcDevice::open(&pack, &image, cards[0]).unwrap();
    let cpus = numa::allowed_cpus().unwrap();
    let execution = Arc::new(CpuExecution::single_node(&cpus[..cpus.len().min(6)]).unwrap());
    let source = |name: &str| pack.tensor(name);
    let binding = Binding {
        source: &source,
        execution: Some(&execution),
        homes: None,
    };
    let eps = pack.schema().config.rms_epsilon as f32;
    let mut maxima = [0f64; 2];
    let mut cpu_ns = 0;
    let mut gpu_ns = 0;
    for layer in 0..48 {
        for (ffn, variant) in [(false, "attn"), (true, "ffn")] {
            let mixer = Mixer::load(
                binding,
                &format!("blk.{layer}.hc_{variant}_"),
                2560,
                4,
                320,
                false,
            )
            .unwrap();
            let mut seed = 0xfe25_b8cf ^ ((layer as u32 * 2 + u32::from(ffn) + 1) * 631);
            let x: Vec<f32> = (0..10240)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    ((seed >> 8) as f32 / 8388608.0 - 1.0) * (1 + i / 2560) as f32
                })
                .collect();
            let start = Instant::now();
            let (expected, inj_expected) = mixer.mix(&x, 2560, eps).unwrap();
            cpu_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            let (actual, inj_actual) = hc.mix(layer, ffn, &x).unwrap();
            gpu_ns += start.elapsed().as_nanos();
            let mixed = rel_l2(&actual, &expected);
            let injection = rel_l2(&inj_actual, &inj_expected);
            assert!(
                mixed <= 1e-5 && injection <= 1e-5,
                "layer {layer} {variant}: mixed={mixed:.10e} injection={injection:.10e}"
            );
            println!(
                "full_hc_operator layer={layer} variant={variant} mixed={mixed:.10e} injection={injection:.10e}"
            );
            maxima[0] = maxima[0].max(mixed);
            maxima[1] = maxima[1].max(injection);
        }
    }
    assert_eq!(hc.stats().mixes, 96);
    println!(
        "full_hc_complete mixes=96 cpu_ns={cpu_ns} gpu_ns={gpu_ns} max_mixed={:.10e} max_injection={:.10e}",
        maxima[0], maxima[1]
    );
    hc.close().unwrap();
}
