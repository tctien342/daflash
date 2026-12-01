use super::{encoded, *};
use crate::kernels::{decode_row, dot_row};
use std::{collections::BTreeMap, env, fs};

#[test]
#[ignore = "requires the pinned synthetic export; see activation/replay.py"]
fn replay_mac_quant_dot() {
    let bin = fs::read(env::var_os("QDOT_BIN").unwrap()).unwrap();
    let cases = fs::read_to_string(env::var_os("QDOT_CASES").unwrap()).unwrap();
    let mut maxima = BTreeMap::<DType, [f64; 3]>::new();
    let mut compared = 0;
    println!("dtype case Rust-original Rust-prepared GGML-Mac bytes-match");
    for line in cases.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 12);
        let dtype = DType::from_ggml(fields[0].parse().unwrap()).unwrap();
        let case = fields[1];
        let n: usize = fields[2].parse().unwrap();
        let slice = |field: usize| {
            let start: usize = fields[field].parse().unwrap();
            let size: usize = fields[field + 1].parse().unwrap();
            &bin[start..start + size]
        };
        let (weights, orig_bytes, native) = (slice(3), slice(5), slice(7));
        assert_eq!(orig_bytes.len(), 4 * n);
        let input: Vec<_> = orig_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let prepared = prepare_projection_input(dtype, &input).unwrap();
        let matches = match &prepared.values {
            Values::F32(_) => orig_bytes == native,
            _ => encoded(&prepared) == native,
        };
        // Q8_0's reciprocal differs by ISA. Require byte equality on the
        // fixed-grid/zero controls; compare other Mac cases only if their
        // actual encodings coincide. The asymmetric witness tests inequality.
        if !matches!(prepared.values, Values::Q8_0(_))
            || matches!(case, "dyadic_grid" | "q8_ties" | "zero_scale")
        {
            assert!(matches, "{dtype:?}/{case} activation bytes");
        }
        let up: f64 = fields[9].parse().unwrap();
        let raw_f64: f64 = fields[10].parse().unwrap();
        let deq_f64: f64 = fields[11].parse().unwrap();
        let raw = f64::from(dot_row(dtype, weights, &input).unwrap());
        let prep = f64::from(prepared.dot_row(weights).unwrap());
        assert!(up.is_finite() && raw.is_finite() && prep.is_finite());
        if case == "zero_scale" {
            assert_eq!([up, raw, prep], [0.0; 3]);
        }

        // Check against the independent C f64 sums. For these fixtures all
        // nonzero operands/results are normal and abs(original or decoded
        // activation) <= 5. A forward error bound for n f32 additions and
        // one product per term is gamma_(n+1) * sum(abs(terms)).
        let mut w = vec![0.0; n];
        decode_row(dtype, weights, &mut w).unwrap();
        let raw_deq_f64: f64 = w
            .iter()
            .zip(&input)
            .map(|(&w, &x)| f64::from(w) * f64::from(x))
            .sum();
        assert_eq!(raw_deq_f64, raw_f64, "{dtype:?}/{case} raw operands");
        let u = 0.5 * f64::from(f32::EPSILON);
        let nu = (n + 1) as f64 * u;
        let bound = nu / (1.0 - nu) * 5.0 * w.iter().map(|x| f64::from(x.abs())).sum::<f64>();
        assert!((raw - raw_f64).abs() <= bound, "{dtype:?}/{case} raw");
        if matches {
            assert!((prep - deq_f64).abs() <= bound, "{dtype:?}/{case} prepared");
            compared += 1;
            let errors = maxima.entry(dtype).or_default();
            errors[0] = errors[0].max((raw - up).abs());
            errors[1] = errors[1].max((prep - up).abs());
            errors[2] = errors[2].max((prep - deq_f64).abs());
        }
        println!("{dtype:?} {case} {raw:.9e} {prep:.9e} {up:.9e} {matches}");
    }
    assert_eq!(cases.lines().count(), 50);
    println!("{compared}/50 comparable (same activation bytes)");
    println!(
        "Max absolute errors (same activation bytes): dtype raw-vs-up prep-vs-up prep-vs-C-deq-f64"
    );
    for (dtype, [raw, prep, deq]) in maxima {
        println!("{dtype:?} {raw:.9e} {prep:.9e} {deq:.9e}");
    }
}
