//! Runtime registry for prepared x86-64 projection kernels (KER-04).

mod iq2_s;
mod iq3_xxs;
mod iq4;
mod q2_q5;
mod q6_k;
mod q8_bf16_f32;

use crate::manifest::DType;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub(super) enum Leaf {
    Packed(unsafe fn(&[u8], &[u8]) -> f32),
    Float(unsafe fn(&[u8], &[f32]) -> f32),
}

#[derive(Clone, Copy, Debug, Default)]
struct Isa {
    avx2: bool,
    fma: bool,
}

impl Isa {
    fn common_flags(cpuinfo: &str) -> Self {
        let mut common = None;
        for cpu in cpuinfo.split("\n\n").filter(|cpu| !cpu.trim().is_empty()) {
            let Some(flags) = cpu.lines().find_map(|line| {
                let (field, flags) = line.split_once(':')?;
                (field.trim() == "flags").then_some(flags)
            }) else {
                return Self::default();
            };
            let mut isa = Self::default();
            for flag in flags.split_ascii_whitespace() {
                match flag {
                    "avx2" => isa.avx2 = true,
                    "fma" => isa.fma = true,
                    _ => {}
                }
            }
            common = Some(common.map_or(isa, |other: Self| other.intersect(isa)));
        }
        common.unwrap_or_default()
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            avx2: self.avx2 && other.avx2,
            fma: self.fma && other.fma,
        }
    }

    fn detect() -> Self {
        static ISA: OnceLock<Isa> = OnceLock::new();
        *ISA.get_or_init(|| {
            // Runtime detection covers CPU and OS vector state. Prepared rows
            // can then move to pool workers, so require the flags across the
            // online CPUs visible in the Linux host as well. A missing report
            // fails closed. A live guest ISA/topology change requires restart.
            let runtime = Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
            };
            if !runtime.avx2 {
                return Self::default();
            }
            std::fs::read_to_string("/proc/cpuinfo")
                .map(|cpuinfo| runtime.intersect(Self::common_flags(&cpuinfo)))
                .unwrap_or_default()
        })
    }

    fn select(self, dtype: DType) -> Option<Leaf> {
        if !self.avx2 {
            return None;
        }
        Some(match dtype {
            DType::IQ2S => Leaf::Packed(iq2_s::iq2_s),
            DType::IQ3XXS => Leaf::Packed(iq3_xxs::iq3_xxs),
            DType::IQ4NL => Leaf::Packed(iq4::iq4_nl),
            DType::IQ4XS => Leaf::Packed(iq4::iq4_xs),
            DType::Q2_0 => Leaf::Packed(q2_q5::q2_0),
            DType::Q5_0 => Leaf::Packed(q2_q5::q5_0),
            DType::BF16 => Leaf::Packed(q8_bf16_f32::bf16),
            DType::Q6K if self.fma => Leaf::Packed(q6_k::q6_k),
            DType::Q8_0 if self.fma => Leaf::Packed(q8_bf16_f32::q8_0),
            DType::F32 if self.fma => Leaf::Float(q8_bf16_f32::f32),
            _ => return None,
        })
    }
}

/// AVX2 is available throughout the online CPU set, including pool workers.
pub(crate) fn avx2_available() -> bool {
    Isa::detect().avx2
}

pub(super) fn select(dtype: DType) -> Option<Leaf> {
    Isa::detect().select(dtype)
}

#[cfg(test)]
pub(super) fn select_masked(dtype: DType, avx2: bool, fma: bool) -> Option<Leaf> {
    Isa::detect().intersect(Isa { avx2, fma }).select(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_requires_only_the_features_used_by_each_leaf() {
        let avx2 = Isa {
            avx2: true,
            fma: false,
        };
        let fma = Isa {
            avx2: false,
            fma: true,
        };
        let both = Isa {
            avx2: true,
            fma: true,
        };
        for dtype in [
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ4NL,
            DType::IQ4XS,
            DType::Q2_0,
            DType::Q5_0,
            DType::BF16,
        ] {
            assert!(matches!(avx2.select(dtype), Some(Leaf::Packed(_))));
            assert!(fma.select(dtype).is_none());
        }
        for dtype in [DType::F32, DType::Q8_0, DType::Q6K] {
            assert!(avx2.select(dtype).is_none());
            assert!(fma.select(dtype).is_none());
            assert!(both.select(dtype).is_some());
        }
        assert!(both.select(DType::F16).is_none());
    }

    #[test]
    #[ignore = "requires the original-pack routed down fixtures"]
    fn routed_down_rows_match_prepared_scalar_and_gcc() {
        use crate::kernels::{activation::simd_entries, prepare_projection_input};
        use std::path::PathBuf;

        const WIDTH: usize = 640;
        const ROWS: usize = 2560;
        const PLANES: usize = 10;
        assert!(select(DType::Q2_0).is_some(), "requires AVX2");
        for (label, var, dtype) in [
            ("L8_expert_down", "DAFLASH_Q2_CASES", DType::Q2_0),
            ("L1_expert_down", "DAFLASH_Q5_CASES", DType::Q5_0),
        ] {
            let root = PathBuf::from(std::env::var_os(var).expect(var));
            let read = |suffix| std::fs::read(root.join(format!("{label}.{suffix}.bin"))).unwrap();
            let floats = |bytes: Vec<u8>, count| {
                assert_eq!(bytes.len(), count * 4);
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let weights = read("w");
            let inputs = floats(read("x"), WIDTH * PLANES);
            let reference = floats(read("y"), ROWS * PLANES);
            let stride = dtype.row_bytes(WIDTH as u64).unwrap();
            assert_eq!(weights.len(), PLANES * ROWS * stride);
            let mut worst = 0.0f64;
            let entries_before = simd_entries();
            for plane in 0..PLANES {
                let prepared =
                    prepare_projection_input(dtype, &inputs[plane * WIDTH..(plane + 1) * WIDTH])
                        .unwrap();
                let weights = &weights[plane * ROWS * stride..(plane + 1) * ROWS * stride];
                let reference = &reference[plane * ROWS..(plane + 1) * ROWS];
                let mut error = 0.0;
                let mut norm = 0.0;
                for (index, (row, &oracle)) in
                    weights.chunks_exact(stride).zip(reference).enumerate()
                {
                    let scalar = prepared.dot_row_scalar(row).unwrap();
                    let got = prepared.dot_row(row).unwrap();
                    assert!(
                        got.is_finite() && oracle.is_finite(),
                        "{label} plane {plane} row {index}"
                    );
                    assert_eq!(
                        got.to_bits(),
                        scalar.to_bits(),
                        "{label} plane {plane} row {index}"
                    );
                    let oracle = f64::from(oracle);
                    error += (f64::from(got) - oracle).powi(2);
                    norm += oracle.powi(2);
                }
                assert!(norm > 0.0);
                let rel_l2 = (error / norm).sqrt();
                assert!(rel_l2 <= 1e-5, "{label} plane {plane}: {rel_l2:e}");
                worst = worst.max(rel_l2);
            }
            let entries = simd_entries() - entries_before;
            assert_eq!(entries, ROWS * PLANES, "{label} SIMD entries");
            println!(
                "{label} {dtype:?}: {entries} dispatched rows bit-equal to scalar, max GCC rel-L2 {worst:e}"
            );
        }
    }

    #[test]
    fn common_flags_intersect_online_cpus_and_fail_closed_without_flags() {
        let isa = Isa::common_flags("processor: 0\nflags: avx2 fma\n\nprocessor: 1\nflags: avx2\n");
        assert!(isa.avx2 && !isa.fma);
        for report in [
            "",
            "processor: 0\nflags: avx2 fma\n\nprocessor: 1\n",
            "flags: noavx2 fma\n",
        ] {
            assert!(!Isa::common_flags(report).avx2);
        }
    }
}
