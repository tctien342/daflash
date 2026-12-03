//! Runtime registry for prepared x86-64 projection kernels (KER-04).

mod expert;
pub(super) use expert::encode_q8_k_group;
mod iq2_s;
mod iq3_xxs;
mod iq4;
mod q2_q5;
mod q2_wave;
pub(super) use q2_wave::Operand as Q2Wave;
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
    f16c: bool,
    bmi2: bool,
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
                    "f16c" => isa.f16c = true,
                    "bmi2" => isa.bmi2 = true,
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
            f16c: self.f16c && other.f16c,
            bmi2: self.bmi2 && other.bmi2,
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
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
            };
            if !runtime.avx2 {
                return Self::default();
            }
            std::fs::read_to_string("/proc/cpuinfo")
                .map(|cpuinfo| runtime.intersect(Self::common_flags(&cpuinfo)))
                .unwrap_or_default()
        })
    }

    fn select_expert(self, dtype: DType) -> Option<Leaf> {
        if !self.avx2 {
            return None;
        }
        Some(Leaf::Packed(match dtype {
            DType::IQ2S if self.fma && self.f16c && self.bmi2 => iq2_s::iq2_s_expert_bmi2,
            DType::IQ2S if self.fma => iq2_s::iq2_s_expert,
            DType::IQ3XXS => iq3_xxs::iq3_xxs_expert,
            DType::IQ4NL if self.f16c => iq4::iq4_nl_expert_f16c,
            DType::IQ4XS if self.f16c => iq4::iq4_xs_expert_f16c,
            DType::IQ4NL => iq4::iq4_nl_expert,
            DType::IQ4XS => iq4::iq4_xs_expert,
            DType::Q2_0 if self.f16c => q2_q5::q2_0_expert_f16c,
            DType::Q5_0 if self.f16c => q2_q5::q5_0_expert_f16c,
            DType::Q2_0 => q2_q5::q2_0_expert,
            DType::Q5_0 => q2_q5::q5_0_expert,
            _ => return None,
        }))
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

pub(super) fn prepare_q2_wave(q8: &[u8]) -> Result<Option<Q2Wave>, super::ActivationError> {
    prepare_q2_wave_for(Isa::detect(), q8)
}

fn prepare_q2_wave_for(isa: Isa, q8: &[u8]) -> Result<Option<Q2Wave>, super::ActivationError> {
    if !isa.avx2 || !isa.f16c {
        return Ok(None);
    }
    // SAFETY: common ISA checked above; caller supplies complete Q8_0 pairs.
    unsafe { Q2Wave::prepare(q8) }
        .map(Some)
        .map_err(|_| super::ActivationError::Workspace {
            bytes: Q2Wave::workspace_bytes(q8.len()),
        })
}

pub(super) fn select(dtype: DType) -> Option<Leaf> {
    Isa::detect().select(dtype)
}

pub(super) fn select_expert(dtype: DType) -> Option<Leaf> {
    Isa::detect().select_expert(dtype)
}

pub(super) fn select_f32_high_words() -> Option<unsafe fn(&[u32], &[f32], &mut [f32])> {
    let isa = Isa::detect();
    (isa.avx2 && isa.fma).then_some(q8_bf16_f32::f32_high_words)
}

#[cfg(test)]
pub(super) fn select_masked(dtype: DType, avx2: bool, fma: bool) -> Option<Leaf> {
    Isa::detect()
        .intersect(Isa {
            avx2,
            fma,
            ..Isa::default()
        })
        .select(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q2_wave_operand_needs_both_avx2_and_f16c() {
        let isa = Isa::detect();
        for mask in [
            Isa {
                avx2: true,
                ..Isa::default()
            },
            Isa {
                f16c: true,
                ..Isa::default()
            },
        ] {
            assert!(
                prepare_q2_wave_for(isa.intersect(mask), &[0; 68])
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn select_requires_only_the_features_used_by_each_leaf() {
        let avx2 = Isa {
            avx2: true,
            ..Isa::default()
        };
        let fma = Isa {
            fma: true,
            ..Isa::default()
        };
        let both = Isa { fma: true, ..avx2 };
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
    fn routed_dispatch_checks_isa_and_does_not_select_dense_dtypes() {
        let avx2 = Isa {
            avx2: true,
            ..Isa::default()
        };
        let both = Isa { fma: true, ..avx2 };
        let broadwell = Isa { f16c: true, ..both };
        let bmi2 = Isa {
            bmi2: true,
            ..broadwell
        };
        let ptr = |isa: Isa, dtype| match isa.select_expert(dtype) {
            Some(Leaf::Packed(f)) => f as usize,
            _ => panic!("missing packed leaf for {dtype:?}"),
        };
        assert_eq!(ptr(broadwell, DType::IQ2S), iq2_s::iq2_s_expert as usize);
        assert_eq!(
            ptr(
                Isa {
                    f16c: false,
                    ..bmi2
                },
                DType::IQ2S
            ),
            iq2_s::iq2_s_expert as usize
        );
        assert_eq!(ptr(bmi2, DType::IQ2S), iq2_s::iq2_s_expert_bmi2 as usize);
        for (dtype, f16c_leaf, avx2_leaf) in [
            (
                DType::IQ4NL,
                iq4::iq4_nl_expert_f16c as usize,
                iq4::iq4_nl_expert as usize,
            ),
            (
                DType::IQ4XS,
                iq4::iq4_xs_expert_f16c as usize,
                iq4::iq4_xs_expert as usize,
            ),
            (
                DType::Q2_0,
                q2_q5::q2_0_expert_f16c as usize,
                q2_q5::q2_0_expert as usize,
            ),
            (
                DType::Q5_0,
                q2_q5::q5_0_expert_f16c as usize,
                q2_q5::q5_0_expert as usize,
            ),
        ] {
            assert_eq!(ptr(both, dtype), avx2_leaf);
            assert_eq!(ptr(broadwell, dtype), f16c_leaf);
            assert!(
                Isa {
                    avx2: false,
                    ..broadwell
                }
                .select_expert(dtype)
                .is_none()
            );
        }
        for dtype in [
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ4NL,
            DType::IQ4XS,
            DType::Q2_0,
            DType::Q5_0,
        ] {
            assert!(Isa::default().select_expert(dtype).is_none());
            assert_eq!(avx2.select_expert(dtype).is_some(), dtype != DType::IQ2S);
            assert!(matches!(both.select_expert(dtype), Some(Leaf::Packed(_))));
        }
        for dtype in [DType::F16, DType::F32, DType::BF16, DType::Q8_0, DType::Q6K] {
            assert!(both.select_expert(dtype).is_none());
        }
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
