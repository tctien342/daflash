//! CPU preparation for one routed bank and one shared bank of a layer.

use super::q5_plane::{ActivationFormat, ExpertInput};
use crate::{
    cpu::silu,
    kernels::{PreparedInput, PreparedQ8, prepare_projection_input},
    manifest::DType,
};

pub(super) struct LayerInput<'a> {
    x: &'a [f32],
    prepared: bool,
    routed: Option<PreparedInput<'a>>,
    shared: Option<PreparedInput<'a>>,
    same_format: bool,
}

impl<'a> LayerInput<'a> {
    pub(super) fn new(x: &'a [f32], routed: DType, shared: DType, prepared: bool) -> Self {
        let same_format = ActivationFormat::of(routed) == ActivationFormat::of(shared);
        let routed_input = prepared
            .then(|| prepare_projection_input(routed, x).ok())
            .flatten();
        let shared_input = (prepared && !same_format)
            .then(|| prepare_projection_input(shared, x).ok())
            .flatten();
        Self {
            x,
            prepared,
            routed: routed_input,
            shared: shared_input,
            same_format,
        }
    }

    pub(super) fn operand(&self, shared: bool) -> Option<ExpertInput<'_>> {
        if !self.prepared {
            return Some(ExpertInput::Raw(self.x));
        }
        let p = if shared && !self.same_format {
            &self.shared
        } else {
            &self.routed
        };
        let (format, width, gate) = unpack(p.as_ref()?.q8_blocks()?);
        Some(ExpertInput::Prepared {
            format,
            width,
            gate,
            prepare_down,
        })
    }
}

fn unpack(input: PreparedQ8<'_>) -> (ActivationFormat, usize, &[u8]) {
    match input {
        PreparedQ8::Q8_0 { width, bytes } => (ActivationFormat::Q8, width, bytes),
        PreparedQ8::Q8K { width, bytes } => (ActivationFormat::Q8K, width, bytes),
    }
}

fn prepare_down(dtype: DType, gate: &[f32], up: &[f32]) -> Result<Vec<u8>, String> {
    let activated: Vec<_> = gate.iter().zip(up).map(|(&g, &u)| u * silu(g)).collect();
    let prepared = prepare_projection_input(dtype, &activated).map_err(|e| e.to_string())?;
    let (format, width, bytes) = unpack(prepared.q8_blocks().ok_or("expected Q8 down operand")?);
    if ActivationFormat::of(dtype) != Some(format) || width != gate.len() {
        return Err("wrong prepared down format or width".into());
    }
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_representation_reuses_one_cpu_encoding() {
        let x = [0.125; 2560];
        let input = LayerInput::new(&x, DType::IQ2S, DType::Q6K, true);
        let ExpertInput::Prepared { gate: a, .. } = input.operand(false).unwrap() else {
            panic!()
        };
        let ExpertInput::Prepared { gate: b, .. } = input.operand(true).unwrap() else {
            panic!()
        };
        assert_eq!(a.len(), 2920);
        assert!(std::ptr::eq(a, b));
        let mixed = LayerInput::new(&x, DType::IQ2S, DType::Q8_0, true);
        let ExpertInput::Prepared { format, gate, .. } = mixed.operand(true).unwrap() else {
            panic!()
        };
        assert_eq!(format, ActivationFormat::Q8);
        assert_eq!(gate.len(), 2720);
    }
}
