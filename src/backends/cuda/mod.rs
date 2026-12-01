//! Eval-owned CUDA sessions. The CPU graph supplies routing, QSA selection,
//! and the token commit frontier; device owners keep their own allocations.

// M2–M5 fixture-only entry points still live in this source but are not
// invoked by the eval session.
#[allow(dead_code)]
mod q5_plane;
#[cfg(test)]
mod qsa_qualification;
mod residency;

use self::{
    q5_plane::{FfnDevice, FfnExpert},
    residency::{EXPERTS, Residency},
};
use crate::{loader::TensorView, manifest::DType, pack::QfnPack};
use std::path::Path;

pub(crate) use q5_plane::{QsaDevice, QsaKernel};

pub(crate) const QSA_LAYER: usize = 3;

pub(crate) fn open_qsa(
    pack: &QfnPack,
    cubin: &Path,
    tokens: usize,
    kernel: QsaKernel,
) -> Result<QsaDevice, String> {
    use crate::model::Attention;
    let config = &pack.schema().config;
    let q = &config.qsa;
    if config.layers.get(QSA_LAYER)
        != Some(&Attention::Qsa {
            compression_ratio: 4,
        })
        || (
            q.head_count,
            q.kv_head_count,
            q.key_width,
            q.value_width,
            q.indexer_top_k,
        ) != (24, 2, 256, 256, 2048)
        || tokens == 0
        || tokens as u64 > config.context_length
    {
        return Err("unsupported layer-3 GPU QSA geometry or token capacity".into());
    }
    let uuids = q5_plane::discover()?;
    let [uuid] = uuids.as_slice() else {
        return Err(
            "GPU QSA eval requires exactly one visible SM120 device; set CUDA_VISIBLE_DEVICES"
                .into(),
        );
    };
    let qsa = QsaDevice::open(cubin, *uuid, tokens, kernel)?;
    let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    println!("gpu_qsa layer={QSA_LAYER} uuid={uuid} preset={kernel:?}");
    Ok(qsa)
}

pub(crate) fn finish_qsa(device: QsaDevice) -> Result<(), String> {
    let s = device.stats();
    println!(
        "gpu_qsa layer={QSA_LAYER} committed={} launches={} kv_h2d_bytes={} h2d_bytes={} d2h_bytes={} kv_capacity_bytes={} scratch_bytes={}",
        device.committed(),
        s.launches,
        s.kv_h2d_bytes,
        s.h2d_bytes,
        s.d2h_bytes,
        s.kv_capacity_bytes,
        s.scratch_bytes,
    );
    device.close()
}

const WIDTH: usize = 2560;
const HIDDEN: usize = 640;

/// One immutable, verified set of weights. The session is bound to the pack
/// that supplied the CPU graph; no CUDA pointer aliases an mmap view.
pub struct GpuExperts<'pack> {
    pack: &'pack QfnPack,
    layers: Vec<(ExpertBank, ExpertBank)>,
    cache: Residency,
}

struct ExpertBank {
    gate: TensorView,
    up: TensorView,
    down: TensorView,
    gate_bytes: usize,
    down_bytes: usize,
}

impl ExpertBank {
    fn bind(pack: &QfnPack, layer: usize, shared: bool) -> Result<Self, String> {
        let tensor = |kind: &str| {
            let suffix = if shared { "shexp" } else { "exps" };
            let name = format!("blk.{layer}.ffn_{kind}_{suffix}.weight");
            pack.tensor(&name).ok_or_else(|| format!("missing {name}"))
        };
        let (gate, up, down) = (tensor("gate")?, tensor("up")?, tensor("down")?);
        let extent = |view: &TensorView, width: usize, rows: usize| {
            let info = view.info();
            let shape = if shared {
                vec![width as u64, rows as u64]
            } else {
                vec![width as u64, rows as u64, EXPERTS as u64]
            };
            let planes = if shared { 1 } else { EXPERTS };
            info.dtype
                .row_bytes(width as u64)
                .and_then(|n| n.checked_mul(rows))
                .filter(|&n| {
                    info.shape == shape && n.checked_mul(planes) == Some(view.bytes().len())
                })
                .ok_or_else(|| format!("invalid packed extent for {}", info.name))
        };
        let gate_bytes = extent(&gate, WIDTH, HIDDEN)?;
        let down_bytes = extent(&down, HIDDEN, WIDTH)?;
        let (gate_type, down_type) = (gate.info().dtype, down.info().dtype);
        let types_ok = if shared {
            matches!(gate_type, DType::Q6K | DType::Q8_0) && down_type == DType::Q8_0
        } else {
            matches!(gate_type, DType::IQ2S | DType::IQ3XXS | DType::IQ4XS)
                && matches!(down_type, DType::Q2_0 | DType::IQ4NL | DType::Q5_0)
        };
        if !types_ok || up.info().dtype != gate_type || extent(&up, WIDTH, HIDDEN)? != gate_bytes {
            return Err(format!("unsupported CUDA expert types at layer {layer}"));
        }
        FfnDevice::expert_bytes(gate_type, down_type)?;
        Ok(Self {
            gate,
            up,
            down,
            gate_bytes,
            down_bytes,
        })
    }

    fn planes(&self, expert: usize) -> Option<FfnExpert<'_>> {
        let gate = expert.checked_mul(self.gate_bytes)?;
        let down = expert.checked_mul(self.down_bytes)?;
        Some(FfnExpert {
            gate: self
                .gate
                .bytes()
                .get(gate..gate.checked_add(self.gate_bytes)?)?,
            up: self
                .up
                .bytes()
                .get(gate..gate.checked_add(self.gate_bytes)?)?,
            down: self
                .down
                .bytes()
                .get(down..down.checked_add(self.down_bytes)?)?,
        })
    }
}

impl<'pack> GpuExperts<'pack> {
    /// Load CUDA only on explicit opt-in. One failed device does not disable
    /// another; absence of every supported device is an explicit setup error.
    pub fn open(pack: &'pack QfnPack, cubin: &Path) -> Result<Self, String> {
        let layers = (0..pack.schema().config.layers.len())
            .map(|layer| {
                Ok((
                    ExpertBank::bind(pack, layer, false)?,
                    ExpertBank::bind(pack, layer, true)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let uuids = FfnDevice::discover()?;
        let cards = std::array::from_fn(|i| {
            let uuid = *uuids.get(i)?;
            match FfnDevice::open(cubin, uuid) {
                Ok(card) => {
                    let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
                    eprintln!(
                        "gpu_experts card={i} uuid={uuid} budget_bytes={}",
                        card.memory().budget
                    );
                    Some(card)
                }
                Err(error) => {
                    eprintln!("gpu_experts card={i} unavailable: {error}");
                    None
                }
            }
        });
        if cards.iter().all(Option::is_none) {
            return Err(
                "--gpu-experts requires a usable CUDA SM120 device and expert cubin".into(),
            );
        }
        Ok(Self {
            pack,
            layers,
            cache: Residency::new(cards, None),
        })
    }

    pub(crate) fn pack(&self) -> &QfnPack {
        self.pack
    }

    pub(crate) fn routed(&mut self, layer: usize, id: usize, x: &[f32]) -> Option<Vec<f32>> {
        let bank = &self.layers.get(layer)?.0;
        self.cache.project(
            layer,
            id,
            bank.gate.info().dtype,
            bank.down.info().dtype,
            bank.planes(id)?,
            x,
        )
    }

    pub(crate) fn shared(&mut self, layer: usize, x: &[f32]) -> Option<Vec<f32>> {
        let bank = &self.layers.get(layer)?.1;
        self.cache.project(
            layer,
            EXPERTS,
            bank.gate.info().dtype,
            bank.down.info().dtype,
            bank.planes(0)?,
            x,
        )
    }

    pub(crate) fn combine(&mut self, layer: usize, rows: &[(f32, Vec<f32>)]) -> Option<Vec<f32>> {
        self.cache.combine(layer, rows)
    }

    /// Emit counters before the eval context is destroyed; byte peaks refer to
    /// the cache over its initial post-setup device allocation.
    pub fn finish(self) -> Result<(), String> {
        for (index, card) in self.cache.stats().into_iter().enumerate() {
            if let Some(mem) = card.memory {
                println!(
                    "gpu_experts card={index} requests={} hits={} misses={} evictions={} gpu_errors={} unavailable={} weight_upload_bytes={} peak_bytes={} budget_bytes={} initial_free_bytes={} min_free_bytes={}",
                    card.requests,
                    card.hits,
                    card.misses,
                    card.evictions,
                    card.gpu_errors,
                    card.unavailable,
                    mem.weight_upload_bytes,
                    mem.peak,
                    mem.budget,
                    mem.initial_free,
                    mem.min_free
                );
            }
        }
        self.cache.close()
    }
}
