//! Bind packed GGUF projections to the CPU QSA and GDN token mixers.
use crate::model::QfnConfig;
use std::sync::Arc;

use super::{
    CpuError, finite,
    gdn::{GdnInput, GdnParams, GdnState},
    numa::CpuExecution,
    packed::{Binding, Packed},
    qsa::{QsaInput, QsaParams, QsaState, QsaUpdate},
};

pub(super) struct Gdn {
    params: GdnParams,
    execution: Option<Arc<CpuExecution>>,
    qkv: Packed,
    z: Packed,
    alpha: Packed,
    beta: Packed,
    out: Packed,
    dt: Vec<f32>,
    a: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
}

impl Gdn {
    pub(super) fn load(
        source: Binding<'_>,
        layer: usize,
        cfg: &QfnConfig,
    ) -> Result<Self, CpuError> {
        let cfg_gdn = &cfg.gdn;
        let embd = cfg.embedding_width as usize;
        let params = GdnParams {
            width: cfg_gdn.state_size as usize,
            key_heads: cfg_gdn.group_count as usize,
            value_heads: cfg_gdn.time_step_rank as usize,
            kernel: cfg_gdn.conv_kernel as usize,
            epsilon: cfg.rms_epsilon as f32,
        };
        let v = cfg_gdn.inner_size as usize;
        let conv_channels = cfg_gdn.conv_width as usize;
        if v != params.width * params.value_heads
            || conv_channels != 2 * params.width * params.key_heads + v
        {
            return Err(CpuError::Graph("inconsistent GDN projection geometry"));
        }
        let load =
            |suffix, dims: &[usize]| Packed::bind(source, &format!("blk.{layer}.{suffix}"), dims);
        Ok(Self {
            execution: source.execution.cloned(),
            qkv: load("attn_qkv.weight", &[embd, conv_channels])?,
            z: load("attn_gate.weight", &[embd, v])?,
            alpha: load("ssm_alpha.weight", &[embd, params.value_heads])?,
            beta: load("ssm_beta.weight", &[embd, params.value_heads])?,
            out: load("ssm_out.weight", &[v, embd])?,
            dt: load("ssm_dt.bias", &[params.value_heads])?.decode()?,
            a: load("ssm_a", &[params.value_heads])?.decode()?,
            conv: load("ssm_conv1d.weight", &[params.kernel, conv_channels])?.decode()?,
            norm: load("ssm_norm.weight", &[params.width])?.decode()?,
            params,
        })
    }

    pub(super) fn state(&self) -> Result<GdnState, CpuError> {
        GdnState::new(&self.params).map_err(CpuError::Graph)
    }

    pub(super) fn prepare(
        &self,
        state: &GdnState,
        x: &[f32],
    ) -> Result<(Vec<f32>, GdnState), CpuError> {
        let qkv = self.qkv.mv(x)?;
        let z = self.z.mv(x)?;
        let alpha = self.alpha.mv(x)?;
        let beta = self.beta.mv(x)?;
        for values in [&qkv, &z, &alpha, &beta] {
            finite(values, "GDN projection")?;
        }
        let (y, next) = state
            .prepare_on(
                &self.params,
                GdnInput {
                    qkv: &qkv,
                    z: &z,
                    alpha: &alpha,
                    beta: &beta,
                    dt: &self.dt,
                    a: &self.a,
                    conv: &self.conv,
                    norm: &self.norm,
                },
                self.execution.as_deref(),
            )
            .map_err(CpuError::Gdn)?;
        Ok((self.out.mv(&y)?, next))
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "qsa_full_qualification.rs"]
pub(super) mod qsa_full_qualification;

pub(super) struct Qsa {
    params: QsaParams,
    sections: [u64; 3],
    q: Packed,
    k: Packed,
    v: Packed,
    output: Packed,
    index_q: Packed,
    index_k: Packed,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_norm: Vec<f32>,
    index_k_norm: Vec<f32>,
}

impl Qsa {
    pub(super) fn load(
        source: Binding<'_>,
        layer: usize,
        cfg: &QfnConfig,
        pool: usize,
    ) -> Result<Self, CpuError> {
        let c = &cfg.qsa;
        // At text positions the first three IMRoPE coordinates are identical.
        // Nonempty fourth sections would need a distinct frequency path.
        if c.key_width != c.value_width
            || c.rope_sections[3] != 0
            || c.rope_sections.iter().sum::<u64>() * 2 != c.rope_dimensions
        {
            return Err(CpuError::Graph(
                "unsupported QSA head or text IMRoPE geometry",
            ));
        }
        let p = QsaParams {
            head_width: c.key_width as usize,
            query_heads: c.head_count as usize,
            kv_heads: c.kv_head_count as usize,
            index_width: c.indexer_key_width as usize,
            index_heads: c.indexer_head_count as usize,
            top_k: c.indexer_top_k as usize,
            pool,
            rotate: c.rope_dimensions as usize,
            frequency_base: c.rope_base as f32,
            epsilon: cfg.rms_epsilon as f32,
        };
        let embd = cfg.embedding_width as usize;
        let load = |suffix, dims: &[usize]| {
            Packed::bind(source, &format!("blk.{layer}.{suffix}.weight"), dims)
        };
        let q = p.query_heads * p.head_width;
        let kv = p.kv_heads * p.head_width;
        Ok(Self {
            q: load("attn_q", &[embd, 2 * q])?,
            k: load("attn_k", &[embd, kv])?,
            v: load("attn_v", &[embd, kv])?,
            output: load("attn_output", &[q, embd])?,
            index_q: load("indexer.q_proj", &[embd, p.index_width * p.index_heads])?,
            index_k: load("indexer.k_proj", &[embd, p.index_width])?,
            q_norm: load("attn_q_norm", &[p.head_width])?.decode()?,
            k_norm: load("attn_k_norm", &[p.head_width])?.decode()?,
            index_q_norm: load("indexer.q_norm", &[p.index_width])?.decode()?,
            index_k_norm: load("indexer.k_norm", &[p.index_width])?.decode()?,
            params: p,
            sections: [c.rope_sections[0], c.rope_sections[1], c.rope_sections[2]],
        })
    }

    pub(super) fn prepare(
        &self,
        state: &mut QsaState,
        x: &[f32],
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] device: Option<(
            usize,
            &mut crate::gpu_experts::QsaDevice,
        )>,
    ) -> Result<(Vec<f32>, QsaUpdate), CpuError> {
        let inputs = self.project(x)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let (y, delta) = match device {
            Some((layer, device)) => state.prepare_device(&self.params, inputs, layer, device),
            None => state.prepare(&self.params, inputs).map_err(CpuError::Qsa),
        }?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let (y, delta) = state.prepare(&self.params, inputs).map_err(CpuError::Qsa)?;
        Ok((self.output.mv(&y)?, delta))
    }

    pub(super) fn prepare_media(
        &self,
        state: &mut QsaState,
        x: &[f32],
        axes: [u32; 3],
    ) -> Result<(Vec<f32>, QsaUpdate), CpuError> {
        let pairs = self.params.rotate as u64 / 2;
        if self.sections != [pairs.div_ceil(3), (pairs + 1) / 3, pairs / 3] {
            return Err(CpuError::Graph("unsupported image IMRoPE sections"));
        }
        let (y, delta) = state
            .prepare_at(&self.params, self.project(x)?, Some((axes, self.sections)))
            .map_err(CpuError::Qsa)?;
        Ok((self.output.mv(&y)?, delta))
    }

    fn project(&self, x: &[f32]) -> Result<QsaInput<'_>, CpuError> {
        Ok(self.projected_input([
            self.q.mv(x)?,
            self.k.mv(x)?,
            self.v.mv(x)?,
            self.index_q.mv(x)?,
            self.index_k.mv(x)?,
        ]))
    }

    pub(super) fn projected_input(
        &self,
        [q_gate, key, value, index_query, index_key]: [Vec<f32>; 5],
    ) -> QsaInput<'_> {
        QsaInput {
            q_gate,
            key,
            value,
            index_query,
            index_key,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            index_q_norm: &self.index_q_norm,
            index_k_norm: &self.index_k_norm,
        }
    }
}
