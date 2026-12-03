//! A fresh, worker-local hybrid session behind the ordinary slot and text loop.

use super::{super::ChargedTarget, SessionError};
use crate::{
    cpu::{GpuMixerEval, QfnCpu, greedy, next_step_state_bytes, numa::CpuExecution},
    gpu_experts::{GpuExperts, HybridOptions},
    model::{END_OF_TEXT_ID, QfnConfig},
    pack::QfnPack,
    scheduler::{CpuByteBudget, CpuByteReservation},
};
use std::sync::Arc;

pub(super) struct Hybrid {
    options: HybridOptions,
    context: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Prefill {
    Scalar,
    Chunks(usize),
    Layer { prompt: usize, tile: usize },
}

impl Prefill {
    fn select(
        chunk: Option<usize>,
        layer_min: Option<usize>,
        prompt: usize,
        context: usize,
    ) -> Self {
        let Some(width) =
            chunk.filter(|_| (1..=GpuMixerEval::PREFILL_MAX_PROMPT).contains(&prompt))
        else {
            return Self::Scalar;
        };
        if prompt < context && layer_min.is_some_and(|min| prompt >= min) {
            Self::Layer { prompt, tile: 512 }
        } else {
            Self::Chunks(width)
        }
    }

    pub(super) fn width(self) -> Option<usize> {
        match self {
            Self::Scalar => None,
            Self::Chunks(width) | Self::Layer { tile: width, .. } => Some(width),
        }
    }

    pub(super) fn record(self, prompt: usize) {
        match self {
            Self::Chunks(width) => eprintln!("hybrid_prompt_prefill tokens={prompt} chunk={width}"),
            Self::Layer { tile, .. } => {
                eprintln!("hybrid_prompt_prefill tokens={prompt} layer_tile={tile}")
            }
            Self::Scalar => {}
        }
    }
}

impl Hybrid {
    pub(super) fn new(options: HybridOptions, context: usize) -> Self {
        Self { options, context }
    }

    pub(super) fn reserve(
        pack: &QfnPack,
        budget: &CpuByteBudget,
    ) -> Result<CpuByteReservation, SessionError> {
        let bytes =
            next_step_state_bytes(&pack.schema().config, 0).map_err(SessionError::Geometry)?;
        budget.try_reserve(bytes).map_err(SessionError::Budget)
    }

    pub(super) fn prefill(&self, prompt: usize) -> Prefill {
        Prefill::select(
            self.options.prefill(),
            self.options.layer_prefill_min(),
            prompt,
            self.context,
        )
    }

    pub(super) fn bind<'pack>(
        &self,
        pack: &'pack QfnPack,
        execution: Option<Arc<CpuExecution>>,
        permit: CpuByteReservation,
        prefill: Prefill,
    ) -> Result<Session<'pack>, String> {
        let graph = if let Prefill::Layer { prompt, tile } = prefill {
            Graph::Mixers(Box::new(GpuMixerEval::open_configured_layer_prefill(
                pack,
                self.context,
                &self.options,
                prompt,
                tile,
                execution,
            )?))
        } else if let Prefill::Chunks(width) = prefill {
            Graph::Mixers(Box::new(GpuMixerEval::open_configured_prefill(
                pack,
                self.context,
                &self.options,
                width,
                execution,
            )?))
        } else if self.options.has_mixers() || self.options.head().is_some() {
            Graph::Mixers(Box::new(GpuMixerEval::open_configured(
                pack,
                self.context,
                &self.options,
                execution,
            )?))
        } else {
            let cpu = match execution {
                Some(execution) => QfnCpu::with_execution(pack, execution),
                None => QfnCpu::new(pack),
            }
            .map_err(|error| error.to_string())?;
            Graph::Experts(Box::new((
                cpu,
                GpuExperts::open_configured(pack, &self.options)?,
            )))
        };
        Ok(Session {
            graph,
            config: &pack.schema().config,
            context: self.context,
            permit,
        })
    }

    pub(super) fn canary(
        &self,
        pack: &QfnPack,
        execution: Option<Arc<CpuExecution>>,
        budget: &CpuByteBudget,
    ) -> Result<(), String> {
        let permit = Self::reserve(pack, budget).map_err(|error| error.to_string())?;
        let prefill = self.prefill(1);
        let mut session = self.bind(pack, execution, permit, prefill)?;
        let row = if let Some(width) = prefill.width() {
            let (resumed, row) = session.prefill(&[END_OF_TEXT_ID], width)?;
            session = resumed;
            row
        } else {
            (&mut session).step(END_OF_TEXT_ID)?
        };
        if row.len() as u64 != pack.schema().config.vocab_size || greedy(&row).is_none() {
            return Err("hybrid startup canary did not return vocabulary logits".into());
        }
        session.finish()
    }
}

enum Graph<'a> {
    Mixers(Box<GpuMixerEval<'a>>),
    Experts(Box<(QfnCpu<'a>, GpuExperts<'a>)>),
}

pub(super) struct Session<'a> {
    // Drop the CUDA contexts and the CPU graph before returning their charge.
    graph: Graph<'a>,
    config: &'a QfnConfig,
    context: usize,
    permit: CpuByteReservation,
}

impl Session<'_> {
    /// Called under one synchronous slot grant. No logits or retained graph
    /// leave a cancelled grant, and no failed prompt is retried on this graph.
    pub(super) fn prefill(
        mut self,
        prompt: &[u32],
        width: usize,
    ) -> Result<(Self, Vec<f32>), String> {
        if prompt.is_empty() || prompt.len() > self.context {
            return Err("hybrid prompt is outside the serving context".into());
        }
        // QSA's compressed tail can shrink on a pooling boundary. Reserve
        // the high-water logical sequence-state charge across the prompt.
        let peak = (0..prompt.len() as u64)
            .try_fold(0, |peak, position| {
                next_step_state_bytes(self.config, position).map(|bytes| peak.max(bytes))
            })
            .map_err(|error| error.to_string())?;
        self.permit
            .try_grow_to(peak)
            .map_err(|error| error.to_string())?;
        let Graph::Mixers(graph) = self.graph else {
            return Err("dense hybrid serving requires the composed graph".into());
        };
        let (graph, logits) = (*graph).prefill_for_decode(prompt, width)?;
        if graph.position() != prompt.len() as u64 {
            return Err("hybrid prefill did not reach the prompt frontier".into());
        }
        self.graph = Graph::Mixers(Box::new(graph));
        Ok((self, logits))
    }

    pub(super) fn finish(self) -> Result<(), String> {
        match self.graph {
            Graph::Mixers(graph) => graph.finish(),
            Graph::Experts(graph) => graph.1.finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Prefill;

    #[test]
    fn prefill_plan_preserves_context_and_dense_bounds() {
        for min in [512, 1024] {
            let plan = |prompt, context| Prefill::select(Some(32), Some(min), prompt, context);
            assert_eq!(plan(1, 2048), Prefill::Chunks(32));
            assert_eq!(plan(min - 1, 4096), Prefill::Chunks(32));
            assert_eq!(plan(min, min), Prefill::Chunks(32));
            for prompt in [min, 2048] {
                assert_eq!(plan(prompt, 4096), Prefill::Layer { prompt, tile: 512 });
            }
            assert_eq!(plan(2049, 4096), Prefill::Scalar);
            assert_eq!(plan(0, 4096), Prefill::Scalar);
        }
        assert_eq!(Prefill::select(None, Some(512), 707, 2048), Prefill::Scalar);
        assert_eq!(
            Prefill::select(Some(64), None, 1035, 2048),
            Prefill::Chunks(64)
        );
    }
}

impl ChargedTarget for &mut Session<'_> {
    type Error = String;

    fn position(&self) -> u64 {
        match &self.graph {
            Graph::Mixers(graph) => graph.position(),
            Graph::Experts(graph) => graph.0.position(),
        }
    }

    fn step(&mut self, id: u32) -> Result<Vec<f32>, String> {
        let position = self.position();
        if position >= self.context as u64 {
            return Err("hybrid context limit reached".into());
        }
        let bytes =
            next_step_state_bytes(self.config, position).map_err(|error| error.to_string())?;
        self.permit
            .try_grow_to(bytes)
            .map_err(|error| error.to_string())?;
        match &mut self.graph {
            Graph::Mixers(graph) => graph.step(id),
            Graph::Experts(graph) => {
                let (cpu, experts) = graph.as_mut();
                cpu.step_with_gpu_experts(id, experts)
            }
        }
        .map_err(|error| error.to_string())
    }
}
