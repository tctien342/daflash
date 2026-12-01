//! MOD-04 / DEV-02: scalar executor for the authenticated MoE v1 development fixture.
//! The B2.1 p2 copy carries bound-plan provenance, not checkpoint authority.
//! Serving owns admission, the slot grant, the prefix and output publication.

use std::{fmt, sync::Arc};

use crate::{
    manifest::DType,
    model::{FamilyKind, OutputToken, SchemaValidatedFamilyPlan},
    request::Message,
};

const HIDDEN: usize = 4;
const HEAD: usize = 2;
const EXPERT_WIDTH: usize = 2;
const EXPERTS: usize = 3;
const TOP: usize = 2;
const CONTEXT: usize = SchemaValidatedFamilyPlan::MOE_V1_CONTEXT;
const VOCAB: usize = SchemaValidatedFamilyPlan::MOE_V1_VOCABULARY;
const KV_WIDTH: usize = 2 * HEAD;
const KV_BYTES: usize = size_of::<[f32; KV_WIDTH]>();
const P2_ROWS: usize = 2;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MoeError {
    UnsupportedFamily,
    Tensor {
        revision: String,
        name: &'static str,
        reason: &'static str,
    },
    Render(&'static str),
    InvalidToken(u32),
    ContextFull,
    StateSize,
    InvalidP2Position {
        position: u64,
    },
    P2PlanMismatch,
    Allocation(&'static str),
    NonFinite(&'static str),
}

impl fmt::Display for MoeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFamily => f.write_str("MoE v1 cannot bind a different family"),
            Self::Tensor {
                revision,
                name,
                reason,
            } => {
                write!(f, "MoE v1 revision {revision}: tensor {name}: {reason}")
            }
            Self::Render(reason) => f.write_str(reason),
            Self::InvalidToken(id) => write!(f, "MoE v1 cannot consume token {id}"),
            Self::ContextFull => write!(f, "MoE v1 native context limit is {CONTEXT}"),
            Self::StateSize => f.write_str("MoE v1 KV state size overflow"),
            Self::InvalidP2Position { position } => {
                write!(f, "MoE v1 p2 seal requires position 2, got {position}")
            }
            Self::P2PlanMismatch => f.write_str("MoE v1 p2 seal belongs to a different bound plan"),
            Self::Allocation(subject) => write!(f, "MoE v1 {subject} allocation failed"),
            Self::NonFinite(subject) => write!(f, "MoE v1 non-finite {subject}"),
        }
    }
}

/// Holds the same authenticated plan used for schema checking. Short-lived
/// tensor loans are taken from this plan without owning or reopening a mapping.
#[derive(Debug)]
pub(crate) struct BoundMoeV1 {
    plan: SchemaValidatedFamilyPlan,
}

impl BoundMoeV1 {
    pub(crate) fn bind(plan: SchemaValidatedFamilyPlan) -> Result<Self, MoeError> {
        if plan.family() != FamilyKind::SyntheticMoeV1 {
            return Err(MoeError::UnsupportedFamily);
        }
        // The fixed v1 schema selects the executable operations below. Verify
        // every operand of that implementation before handing off the binder.
        Weights::borrow(&plan)?;
        Ok(Self { plan })
    }

    pub(crate) fn revision_id(&self) -> &str {
        self.plan.revision_id()
    }

    pub(crate) fn first_step_state_bytes(&self) -> usize {
        KV_BYTES
    }

    pub(crate) fn native_context(&self) -> usize {
        CONTEXT
    }

    pub(crate) fn vocabulary_size(&self) -> u64 {
        VOCAB as u64
    }

    pub(crate) fn canary_id(&self) -> u32 {
        SchemaValidatedFamilyPlan::MOE_V1_CANARY
    }

    pub(crate) fn render(&self, messages: &[Message]) -> Result<Vec<u32>, MoeError> {
        SchemaValidatedFamilyPlan::moe_v1_render(messages).map_err(MoeError::Render)
    }

    pub(crate) fn select(&self, logits: &[f32]) -> Option<u32> {
        SchemaValidatedFamilyPlan::moe_v1_select(logits)
    }

    pub(crate) fn classify(&self, id: u32) -> Option<OutputToken> {
        SchemaValidatedFamilyPlan::moe_v1_classify(id)
    }

    pub(crate) fn text_bytes(&self, id: u32) -> Option<&'static [u8]> {
        SchemaValidatedFamilyPlan::moe_v1_text_bytes(id)
    }
}

/// Immutable copy of exactly two KV rows from a live MoE v1 session.
/// The worker pairs it with its separately charged prefix and seal reservation.
pub(crate) struct MoeKvP2 {
    rows: [[f32; KV_WIDTH]; P2_ROWS],
    bound: Arc<BoundMoeV1>,
}

impl MoeKvP2 {
    /// Borrow the copied rows without exporting mutable state or a plan handle.
    pub(crate) fn kv_rows(&self) -> &[[f32; KV_WIDTH]; P2_ROWS] {
        &self.rows
    }

    /// Check the already-bound plan and borrowed p2 rows without allocating.
    /// The private row type fixes the two-row extent and K0/K1/V0/V1 layout.
    pub(crate) fn precheck<'a>(
        &'a self,
        bound: &'a Arc<BoundMoeV1>,
    ) -> Result<CheckedMoeP2<'a>, MoeError> {
        if !Arc::ptr_eq(bound, &self.bound) {
            return Err(MoeError::P2PlanMismatch);
        }
        check_p2_rows(&self.rows)?;
        Ok(CheckedMoeP2 {
            rows: &self.rows,
            bound,
        })
    }
}

/// A validated operand borrowed from the seal and already-bound plan, not a
/// slot grant or byte permit. Neither borrow escapes into the restored session.
pub(crate) struct CheckedMoeP2<'a> {
    rows: &'a [[f32; KV_WIDTH]; P2_ROWS],
    bound: &'a Arc<BoundMoeV1>,
}

impl CheckedMoeP2<'_> {
    /// The worker must already hold the three-row logical reservation. The
    /// third row is capacity for the next step, not part of the p2 frontier.
    pub(crate) fn materialize(self) -> Result<MoeSession, MoeError> {
        let kv = self.copy_rows(P2_ROWS + 1)?;
        Ok(MoeSession {
            kv,
            bound: Arc::clone(self.bound),
        })
    }

    fn copy_rows(&self, capacity: usize) -> Result<Vec<[f32; KV_WIDTH]>, MoeError> {
        let mut kv = Vec::new();
        kv.try_reserve_exact(capacity)
            .map_err(|_| MoeError::Allocation("restored p2 KV"))?;
        kv.extend_from_slice(self.rows);
        Ok(kv)
    }
}

/// One move-only sequence. The worker enforces the debit/grant before calling
/// step and keeps its own plan guard through destruction of the state permit.
/// The row vector is the only sequence-state payload; its length is the position.
pub(crate) struct MoeSession {
    kv: Vec<[f32; KV_WIDTH]>,
    bound: Arc<BoundMoeV1>,
}

impl MoeSession {
    pub(crate) fn new(bound: Arc<BoundMoeV1>) -> Self {
        Self {
            kv: Vec::new(),
            bound,
        }
    }

    /// Copy the exact p2 frontier after the serving owner has reserved the seal.
    pub(crate) fn seal_p2(&self) -> Result<MoeKvP2, MoeError> {
        let rows: &[[f32; KV_WIDTH]; P2_ROWS] =
            self.kv
                .as_slice()
                .try_into()
                .map_err(|_| MoeError::InvalidP2Position {
                    position: self.position(),
                })?;
        check_p2_rows(rows)?;
        Ok(MoeKvP2 {
            rows: *rows,
            bound: Arc::clone(&self.bound),
        })
    }

    /// Create an independent p2 session after the worker reserves the child.
    /// The worker may use it only after the install grant retires successfully.
    pub(crate) fn restore_p2(bound: Arc<BoundMoeV1>, sealed: &MoeKvP2) -> Result<Self, MoeError> {
        let kv = sealed.precheck(&bound)?.copy_rows(P2_ROWS)?;
        Ok(Self { kv, bound })
    }

    pub(crate) fn position(&self) -> u64 {
        self.kv.len() as u64
    }

    /// Read-only evidence of [K0, K1, V0, V1] in materialized position order.
    pub(crate) fn kv_rows(&self) -> &[[f32; KV_WIDTH]] {
        &self.kv
    }

    /// Absolute logical payload, including the candidate row once. Operator
    /// scratch, logits, vector capacity and reallocation memory are not KV.
    pub(crate) fn next_step_state_bytes(&self) -> Result<usize, MoeError> {
        let position = self.kv.len();
        if position >= CONTEXT {
            return Err(MoeError::ContextFull);
        }
        (position + 1)
            .checked_mul(KV_BYTES)
            .ok_or(MoeError::StateSize)
    }

    pub(crate) fn step(&mut self, id: u32) -> Result<Vec<f32>, MoeError> {
        if !SchemaValidatedFamilyPlan::moe_v1_consumable(id) {
            return Err(MoeError::InvalidToken(id));
        }
        self.next_step_state_bytes()?;
        let weights = Weights::borrow(&self.bound.plan)?;
        let x = weights.embedding.row(0, id as usize);
        let q = weights.query.project(0, &x)?;
        self.kv
            .try_reserve(1)
            .map_err(|_| MoeError::Allocation("KV row"))?;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(VOCAB)
            .map_err(|_| MoeError::Allocation("logit row"))?;

        let position = self.kv.len();
        // Append once, then write K/V directly into the single prospective row.
        // The synchronous worker owns this operation; no row escapes before Ok.
        self.kv.push([0.0; KV_WIDTH]);
        let result = (|| {
            let row = &mut self.kv[position];
            for lane in 0..HEAD {
                row[lane] = weights.key.dot(0, lane, &x)?;
                row[HEAD + lane] = weights.value.dot(0, lane, &x)?;
            }
            let a = attend(&q, &self.kv)?;
            let delta = weights.attention_out.project(0, &a)?;
            let residual = add(&x, &delta, "attention residual")?;
            let mixed = weights.routed(&residual)?;
            let hidden = add(&residual, &mixed, "MoE residual")?;
            logits.extend(weights.output.project(0, &hidden)?);
            Ok(logits)
        })();
        if result.is_err() {
            self.kv.truncate(position);
        }
        // Handled errors leave logical KV unchanged. The worker never resumes
        // an unwound step; its state and permit retire with the failed grant.
        result
    }
}

fn check_p2_rows(rows: &[[f32; KV_WIDTH]; P2_ROWS]) -> Result<(), MoeError> {
    if rows.iter().flatten().all(|lane| lane.is_finite()) {
        Ok(())
    } else {
        Err(MoeError::NonFinite("p2 KV"))
    }
}

/// A short-lived matrix loan; rows are the contiguous axis-0 values. Expert
/// tensors use the third, outermost axis. No weights are decoded into storage.
struct Matrix<'a, const IN: usize, const OUT: usize, const PLANES: usize = 1> {
    bytes: &'a [u8],
}

impl<'a, const IN: usize, const OUT: usize, const PLANES: usize> Matrix<'a, IN, OUT, PLANES> {
    fn borrow(plan: &'a SchemaValidatedFamilyPlan, name: &'static str) -> Result<Self, MoeError> {
        let fail = |reason| MoeError::Tensor {
            revision: plan.revision_id().into(),
            name,
            reason,
        };
        let view = plan
            .tensor(name)
            .map_err(|_| fail("missing verified tensor"))?;
        let shape = [IN as u64, OUT as u64, PLANES as u64];
        let rank = if PLANES == 1 { 2 } else { 3 };
        let info = view.info();
        // bytes() must carry the lifetime of the verified revision, not the local descriptor loan.
        let bytes = view.bytes();
        if info.dtype != DType::F32
            || info.shape.as_slice() != &shape[..rank]
            || bytes.len() != IN * OUT * PLANES * size_of::<f32>()
        {
            return Err(fail("incompatible F32 matrix layout"));
        }
        Ok(Self { bytes })
    }

    fn lane(&self, plane: usize, row: usize, lane: usize) -> f32 {
        let byte = ((plane * OUT + row) * IN + lane) * size_of::<f32>();
        f32::from_le_bytes(
            self.bytes[byte..byte + size_of::<f32>()]
                .try_into()
                .unwrap(),
        )
    }

    fn row(&self, plane: usize, row: usize) -> [f32; IN] {
        std::array::from_fn(|lane| self.lane(plane, row, lane))
    }

    fn dot(&self, plane: usize, row: usize, vector: &[f32; IN]) -> Result<f32, MoeError> {
        let mut sum = 0.0_f32;
        for (lane, &x) in vector.iter().enumerate() {
            sum += self.lane(plane, row, lane) * x;
        }
        finite(sum, "matrix projection")
    }

    fn project(&self, plane: usize, vector: &[f32; IN]) -> Result<[f32; OUT], MoeError> {
        let mut output = [0.0; OUT];
        for (row, value) in output.iter_mut().enumerate() {
            *value = self.dot(plane, row, vector)?;
        }
        Ok(output)
    }
}

struct Weights<'a> {
    embedding: Matrix<'a, HIDDEN, VOCAB>,
    query: Matrix<'a, HIDDEN, HEAD>,
    key: Matrix<'a, HIDDEN, HEAD>,
    value: Matrix<'a, HIDDEN, HEAD>,
    attention_out: Matrix<'a, HEAD, HIDDEN>,
    router: Matrix<'a, HIDDEN, EXPERTS>,
    up: Matrix<'a, HIDDEN, EXPERT_WIDTH, EXPERTS>,
    down: Matrix<'a, EXPERT_WIDTH, HIDDEN, EXPERTS>,
    output: Matrix<'a, HIDDEN, VOCAB>,
}

impl<'a> Weights<'a> {
    fn borrow(plan: &'a SchemaValidatedFamilyPlan) -> Result<Self, MoeError> {
        Ok(Self {
            embedding: Matrix::borrow(plan, "token_embd.weight")?,
            query: Matrix::borrow(plan, "blk.0.attn_q.weight")?,
            key: Matrix::borrow(plan, "blk.0.attn_k.weight")?,
            value: Matrix::borrow(plan, "blk.0.attn_v.weight")?,
            attention_out: Matrix::borrow(plan, "blk.0.attn_output.weight")?,
            router: Matrix::borrow(plan, "blk.0.ffn_gate_inp.weight")?,
            up: Matrix::borrow(plan, "blk.0.ffn_up_exps.weight")?,
            down: Matrix::borrow(plan, "blk.0.ffn_down_exps.weight")?,
            output: Matrix::borrow(plan, "output.weight")?,
        })
    }

    fn routed(&self, input: &[f32; HIDDEN]) -> Result<[f32; HIDDEN], MoeError> {
        let scores = self.router.project(0, input)?;
        let mut experts: [usize; EXPERTS] = std::array::from_fn(|i| i);
        experts.sort_unstable_by(|&a, &b| {
            if scores[a] == scores[b] {
                a.cmp(&b)
            } else {
                scores[b].total_cmp(&scores[a])
            }
        });
        let mut selected: [f32; TOP] = std::array::from_fn(|i| scores[experts[i]]);
        softmax(&mut selected)?;
        let mut mixture = [0.0; HIDDEN];
        for (&expert, probability) in experts[..TOP].iter().zip(selected) {
            let coefficient = probability * 0.75;
            let mut up = self.up.project(expert, input)?;
            for value in &mut up {
                *value = value.max(0.0);
            }
            let down = self.down.project(expert, &up)?;
            for (sum, value) in mixture.iter_mut().zip(down) {
                *sum = finite(*sum + coefficient * value, "routed expert sum")?;
            }
        }
        Ok(mixture)
    }
}

fn attend(query: &[f32; HEAD], kv: &[[f32; KV_WIDTH]]) -> Result<[f32; HEAD], MoeError> {
    let mut scores = [0.0; CONTEXT];
    let scores = &mut scores[..kv.len()];
    for (score, row) in scores.iter_mut().zip(kv) {
        let mut dot = 0.0;
        for (lane, &x) in query.iter().enumerate() {
            dot += x * row[lane];
        }
        *score = finite(dot / std::f32::consts::SQRT_2, "attention score")?;
    }
    softmax(scores)?;
    let mut output = [0.0; HEAD];
    for (&probability, row) in scores.iter().zip(kv) {
        for (lane, value) in output.iter_mut().enumerate() {
            *value = finite(*value + probability * row[HEAD + lane], "attention output")?;
        }
    }
    Ok(output)
}

fn softmax(values: &mut [f32]) -> Result<(), MoeError> {
    // Callers supply a nonempty causal or selected-expert interval of finite scores.
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let sum = finite(sum, "softmax sum")?;
    for value in values {
        *value = finite(*value / sum, "softmax probability")?;
    }
    Ok(())
}

fn add(
    a: &[f32; HIDDEN],
    b: &[f32; HIDDEN],
    name: &'static str,
) -> Result<[f32; HIDDEN], MoeError> {
    let mut output = [0.0; HIDDEN];
    for ((value, &a), &b) in output.iter_mut().zip(a).zip(b) {
        *value = finite(a + b, name)?;
    }
    Ok(output)
}

fn finite(value: f32, name: &'static str) -> Result<f32, MoeError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MoeError::NonFinite(name))
    }
}
