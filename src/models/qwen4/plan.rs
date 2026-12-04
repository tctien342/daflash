//! MOD-05 (device route): the plan a two-card Qwen4 session lays a token out over.
//!
//! [`Qwen4Plan::check`] takes the pack's checked [`Qwen4Config`], the split the session
//! actually holds — [`Qwen4Plan`] never assumes one — and the token bound, and returns
//! either the per-layer device state each layer owns or a diagnostic. Shapes and bytes
//! only: it allocates nothing, reads nothing and names no kernel. What the SM120 images
//! pin is `model::inspect`'s business already; what is left here is arithmetic the session
//! cannot dispatch without, and the two bounds of the short path.
//!
//! Two rules make it a plan and not a report:
//!
//! - **The cut is a schedule boundary, not a budget.** Each card holds a contiguous,
//!   ascending target-layer run and a layer's state never leaves its card, so a token
//!   crosses the split exactly once — as the complete hyper-connection state.
//! - **The short path is bounded explicitly.** [`MAX_TOKENS`] is what the K/V pool and the
//!   recurrent banks are sized for, and no QSA layer may select more cells than its indexer
//!   budget; a longer run is another plan with its own measurement.
//!
//! Layer 40, the pack's built-in MTP block, is not in the target schedule and never appears
//! in a plan.

use crate::model::{Attention, GdnConfig, QsaConfig, Qwen4Config};

/// Cells the short path sizes its state for: the K/V pool, the indexer's selection and the
/// recurrent banks are all measured at this bound.
pub(crate) const MAX_TOKENS: usize = 128;
/// Cards a plan spans: card 0 opens at layer 0, card 1 closes the target schedule.
pub(crate) const CARDS: usize = 2;
/// QSA compress ratio, which is also the indexer's pool width. The images implement one.
const POOL: u64 = 4;

/// One target layer's device state, on the card whose run contains it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layer {
    /// Target-layer index: the pack's `blk.N`, and the cell ordering of the K/V pool.
    pub(crate) index: usize,
    pub(crate) card: usize,
    /// The layer holds QSA state, whose pool is the only state a token extends.
    pub(crate) qsa: bool,
    /// Bytes this layer owns for the whole run: the double recurrent bank, or the pool.
    pub(crate) state_bytes: u64,
    /// Bytes each committed token adds to `state_bytes`; zero for a recurrent layer.
    pub(crate) kv_bytes: u64,
}

/// One card's contiguous run, and everything it holds besides its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Card {
    pub(crate) card: usize,
    /// First target layer and one past the last: adjacent between the two cards.
    pub(crate) first: usize,
    pub(crate) end: usize,
    pub(crate) layers: usize,
    /// The run's whole state, and the part of it a full pool adds.
    pub(crate) state_bytes: u64,
    pub(crate) kv_bytes: u64,
    /// Card 0 reads the token row, card 1 publishes the vocabulary row.
    pub(crate) embedding: bool,
    pub(crate) head: bool,
}

/// A checked plan for one pack, one split and one bound.
#[derive(Debug, Clone)]
pub(crate) struct Qwen4Plan {
    tokens: usize,
    cut: usize,
    layers: Vec<Layer>,
    cards: [Card; CARDS],
    hc_bytes: u64,
    logits_bytes: u64,
    ple_rows: usize,
    ple_row_bytes: usize,
}

impl Qwen4Plan {
    /// Lay `config`'s target schedule over two cards at `cut`, for at most `tokens`.
    ///
    /// `cut` is the first layer of card 1 as the residency placed it. Nothing is allocated
    /// here: the plan is what the session sizes its state from before it binds a pointer.
    pub(crate) fn check(config: &Qwen4Config, cut: usize, tokens: usize) -> Result<Self, String> {
        let depth = config.layers.len();
        if !(1..=MAX_TOKENS).contains(&tokens) {
            return Err(format!(
                "Qwen4 device route: {tokens} tokens, the short path is bounded at 1–{MAX_TOKENS}"
            ));
        }
        if tokens as u64 > config.context_length {
            return Err(format!(
                "Qwen4 device route: {tokens} tokens exceeds the pack's context {}",
                config.context_length
            ));
        }
        if tokens as u64 > config.qsa.indexer_top_k {
            return Err(format!(
                "Qwen4 device route: {tokens} tokens exceeds the indexer's {} cell budget, so a block would go unselected",
                config.qsa.indexer_top_k
            ));
        }
        if cut == 0 || cut >= depth {
            return Err(format!(
                "Qwen4 device route: cut {cut} leaves no target layer of {depth} on a card"
            ));
        }
        let mut layers = Vec::with_capacity(depth);
        for (index, kind) in config.layers.iter().enumerate() {
            let card = usize::from(index >= cut);
            layers.push(match *kind {
                Attention::Gdn => Layer {
                    index,
                    card,
                    qsa: false,
                    state_bytes: recurrent_bytes(&config.gdn)?,
                    kv_bytes: 0,
                },
                Attention::Qsa { compression_ratio } => {
                    if compression_ratio != POOL {
                        return Err(format!(
                            "Qwen4 device route: QSA layer {index} pools {compression_ratio} tokens per cell, the images implement {POOL}"
                        ));
                    }
                    Layer {
                        index,
                        card,
                        qsa: true,
                        state_bytes: tokens as u64 * cell_bytes(&config.qsa),
                        kv_bytes: cell_bytes(&config.qsa),
                    }
                }
            });
        }
        let cards = std::array::from_fn(|card| {
            let run: Vec<&Layer> = layers.iter().filter(|layer| layer.card == card).collect();
            Card {
                card,
                first: run.first().map_or(cut, |layer| layer.index),
                end: run.last().map_or(cut, |layer| layer.index + 1),
                layers: run.len(),
                state_bytes: run.iter().map(|layer| layer.state_bytes).sum(),
                kv_bytes: run.iter().map(|layer| layer.kv_bytes).sum::<u64>() * tokens as u64,
                embedding: card == 0,
                head: card == CARDS - 1,
            }
        });
        let ple_rows = usize::try_from(
            config
                .ple
                .ngram_size
                .saturating_sub(1)
                .saturating_mul(config.ple.heads_per_ngram),
        )
        .map_err(|_| "Qwen4 device route: PLE row count".to_owned())?;
        let ple_row_bytes = crate::manifest::DType::IQ4NL
            .row_bytes(config.ple.head_width)
            .ok_or_else(|| {
                format!(
                    "Qwen4 device route: a PLE row of {} values is not one IQ4_NL row",
                    config.ple.head_width
                )
            })?;
        Ok(Self {
            tokens,
            cut,
            layers,
            cards,
            hc_bytes: config.hc_count * config.embedding_width * 4,
            logits_bytes: config.vocab_size * 4,
            ple_rows,
            ple_row_bytes,
        })
    }

    pub(crate) fn tokens(&self) -> usize {
        self.tokens
    }

    /// The first layer of card 1, as the residency placed it.
    pub(crate) fn cut(&self) -> usize {
        self.cut
    }

    /// Every target layer, in block order.
    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The two cards, in the order the session binds them.
    pub(crate) fn cards(&self) -> &[Card; CARDS] {
        &self.cards
    }

    /// The only state that crosses the split: one complete hyper-connection row set, handed
    /// over once per token rather than per lane.
    pub(crate) fn hc_bytes(&self) -> u64 {
        self.hc_bytes
    }

    /// One full-vocabulary logits row, f32.
    pub(crate) fn logits_bytes(&self) -> u64 {
        self.logits_bytes
    }

    /// PLE rows one token gathers, and the bytes each row occupies in split 2.
    pub(crate) fn ple(&self) -> (usize, usize) {
        (self.ple_rows, self.ple_row_bytes)
    }
}

/// One recurrent layer's two banks: the delta entry writes a complete successor matrix of
/// `state_size` square per value head, and the conv history the taps read is doubled the
/// same way.
fn recurrent_bytes(gdn: &GdnConfig) -> Result<u64, String> {
    let value_heads = gdn.inner_size / gdn.state_size.max(1);
    if value_heads == 0
        || gdn.conv_kernel < 2
        || !gdn.inner_size.is_multiple_of(gdn.state_size.max(1))
    {
        return Err("Qwen4 device route: recurrent geometry leaves no state".into());
    }
    let state = 2 * gdn.state_size * value_heads * gdn.state_size * 4;
    let conv = 2 * gdn.conv_width * (gdn.conv_kernel - 1) * 4;
    Ok(state + conv)
}

/// One K/V cell: a key row and a value row per KV head, BF16, which is the profile the
/// route declares and the G1 gate qualifies.
fn cell_bytes(qsa: &QsaConfig) -> u64 {
    qsa.kv_head_count * (qsa.key_width + qsa.value_width) * 2
}
