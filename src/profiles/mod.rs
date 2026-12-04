//! PRO-01/PRO-05/PRO-07: resolve context, lossless route and looped-adapter
//! eligibility before slot admission. PRO-02/PRO-03 live in [`lora`].

pub mod lora;

use std::fmt;

const K256: usize = 256 * 1024;
const K512: usize = 512 * 1024;
const ONE_M: usize = 1024 * 1024;

/// Bound the qualified pass list published by the authenticated Panel.
pub const MAX_QUALIFIED_PASSES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextAlias {
    K256,
    K512,
    M1,
}

impl ContextAlias {
    fn from_suffix(suffix: &str) -> Option<Self> {
        match suffix {
            "-256k" => Some(Self::K256),
            "-512k" => Some(Self::K512),
            "-1M" => Some(Self::M1),
            _ => None,
        }
    }

    fn context_limit(self) -> usize {
        match self {
            Self::K256 => K256,
            Self::K512 => K512,
            Self::M1 => ONE_M,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScale {
    X1,
    X2,
    X4,
}

impl RopeScale {
    fn for_context(limit: usize) -> Self {
        if limit <= Self::X1.max_context() {
            Self::X1
        } else if limit <= Self::X2.max_context() {
            Self::X2
        } else {
            Self::X4
        }
    }

    fn max_context(self) -> usize {
        match self {
            Self::X1 => K256,
            Self::X2 => K512,
            Self::X4 => ONE_M,
        }
    }
}

/// Supplied by a caller with evidence for this lossless route, not inferred from the model name.
#[derive(Debug)]
pub struct RouteCapabilities {
    /// Supported context ceiling for the exact, unaliased model at native scale.
    pub base_context_limit: usize,
    pub rope_scales: Vec<RopeScale>,
    /// Each pair asserts qualification throughout that scale's context band for that alias.
    /// Neither a smaller base ceiling nor scale support alone grants alias eligibility.
    pub qualified_aliases: Vec<(ContextAlias, RopeScale)>,
}

#[derive(Debug)]
pub struct OperatorPolicy {
    model: Box<str>,
    operator_limit: usize,
    capabilities: RouteCapabilities,
}

impl OperatorPolicy {
    pub fn new(
        model: &str,
        operator_limit: usize,
        capabilities: RouteCapabilities,
    ) -> Result<Self, PolicyError> {
        if model.trim().is_empty() {
            return Err(PolicyError::EmptyModel);
        }
        if !(1..=K256).contains(&capabilities.base_context_limit) {
            return Err(PolicyError::InvalidBaseContextLimit);
        }
        if !capabilities.rope_scales.contains(&RopeScale::X1) {
            return Err(PolicyError::MissingNativeScale);
        }
        let mut max_context = capabilities.base_context_limit;
        for &(alias, scale) in &capabilities.qualified_aliases {
            if scale.max_context() > alias.context_limit()
                || !capabilities.rope_scales.contains(&scale)
            {
                return Err(PolicyError::InvalidAliasCapability { alias, scale });
            }
            max_context = max_context.max(scale.max_context());
        }
        if !(1..=max_context).contains(&operator_limit) {
            return Err(PolicyError::InvalidOperatorContextLimit { max_context });
        }
        Ok(Self {
            model: model.into(),
            operator_limit,
            capabilities,
        })
    }

    /// Resolve an exact base ID or suffixed alias. Success always selects lossless.
    pub fn resolve(
        &self,
        model: &str,
        context_limit: Option<usize>,
        quality: Option<&str>,
    ) -> Result<ResolvedProfile, ProfileError> {
        let (alias, name_limit) = if model == self.model.as_ref() {
            (None, self.capabilities.base_context_limit)
        } else {
            let alias = model
                .strip_prefix(self.model.as_ref())
                .and_then(ContextAlias::from_suffix)
                .ok_or(ProfileError::UnknownModel)?;
            if !self
                .capabilities
                .qualified_aliases
                .iter()
                .any(|&(a, _)| a == alias)
            {
                return Err(ProfileError::UnqualifiedAlias { alias });
            }
            (Some(alias), alias.context_limit())
        };
        let limit = name_limit.min(self.operator_limit);
        let context_limit = match context_limit {
            Some(0) => return Err(ProfileError::InvalidContextLimit),
            Some(requested) if requested > limit => {
                return Err(ProfileError::ContextLimitExceeded { requested, limit });
            }
            requested => requested.unwrap_or(limit),
        };
        let rope_scale = RopeScale::for_context(context_limit);
        if !self.capabilities.rope_scales.contains(&rope_scale) {
            return Err(ProfileError::UnsupportedRopeScale { scale: rope_scale });
        }
        if let Some(alias) = alias
            && !self
                .capabilities
                .qualified_aliases
                .contains(&(alias, rope_scale))
        {
            return Err(ProfileError::UnqualifiedAlias { alias });
        }
        if !matches!(quality, None | Some("lossless")) {
            return Err(ProfileError::UnsupportedQuality);
        }
        Ok(ResolvedProfile {
            context_limit,
            rope_scale,
            looped: None,
        })
    }

    /// Resolve `<base>[<context-suffix>]:looped[:t<N>]`. A name without the
    /// selector resolves exactly as [`Self::resolve`]. A looped name also
    /// requires a configured adapter, a pass count inside its maximum and a
    /// qualified count; the count is never clamped and nothing defaults beyond
    /// the adapter's own default. Success still selects lossless and does not
    /// load, hash or execute the overlay.
    pub fn resolve_looped(
        &self,
        model: &str,
        context_limit: Option<usize>,
        quality: Option<&str>,
        adapter: Option<&LoopedAdapterPolicy>,
    ) -> Result<ResolvedProfile, LoopedError> {
        // A configured base can contain a tag delimiter of its own. Only a
        // colon after that exact prefix can start its adapter selector.
        let start = if model.starts_with(self.model.as_ref()) {
            self.model.len()
        } else {
            0
        };
        let Some(offset) = model[start..].find(':') else {
            return Ok(self.resolve(model, context_limit, quality)?);
        };
        let split = start + offset;
        let (base, suffix) = (&model[..split], &model[split + 1..]);
        if base.is_empty() || suffix.is_empty() {
            return Err(LoopedError::InvalidSelector);
        }
        let (name, selection) = suffix
            .split_once(':')
            .map_or((suffix, None), |(name, selection)| (name, Some(selection)));
        if name.is_empty() {
            return Err(LoopedError::InvalidSelector);
        }
        let mut resolved = self.resolve(base, context_limit, quality)?;
        if name != "looped" {
            return Err(LoopedError::UnknownAdapter);
        }
        let requested = selection.map(pass_digits).transpose()?;
        let adapter = adapter.ok_or(LoopedError::UnknownAdapter)?;
        let max = adapter.max_passes();
        let passes = match requested {
            None => adapter.default_passes(),
            Some(digits) => digits
                .parse::<u32>()
                .map_err(|_| LoopedError::PassesOutOfRange { passes: None, max })?,
        };
        if !(1..=max).contains(&passes) {
            return Err(LoopedError::PassesOutOfRange {
                passes: Some(passes),
                max,
            });
        }
        if !adapter.qualified_passes().contains(&passes) {
            return Err(LoopedError::UnqualifiedPasses { passes });
        }
        resolved.looped = Some(LoopedPlan {
            digest: adapter.digest(),
            passes,
        });
        Ok(resolved)
    }
}

/// Validate syntax before converting the digits, so numeric overflow is an
/// out-of-range count rather than a malformed selector.
fn pass_digits(selection: &str) -> Result<&str, LoopedError> {
    let digits = selection
        .strip_prefix('t')
        .ok_or(LoopedError::InvalidSelector)?;
    if digits.is_empty()
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return Err(LoopedError::InvalidSelector);
    }
    Ok(digits)
}

/// The configured recurrent-depth adapter (PRO-07) as one route may serve it.
/// The digest pins the overlay; the bounds say which pass counts are allowed
/// and the qualified list says which have passed their gate. Hold it
/// immutably; a replacement is a new revision for subsequent requests.
#[derive(Clone, PartialEq, Eq)]
pub struct LoopedAdapterPolicy {
    digest: [u8; 32],
    default_passes: u32,
    max_passes: u32,
    qualified_passes: Vec<u32>,
}

impl LoopedAdapterPolicy {
    /// `max_passes` is positive, the default is inside `1..=max_passes`, and the
    /// qualified list is strictly ascending, unique, within that range and at
    /// most [`MAX_QUALIFIED_PASSES`] long. An unordered, repeated or out-of-range
    /// entry is rejected, not sorted or clamped.
    pub fn new(
        digest: [u8; 32],
        default_passes: u32,
        max_passes: u32,
        qualified_passes: Vec<u32>,
    ) -> Result<Self, PolicyError> {
        if max_passes == 0 || !(1..=max_passes).contains(&default_passes) {
            return Err(PolicyError::InvalidPassBounds {
                default_passes,
                max_passes,
            });
        }
        if qualified_passes.len() > MAX_QUALIFIED_PASSES {
            return Err(PolicyError::TooManyQualifiedPasses {
                limit: MAX_QUALIFIED_PASSES,
            });
        }
        if qualified_passes.windows(2).any(|pair| pair[0] >= pair[1])
            || !qualified_passes
                .iter()
                .all(|passes| (1..=max_passes).contains(passes))
        {
            return Err(PolicyError::InvalidQualifiedPasses { max_passes });
        }
        Ok(Self {
            digest,
            default_passes,
            max_passes,
            qualified_passes,
        })
    }

    /// Overlay SHA-256, as the cache and checkpoint identity records it.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Pass count a `:looped` name selects when it names none.
    pub fn default_passes(&self) -> u32 {
        self.default_passes
    }

    /// Largest pass count this route may be asked for.
    pub fn max_passes(&self) -> u32 {
        self.max_passes
    }

    /// Pass counts this route advertises, in ascending order.
    pub fn qualified_passes(&self) -> &[u32] {
        &self.qualified_passes
    }
}

impl fmt::Debug for LoopedAdapterPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoopedAdapterPolicy")
            .field("digest", &"[redacted]")
            .field("default_passes", &self.default_passes)
            .field("max_passes", &self.max_passes)
            .field("qualified_passes", &self.qualified_passes)
            .finish()
    }
}

/// What one resolved request runs: the pinned overlay and its pass count.
/// A plan without one is the base model's path.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LoopedPlan {
    digest: [u8; 32],
    passes: u32,
}

impl LoopedPlan {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn passes(&self) -> u32 {
        self.passes
    }
}

impl fmt::Debug for LoopedPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoopedPlan")
            .field("digest", &"[redacted]")
            .field("passes", &self.passes)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedProfile {
    context_limit: usize,
    rope_scale: RopeScale,
    looped: Option<LoopedPlan>,
}

impl ResolvedProfile {
    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub fn rope_scale(&self) -> RopeScale {
        self.rope_scale
    }

    /// The looped plan this resolution selected, or `None` on the base path.
    pub fn looped(&self) -> Option<LoopedPlan> {
        self.looped
    }

    /// Check the rendered prompt length plus the full requested output allowance.
    pub fn check_budget(
        &self,
        input_tokens: usize,
        output_tokens: usize,
    ) -> Result<(), ProfileError> {
        if output_tokens == 0 {
            return Err(ProfileError::ZeroOutput);
        }
        let required = input_tokens
            .checked_add(output_tokens)
            .ok_or(ProfileError::TokenCountOverflow)?;
        if required > self.context_limit {
            return Err(ProfileError::TokenBudgetExceeded {
                required,
                limit: self.context_limit,
            });
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PolicyError {
    EmptyModel,
    InvalidBaseContextLimit,
    MissingNativeScale,
    InvalidAliasCapability {
        alias: ContextAlias,
        scale: RopeScale,
    },
    InvalidOperatorContextLimit {
        max_context: usize,
    },
    InvalidPassBounds {
        default_passes: u32,
        max_passes: u32,
    },
    TooManyQualifiedPasses {
        limit: usize,
    },
    InvalidQualifiedPasses {
        max_passes: u32,
    },
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyModel => f.write_str("base model ID must be nonblank"),
            Self::InvalidBaseContextLimit => write!(f, "base context limit must be in 1..={K256}"),
            Self::MissingNativeScale => f.write_str("the base model requires native RoPE scale"),
            Self::InvalidAliasCapability { alias, scale } => {
                write!(f, "alias {alias:?} cannot use RoPE {scale:?} on this route")
            }
            Self::InvalidOperatorContextLimit { max_context } => {
                write!(
                    f,
                    "operator context limit must be in 1..={max_context} for this route"
                )
            }
            Self::InvalidPassBounds {
                default_passes,
                max_passes,
            } => write!(
                f,
                "looped default passes {default_passes} must be in 1..={max_passes}"
            ),
            Self::TooManyQualifiedPasses { limit } => {
                write!(f, "at most {limit} qualified pass counts are supported")
            }
            Self::InvalidQualifiedPasses { max_passes } => write!(
                f,
                "qualified passes must ascend without repeats inside 1..={max_passes}"
            ),
        }
    }
}

impl std::error::Error for PolicyError {}

#[derive(Debug, PartialEq, Eq)]
pub enum ProfileError {
    UnknownModel,
    UnqualifiedAlias { alias: ContextAlias },
    InvalidContextLimit,
    ContextLimitExceeded { requested: usize, limit: usize },
    UnsupportedQuality,
    UnsupportedRopeScale { scale: RopeScale },
    ZeroOutput,
    TokenCountOverflow,
    TokenBudgetExceeded { required: usize, limit: usize },
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModel => f.write_str("unknown model ID"),
            Self::UnqualifiedAlias { alias } => {
                write!(f, "alias {alias:?} is not qualified for this request")
            }
            Self::InvalidContextLimit => f.write_str("context_limit must be positive"),
            Self::ContextLimitExceeded { requested, limit } => {
                write!(f, "requested context ceiling {requested} exceeds {limit}")
            }
            Self::UnsupportedQuality => f.write_str("only lossless quality is supported"),
            Self::UnsupportedRopeScale { scale } => {
                write!(f, "RoPE {scale:?} is not supported on this route")
            }
            Self::ZeroOutput => f.write_str("max_tokens must be positive"),
            Self::TokenCountOverflow => f.write_str("prompt and output token count overflows"),
            Self::TokenBudgetExceeded { required, limit } => {
                write!(
                    f,
                    "prompt and output require {required} tokens, exceeding context ceiling {limit}"
                )
            }
        }
    }
}

impl std::error::Error for ProfileError {}

/// A looped resolution failure. A base-resolution failure keeps its own
/// [`ProfileError`], so the binding's variant-to-status map does not change.
#[derive(Debug, PartialEq, Eq)]
pub enum LoopedError {
    Profile(ProfileError),
    UnknownAdapter,
    InvalidSelector,
    /// An explicit count overflowed the representation (`None`) or was not in range.
    PassesOutOfRange {
        passes: Option<u32>,
        max: u32,
    },
    UnqualifiedPasses {
        passes: u32,
    },
}

impl fmt::Display for LoopedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Profile(error) => error.fmt(f),
            Self::UnknownAdapter => f.write_str("unknown adapter"),
            Self::InvalidSelector => f.write_str("the :looped selector is malformed"),
            Self::PassesOutOfRange {
                passes: Some(passes),
                max,
            } => {
                write!(f, "requested {passes} passes, outside 1..={max}")
            }
            Self::PassesOutOfRange { passes: None, max } => {
                write!(f, "requested passes exceed 1..={max}")
            }
            Self::UnqualifiedPasses { passes } => {
                write!(f, "{passes} passes are not qualified on this route")
            }
        }
    }
}

impl std::error::Error for LoopedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Profile(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProfileError> for LoopedError {
    fn from(error: ProfileError) -> Self {
        Self::Profile(error)
    }
}

#[cfg(test)]
mod tests;
