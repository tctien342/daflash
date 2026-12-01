//! PRO-01/PRO-05: resolve context and lossless route eligibility before slot admission.

use std::fmt;

const K256: usize = 256 * 1024;
const K512: usize = 512 * 1024;
const ONE_M: usize = 1024 * 1024;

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
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedProfile {
    context_limit: usize,
    rope_scale: RopeScale,
}

impl ResolvedProfile {
    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub fn rope_scale(&self) -> RopeScale {
        self.rope_scale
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

#[cfg(test)]
mod tests;
