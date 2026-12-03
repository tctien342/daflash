//! PRO-07: startup model metadata and the wire gate for unloaded adapters.
use super::http::{HttpError, looped_error};
use crate::profiles::{LoopedAdapterPolicy, OperatorPolicy, RopeScale, RouteCapabilities};
use crate::serving::MODEL;
use serde_json::{Value, json};

pub(super) struct ModelRoutes {
    profiles: OperatorPolicy,
    looped: Option<LoopedAdapterPolicy>,
}

impl ModelRoutes {
    pub(super) fn new(context_limit: usize, looped: Option<LoopedAdapterPolicy>) -> Self {
        // This CPU listener has no qualified long-context routes. Use the
        // startup ceiling, not the mere presence of a suffix, to resolve it.
        let profiles = OperatorPolicy::new(
            MODEL,
            context_limit,
            RouteCapabilities {
                base_context_limit: context_limit,
                rope_scales: vec![RopeScale::X1],
                qualified_aliases: Vec::new(),
            },
        )
        .expect("validated startup context fits native scale");
        Self { profiles, looped }
    }

    /// Resolve adapter IDs after schema validation and before startup admission.
    /// Ordinary model IDs still go through the engine's existing resolver.
    pub(super) fn require_loaded(
        &self,
        model: &str,
        context_limit: Option<usize>,
    ) -> Result<(), HttpError> {
        if !model.contains(':') {
            return Ok(());
        }
        let profile = self
            .profiles
            .resolve_looped(model, context_limit, None, self.looped.as_ref())
            .map_err(looped_error)?;
        debug_assert!(profile.looped().is_some());
        // A resolved plan proves selector eligibility, not a loaded overlay.
        Err(HttpError::new(
            503,
            "adapter not loaded",
            "adapter_not_loaded",
        ))
    }

    pub(super) fn discovery() -> Value {
        // Configured overlays never appear here until a loader publishes them.
        json!({"object":"list", "data":[{
            "id": MODEL, "object":"model", "created":0, "owned_by":"local"
        }]})
    }

    pub(super) fn operator_status(&self) -> Value {
        let Some(policy) = &self.looped else {
            return json!([]);
        };
        let base = format!("{MODEL}:looped");
        let mut aliases = Vec::new();
        if self
            .profiles
            .resolve_looped(&base, None, None, Some(policy))
            .is_ok()
        {
            aliases.push(base.clone());
        }
        for n in policy.qualified_passes() {
            let alias = format!("{base}:t{n}");
            if self
                .profiles
                .resolve_looped(&alias, None, None, Some(policy))
                .is_ok()
            {
                aliases.push(alias);
            }
        }
        json!([{
            "model": MODEL,
            "configured": true,
            "loaded": false,
            "default_passes": policy.default_passes(),
            "max_passes": policy.max_passes(),
            "qualified_passes": policy.qualified_passes(),
            "aliases": aliases,
        }])
    }
}
