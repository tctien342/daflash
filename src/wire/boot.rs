//! API-07 startup: one merge of the `serve` command line over the operator YAML,
//! and one boot owner that binds both loopback listeners before serving either.
//!
//! The merged [`EffectiveSettings`] feed the engine factory and the redacted
//! Panel status. Boot binds both sockets around the same engine (a startup shell
//! in `serve`) and joins both on shutdown. The Panel and request decoder share
//! one committed default output allowance.

use super::BoundChat;
use super::models::ModelRoutes;
use super::panel::{PanelConfig, PanelServer, PanelStatus};
use crate::config::{ApplyStore, DEFAULT_MAX_TOKENS, MAX_CONTEXT, StartupOptions};
use crate::profiles::LoopedAdapterPolicy;
use crate::request::ChatEngine;
use crate::serving::DEFAULT_STATE_BUDGET_MIB;
use crate::slots::DEFAULT_SLOT_CAP;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const BYTES_PER_MIB: usize = 1 << 20;

/// Startup numbers from the `serve` command line. Each is optional so the
/// operator YAML can supply it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CliSettings {
    pub context_limit: Option<usize>,
    pub slot_limit: Option<usize>,
    pub state_budget_mib: Option<usize>,
}

/// The merged, validated startup values one boot uses. Context has no default:
/// a release has no model identity that would justify one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectiveSettings {
    context_limit: usize,
    slot_limit: usize,
    state_budget_mib: usize,
    revision: u64,
    default_max_tokens: usize,
    looped: Option<LoopedAdapterPolicy>,
}

impl EffectiveSettings {
    /// Merge CLI numbers over YAML. A CLI value wins when both are present, an
    /// omitted flag keeps the YAML value, and an omitted field keeps its
    /// default. Startup fails when neither source names a context.
    pub fn merge(cli: CliSettings, config: Option<&StartupOptions>) -> Result<Self, String> {
        let context_limit = cli
            .context_limit
            .or_else(|| config.and_then(StartupOptions::context_limit))
            .ok_or("missing --context and profiles.context_limit")?;
        if !(1..=MAX_CONTEXT).contains(&context_limit) {
            return Err("invalid context limit".into());
        }
        let slot_limit = cli
            .slot_limit
            .or_else(|| config.map(StartupOptions::slot_limit))
            .unwrap_or(DEFAULT_SLOT_CAP);
        if !(1..=DEFAULT_SLOT_CAP).contains(&slot_limit) {
            return Err("invalid slot cap".into());
        }
        let state_budget_mib = cli
            .state_budget_mib
            .or_else(|| config.map(StartupOptions::state_budget_mib))
            .unwrap_or(DEFAULT_STATE_BUDGET_MIB);
        if state_budget_mib == 0 || state_budget_mib.checked_mul(BYTES_PER_MIB).is_none() {
            return Err("invalid CPU state budget".into());
        }
        Ok(Self {
            context_limit,
            slot_limit,
            state_budget_mib,
            revision: config.map_or(0, StartupOptions::revision),
            default_max_tokens: config
                .map_or(DEFAULT_MAX_TOKENS, StartupOptions::default_max_tokens),
            looped: config
                .and_then(StartupOptions::looped_adapter)
                .map(|config| config.policy().clone()),
        })
    }

    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub fn slot_limit(&self) -> usize {
        self.slot_limit
    }

    pub fn state_budget_mib(&self) -> usize {
        self.state_budget_mib
    }

    /// Validated in `merge`, so the multiply cannot overflow here.
    pub fn state_budget_bytes(&self) -> usize {
        self.state_budget_mib * BYTES_PER_MIB
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }
}

/// The startup cap for an unconfigured or read-only listener, or the same
/// committed snapshot the Panel can edit. Read once per decoded generation.
pub(super) struct WireDefaults {
    startup_cap: usize,
    store: Option<ApplyStore>,
    pub(super) models: Arc<ModelRoutes>,
}

impl Default for WireDefaults {
    fn default() -> Self {
        Self {
            startup_cap: DEFAULT_MAX_TOKENS,
            store: None,
            models: Arc::new(ModelRoutes::new(MAX_CONTEXT, None)),
        }
    }
}

impl WireDefaults {
    pub(super) fn max_tokens(&self) -> usize {
        self.store
            .as_ref()
            .map_or(self.startup_cap, |store| store.default_max_tokens())
    }
}

/// The engine and both listeners owned by one boot. `serve` stops both
/// listeners together.
pub struct Boot {
    inference: BoundChat,
    panel: Option<PanelServer>,
    defaults: WireDefaults,
    engine: Arc<dyn ChatEngine>,
}

impl Boot {
    /// Build the engine from the merged settings before binding either socket,
    /// as the legacy route did, then bind inference and Panel. A bind error
    /// drops the built engine and any socket already bound, so a refused boot
    /// holds nothing.
    pub fn prepare(
        settings: EffectiveSettings,
        inference: SocketAddr,
        panel: Option<PanelConfig>,
        engine: impl FnOnce(&EffectiveSettings) -> Result<Arc<dyn ChatEngine>, String>,
    ) -> Result<Self, String> {
        let engine = engine(&settings)?;
        let inference = BoundChat::bind(inference).map_err(|error| error.to_string())?;
        let mut defaults = WireDefaults {
            startup_cap: settings.default_max_tokens,
            store: None,
            models: Arc::new(ModelRoutes::new(
                settings.context_limit(),
                settings.looped.clone(),
            )),
        };
        let panel = match panel {
            Some(panel) => {
                let (addr, token, store) = panel.into_parts();
                defaults.store = store;
                Some(
                    PanelServer::bind(
                        addr,
                        token,
                        PanelStatus {
                            revision: settings.revision(),
                            context_limit: settings.context_limit(),
                            slot_limit: settings.slot_limit(),
                            state_budget_mib: settings.state_budget_mib(),
                            default_max_tokens: settings.default_max_tokens,
                            models: Arc::clone(&defaults.models),
                        },
                        defaults.store.clone(),
                        Arc::clone(&engine),
                    )
                    .map_err(|error| error.to_string())?,
                )
            }
            None => None,
        };
        Ok(Self {
            inference,
            panel,
            defaults,
            engine,
        })
    }

    pub fn inference_addr(&self) -> std::io::Result<SocketAddr> {
        self.inference.local_addr()
    }

    pub fn panel_addr(&self) -> Option<std::io::Result<SocketAddr>> {
        self.panel.as_ref().map(PanelServer::local_addr)
    }

    /// Serve both listeners until `shutdown` is set. A fatal listener error
    /// stops the other listener before this returns, so neither socket outlives
    /// the boot.
    pub fn serve(self, shutdown: &AtomicBool) -> Result<(), String> {
        let Self {
            inference,
            panel,
            defaults,
            engine,
        } = self;
        let panel_stop = AtomicBool::new(false);
        thread::scope(|scope| {
            let panel_worker = panel.map(|panel| {
                let panel_stop = &panel_stop;
                scope.spawn(move || {
                    let result = panel.serve(shutdown, panel_stop);
                    if result.is_err() {
                        shutdown.store(true, Ordering::Release);
                    }
                    result.map_err(|error| error.to_string())
                })
            });
            let inference = inference.serve(engine.as_ref(), &defaults, shutdown);
            panel_stop.store(true, Ordering::Release);
            let panel = panel_worker.map(|worker| {
                worker
                    .join()
                    .map_err(|_| "the Panel listener worker panicked".to_string())
                    .and_then(|result| result)
            });
            match (inference, panel) {
                (Err(error), _) => Err(error.to_string()),
                (Ok(()), Some(Err(error))) => Err(error),
                _ => Ok(()),
            }
        })
    }
}
