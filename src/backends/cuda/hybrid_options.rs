//! Resolve development CUDA opt-ins without opening a device or a graph.
use super::{q5_plane::ExpertProjection, residency::Miss};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

pub(super) const PREFILL_PRESSURE_ENV: &str = "DAFLASH_PREFILL_BATCH_PRESSURE";
pub(super) const PREFILL_KERNEL_ENV: &str = "DAFLASH_QSA_PREFILL_KERNEL";

/// The prompt-attention implementation a full QSA session runs for layer-major
/// prompt chunks. Resolved once, before any device opens, so no chunk re-reads
/// the environment and a misspelt value fails the session instead of one chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum QsaPrefillKernel {
    /// The page-tiled cut when the image carries it and the selected variant
    /// can hold its status span; the per-position path otherwise.
    #[default]
    Auto,
    /// The per-position path, even on an image that carries the tiled cut.
    Ordinary,
}

/// An owned snapshot of the hybrid image paths and mixer options. Parsing it
/// does not load the Driver or enable experts without the caller's opt-in.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct HybridOptions {
    qsa: Option<(PathBuf, String, bool, bool)>,
    gdn: Option<(PathBuf, bool)>,
    hc: Option<PathBuf>,
    experts: Option<PathBuf>,
    head: Option<PathBuf>,
    expert_policy: Option<ExpertOptions>,
    prefill: Option<usize>,
    layer_prefill_min: Option<usize>,
    qsa_prefill: QsaPrefillKernel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertOptions {
    pub(super) miss: Miss,
    pub(super) projection: ExpertProjection,
    pub(super) arena: bool,
    pub(super) host_combine: bool,
    pub(super) batch: bool,
    pub(super) prefill_pressure: bool,
}

impl ExpertOptions {
    pub(crate) fn from_env() -> Result<Self, String> {
        Self::parse(|key| std::env::var_os(key), Miss::env()?)
    }

    fn parse(env: impl Fn(&str) -> Option<OsString>, miss: Miss) -> Result<Self, String> {
        let projection = match env("DAFLASH_EXPERT_PROJECTION").as_deref() {
            None => ExpertProjection::Ordered,
            Some(value) if value == "ordered" => ExpertProjection::Ordered,
            Some(value) if value == "warp" => ExpertProjection::Warp,
            Some(value) if value == "prepared" => ExpertProjection::Prepared,
            _ => return Err("DAFLASH_EXPERT_PROJECTION must be ordered, warp or prepared".into()),
        };
        let arena = match env("DAFLASH_EXPERT_STORAGE").as_deref() {
            None => false,
            Some(value) if value == "slabs" => false,
            Some(value) if value == "arena" => true,
            _ => return Err("DAFLASH_EXPERT_STORAGE must be slabs or arena".into()),
        };
        let batch = match env("DAFLASH_EXPERT_BATCH").as_deref() {
            None => false,
            Some(value) if value == "0" => false,
            Some(value) if value == "1" => true,
            Some(_) => return Err("DAFLASH_EXPERT_BATCH must be 0 or 1".into()),
        };
        if batch && !(arena && projection == ExpertProjection::Prepared && miss == Miss::Device) {
            return Err(
                "DAFLASH_EXPERT_BATCH=1 requires arena, prepared projection and device misses"
                    .into(),
            );
        }
        let host_combine = match env("DAFLASH_EXPERT_COMBINE").as_deref() {
            None => false,
            Some(value) if value == "device" => false,
            Some(value) if value == "host" => true,
            _ => return Err("DAFLASH_EXPERT_COMBINE must be device or host".into()),
        };
        Ok(Self {
            miss,
            projection,
            arena,
            host_combine,
            batch,
            prefill_pressure: env(PREFILL_PRESSURE_ENV).is_some_and(|value| value == "1"),
        })
    }
}

impl HybridOptions {
    pub fn from_env(enable_experts: bool) -> Result<Self, String> {
        let experts = enable_experts
            .then(Self::required_expert_image)
            .transpose()?;
        Self::for_eval(experts, false)
    }

    /// Resolve serving options once. Legacy env values override the preset,
    /// but a missing or invalid override is never repaired after CUDA opens.
    pub fn for_serve(cubin_dir: Option<&Path>) -> Result<Self, String> {
        Self::resolve_serve(cubin_dir, |key| std::env::var_os(key))
    }

    fn resolve_serve(
        dir: Option<&Path>,
        env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Self, String> {
        let effective = |key: &str| env(key).or_else(|| preset_value(dir?, key));
        let experts = expert_image(effective)?;
        let mut resolved = Self::parse(effective, Some(experts), false)?;
        let miss = match effective("DAFLASH_EXPERT_MISS").as_deref() {
            None => Miss::Cpu,
            Some(value) if value.is_empty() || value == "cpu" => Miss::Cpu,
            Some(value) if value == "device" => Miss::Device,
            _ => return Err("DAFLASH_EXPERT_MISS must be cpu or device".into()),
        };
        resolved.expert_policy = Some(ExpertOptions::parse(effective, miss)?);
        resolved.head = effective("DAFLASH_HEAD_CUBIN").map(PathBuf::from);
        for path in [
            resolved.qsa().map(|q| q.0),
            resolved.gdn().map(|g| g.0),
            resolved.hc(),
            resolved.experts(),
            resolved.head(),
        ]
        .into_iter()
        .flatten()
        {
            if path.as_os_str().is_empty() {
                return Err("a hybrid cubin path must not be empty".into());
            }
        }
        if let Some((_, kernel, _, _)) = resolved.qsa() {
            if !matches!(kernel, "ordinary" | "online") {
                return Err("DAFLASH_QSA_KERNEL must be ordinary or online".into());
            }
        }
        let width = env("DAFLASH_HYBRID_PREFILL");
        let dense = env("DAFLASH_DENSE_PREFILL");
        let explicit_prefill = width.is_some() || dense.is_some();
        resolved.prefill = serve_prefill_width(dir.is_some(), width, dense)?;
        if resolved.prefill.is_some()
            && (!resolved.qsa().is_some_and(|(_, _, all, full)| all && full)
                || !resolved.gdn().is_some_and(|(_, all)| all)
                || resolved.hc().is_none()
                || resolved.head().is_none()
                || !resolved.expert_policy.is_some_and(|policy| policy.batch))
        {
            if explicit_prefill {
                return Err("serving dense prefill requires all GPU mixers, head and batched prepared experts; set DAFLASH_HYBRID_PREFILL=0 to disable it".into());
            }
            // Keep pre-existing mixer and expert overrides valid. Only an
            // inherited prefill default can yield to an incompatible override.
            resolved.prefill = None;
        }
        if dir.is_some() && !explicit_prefill && resolved.prefill.is_some() {
            resolved.layer_prefill_min = match env("DAFLASH_SERVE_LAYER_PREFILL_MIN").as_deref() {
                None => Some(512),
                Some(value) if value == "0" => None,
                Some(value) if value == "512" => Some(512),
                Some(value) if value == "1024" => Some(1024),
                Some(_) => {
                    return Err("DAFLASH_SERVE_LAYER_PREFILL_MIN must be 0, 512 or 1024".into());
                }
            };
        }
        Ok(resolved)
    }

    /// Resolve the explicit expert opt-in before eval opens its output file.
    pub fn required_expert_image() -> Result<PathBuf, String> {
        expert_image(|k| std::env::var_os(k))
    }

    /// Eval calls after opening its output file, keeping its error ordering.
    pub fn for_eval(experts: Option<PathBuf>, capture: bool) -> Result<Self, String> {
        Self::parse(|k| std::env::var_os(k), experts, capture)
    }

    fn parse(
        env: impl Fn(&str) -> Option<OsString>,
        experts: Option<PathBuf>,
        capture: bool,
    ) -> Result<Self, String> {
        let qsa = env("DAFLASH_QSA_CUBIN").map(PathBuf::from);
        let full =
            match env("DAFLASH_QSA_MODE").as_deref() {
                None => false,
                Some(mode) if mode == "selected" => false,
                Some(mode) if mode == "full" && qsa.is_some() => true,
                _ => return Err(
                    "DAFLASH_QSA_MODE must be selected or full (full requires DAFLASH_QSA_CUBIN)"
                        .into(),
                ),
            };
        let gdn = env("DAFLASH_GDN_CUBIN").map(PathBuf::from);
        let hc = env("DAFLASH_HC_CUBIN").map(PathBuf::from);
        if capture && (qsa.is_some() || gdn.is_some() || hc.is_some()) {
            return Err("slice capture requires CPU-only eval".into());
        }
        if hc.is_some() && qsa.is_none() && gdn.is_none() {
            return Err("DAFLASH_HC_CUBIN requires a QSA or GDN mixer eval".into());
        }
        if qsa.is_none() && gdn.is_none() {
            return Ok(Self {
                experts,
                ..Self::default()
            });
        }
        let preset = match env("DAFLASH_QSA_KERNEL") {
            None => "ordinary".to_owned(),
            Some(value) => value
                .into_string()
                .map_err(|_| "DAFLASH_QSA_KERNEL must be ordinary or online")?,
        };
        // Only a session with a mixer reads this, like every other selector
        // here: an unused setting must not fail a CPU-only eval.
        let qsa_prefill = match env(PREFILL_KERNEL_ENV).as_deref() {
            None => QsaPrefillKernel::Auto,
            Some(value) if value == "auto" => QsaPrefillKernel::Auto,
            Some(value) if value == "ordinary" => QsaPrefillKernel::Ordinary,
            _ => return Err("DAFLASH_QSA_PREFILL_KERNEL must be auto or ordinary".into()),
        };
        let gdn = gdn
            .map(|path| {
                let all = layers(
                    env("DAFLASH_GDN_LAYERS"),
                    "layer0",
                    "DAFLASH_GDN_LAYERS must be layer0 or all",
                )?;
                Ok::<_, String>((path, all))
            })
            .transpose()?;
        let qsa = qsa
            .map(|path| {
                let all = layers(
                    env("DAFLASH_QSA_LAYERS"),
                    "layer3",
                    "DAFLASH_QSA_LAYERS must be layer3 or all",
                )?;
                Ok::<_, String>((path, preset, all, full))
            })
            .transpose()?;
        Ok(Self {
            qsa,
            gdn,
            hc,
            experts,
            qsa_prefill,
            ..Self::default()
        })
    }

    pub fn has_mixers(&self) -> bool {
        self.qsa.is_some() || self.gdn.is_some()
    }

    pub fn qsa(&self) -> Option<(&Path, &str, bool, bool)> {
        self.qsa
            .as_ref()
            .map(|(path, preset, all, full)| (path.as_path(), preset.as_str(), *all, *full))
    }

    pub fn gdn(&self) -> Option<(&Path, bool)> {
        self.gdn.as_ref().map(|(path, all)| (path.as_path(), *all))
    }

    pub fn hc(&self) -> Option<&Path> {
        self.hc.as_deref()
    }
    pub fn experts(&self) -> Option<&Path> {
        self.experts.as_deref()
    }
    pub fn head(&self) -> Option<&Path> {
        self.head.as_deref()
    }
    /// Resolved dense prompt chunk width. `None` leaves serving token-by-token.
    pub fn prefill(&self) -> Option<usize> {
        self.prefill
    }

    pub(crate) fn layer_prefill_min(&self) -> Option<usize> {
        self.layer_prefill_min
    }

    /// The prompt-attention implementation a resolved session may run.
    pub(crate) fn qsa_prefill_kernel(&self) -> QsaPrefillKernel {
        self.qsa_prefill
    }

    pub(crate) fn expert_policy(&self) -> Option<ExpertOptions> {
        self.expert_policy
    }
}

/// The serving continuation supports either dense chunks or scalar prefill.
/// Eval's disposable non-dense chunk path has a separate contract.
fn serve_prefill_width(
    preset: bool,
    width: Option<OsString>,
    dense: Option<OsString>,
) -> Result<Option<usize>, String> {
    let dense = match dense.as_deref() {
        None => None,
        Some(value) if value == "0" => Some(false),
        Some(value) if value == "1" => Some(true),
        Some(_) => return Err("DAFLASH_DENSE_PREFILL must be 0 or 1 for serving".into()),
    };
    let width = width
        .map(|value| {
            value
                .to_str()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&width| {
                    width == 0 || (2..=crate::cpu::GpuMixerEval::PREFILL_MAX_CHUNK).contains(&width)
                })
                .ok_or(
                    "DAFLASH_HYBRID_PREFILL must be 0 or a chunk width from 2 to 512 for serving",
                )
        })
        .transpose()?;
    let dense_enabled = dense.unwrap_or(preset);
    match width {
        Some(0) if dense == Some(true) => {
            Err("DAFLASH_DENSE_PREFILL=1 conflicts with DAFLASH_HYBRID_PREFILL=0".into())
        }
        Some(0) => Ok(None),
        Some(width) if dense_enabled => Ok(Some(width)),
        Some(_) => Err(
            "chunked serving requires DAFLASH_DENSE_PREFILL=1; use width 0 for scalar prefill"
                .into(),
        ),
        None if dense_enabled && preset => Ok(Some(32)),
        None if dense_enabled => {
            Err("DAFLASH_DENSE_PREFILL=1 requires DAFLASH_HYBRID_PREFILL".into())
        }
        None => Ok(None),
    }
}

fn preset_value(dir: &Path, key: &str) -> Option<OsString> {
    let image = match key {
        "DAFLASH_QSA_CUBIN" => "qsa.cubin",
        "DAFLASH_GDN_CUBIN" => "gdn.cubin",
        "DAFLASH_HC_CUBIN" => "hc.cubin",
        "DAFLASH_EXPERT_CUBIN" => "experts.cubin",
        "DAFLASH_HEAD_CUBIN" => "head_q6_v2.cubin",
        "DAFLASH_QSA_MODE" => return Some("full".into()),
        "DAFLASH_QSA_LAYERS" | "DAFLASH_GDN_LAYERS" => return Some("all".into()),
        "DAFLASH_EXPERT_MISS" => return Some("device".into()),
        "DAFLASH_EXPERT_PROJECTION" => return Some("prepared".into()),
        "DAFLASH_EXPERT_STORAGE" => return Some("arena".into()),
        "DAFLASH_EXPERT_COMBINE" => return Some("host".into()),
        "DAFLASH_EXPERT_BATCH" | PREFILL_PRESSURE_ENV => return Some("1".into()),
        _ => return None,
    };
    Some(dir.join(image).into_os_string())
}

fn expert_image(env: impl Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    env("DAFLASH_EXPERT_CUBIN")
        .map(PathBuf::from)
        .ok_or_else(|| "--gpu-experts requires DAFLASH_EXPERT_CUBIN".into())
}

fn layers(value: Option<OsString>, single: &str, message: &str) -> Result<bool, String> {
    match value.as_deref() {
        None => Ok(false),
        Some(value) if value == single => Ok(false),
        Some(value) if value == "all" => Ok(true),
        _ => Err(message.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    fn opts(vars: &[(&str, &str)], capture: bool) -> Result<HybridOptions, String> {
        HybridOptions::parse(
            |k| {
                vars.iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, v)| v.into())
            },
            None,
            capture,
        )
    }

    #[test]
    fn preset_matches_qualified_explicit_environment() {
        let dir = Path::new("/cubin");
        let explicit = [
            ("DAFLASH_QSA_CUBIN", "/cubin/qsa.cubin"),
            ("DAFLASH_GDN_CUBIN", "/cubin/gdn.cubin"),
            ("DAFLASH_HC_CUBIN", "/cubin/hc.cubin"),
            ("DAFLASH_EXPERT_CUBIN", "/cubin/experts.cubin"),
            ("DAFLASH_HEAD_CUBIN", "/cubin/head_q6_v2.cubin"),
            ("DAFLASH_QSA_MODE", "full"),
            ("DAFLASH_QSA_LAYERS", "all"),
            ("DAFLASH_GDN_LAYERS", "all"),
            ("DAFLASH_EXPERT_MISS", "device"),
            ("DAFLASH_EXPERT_PROJECTION", "prepared"),
            ("DAFLASH_EXPERT_STORAGE", "arena"),
            ("DAFLASH_EXPERT_COMBINE", "host"),
            ("DAFLASH_EXPERT_BATCH", "1"),
            (PREFILL_PRESSURE_ENV, "1"),
            ("DAFLASH_HYBRID_PREFILL", "32"),
            ("DAFLASH_DENSE_PREFILL", "1"),
        ];
        let mut yaml = HybridOptions::resolve_serve(Some(dir), |_| None).unwrap();
        let env = HybridOptions::resolve_serve(None, |key| {
            explicit
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| (*value).into())
        })
        .unwrap();
        // Only the long-prompt serving policy is preset-only; all device
        // options and the short-prompt chunk width must still match.
        assert_eq!(yaml.layer_prefill_min.take(), Some(512));
        assert_eq!(yaml, env);
        assert_eq!(
            yaml.qsa(),
            Some((Path::new("/cubin/qsa.cubin"), "ordinary", true, true))
        );
        assert_eq!(yaml.head(), Some(Path::new("/cubin/head_q6_v2.cubin")));
        assert_eq!(
            yaml.expert_policy(),
            Some(ExpertOptions {
                miss: Miss::Device,
                projection: ExpertProjection::Prepared,
                arena: true,
                host_combine: true,
                batch: true,
                prefill_pressure: true,
            })
        );
    }

    #[test]
    fn layer_prefill_threshold_requires_inherited_dense_preset() {
        let dir = Path::new("/test/cubins");
        let resolve = |overrides: &[(&str, &str)]| {
            HybridOptions::resolve_serve(Some(dir), |key| {
                overrides
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).into())
            })
        };
        let threshold = "DAFLASH_SERVE_LAYER_PREFILL_MIN";
        for (value, min) in [("0", None), ("512", Some(512)), ("1024", Some(1024))] {
            assert_eq!(
                resolve(&[(threshold, value)]).unwrap().layer_prefill_min(),
                min
            );
        }
        assert_eq!(resolve(&[]).unwrap().layer_prefill_min(), Some(512));
        assert!(resolve(&[(threshold, "511")]).is_err());
        for (key, value, prefill) in [
            ("DAFLASH_HYBRID_PREFILL", "64", Some(64)),
            ("DAFLASH_DENSE_PREFILL", "1", Some(32)),
            ("DAFLASH_DENSE_PREFILL", "0", None),
            ("DAFLASH_EXPERT_BATCH", "0", None),
        ] {
            let options = resolve(&[(threshold, "512"), (key, value)]).unwrap();
            assert_eq!(options.prefill(), prefill);
            assert_eq!(options.layer_prefill_min(), None);
        }
    }

    #[test]
    fn pressure_default_is_preset_only_and_every_explicit_value_wins() {
        let dir = Path::new("/cubin");
        for (value, preset, legacy) in [
            (None, true, false),
            (Some("1"), true, true),
            (Some("0"), false, false),
            (Some(""), false, false),
            (Some("yes"), false, false),
        ] {
            let env = |key: &str| match key {
                PREFILL_PRESSURE_ENV => value.map(Into::into),
                "DAFLASH_EXPERT_CUBIN" => Some("experts.cubin".into()),
                _ => None,
            };
            let enabled = |dir| {
                HybridOptions::resolve_serve(dir, env)
                    .unwrap()
                    .expert_policy()
                    .unwrap()
                    .prefill_pressure
            };
            assert_eq!(enabled(Some(dir)), preset, "{value:?}");
            assert_eq!(enabled(None), legacy, "{value:?}");
            assert_eq!(
                ExpertOptions::parse(env, Miss::Cpu)
                    .unwrap()
                    .prefill_pressure,
                legacy,
                "{value:?}"
            );
        }
    }

    #[test]
    fn preset_distinguishes_missing_overrides_from_explicit_values() {
        let dir = Path::new("/cubin");
        let served = HybridOptions::resolve_serve(Some(dir), |key| match key {
            "DAFLASH_HEAD_CUBIN" => Some("/alternate/head.cubin".into()),
            "DAFLASH_QSA_MODE" => Some("selected".into()),
            "DAFLASH_EXPERT_MISS" => Some("cpu".into()),
            "DAFLASH_EXPERT_BATCH" => Some("0".into()),
            "DAFLASH_EXPERT_COMBINE" => Some("device".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(served.head(), Some(Path::new("/alternate/head.cubin")));
        assert!(!served.qsa().unwrap().3);
        assert_eq!(served.expert_policy().unwrap().miss, Miss::Cpu);
        assert!(!served.expert_policy().unwrap().host_combine);
        assert!(!served.expert_policy().unwrap().batch);
        assert_eq!(served.prefill(), None);
        for (name, value) in [
            ("DAFLASH_EXPERT_PROJECTION", "invalid"),
            ("DAFLASH_GDN_CUBIN", ""),
            ("DAFLASH_EXPERT_MISS", "invalid"),
        ] {
            assert!(
                HybridOptions::resolve_serve(Some(dir), |key| (key == name).then(|| value.into()))
                    .is_err()
            );
        }
        assert!(HybridOptions::resolve_serve(None, |_| None).is_err());
    }

    #[test]
    fn batch_keeps_legacy_default_and_checks_effective_prerequisites() {
        let dir = Path::new("/cubin");
        assert!(!ExpertOptions::parse(|_| None, Miss::Cpu).unwrap().batch);
        let legacy = HybridOptions::resolve_serve(None, |key| {
            (key == "DAFLASH_EXPERT_CUBIN").then(|| "experts.cubin".into())
        })
        .unwrap();
        assert!(!legacy.expert_policy().unwrap().batch);
        assert_eq!(legacy.prefill(), None);
        for (name, value) in [
            ("DAFLASH_EXPERT_MISS", "cpu"),
            ("DAFLASH_EXPERT_STORAGE", "slabs"),
            ("DAFLASH_EXPERT_PROJECTION", "warp"),
        ] {
            let error =
                HybridOptions::resolve_serve(Some(dir), |key| (key == name).then(|| value.into()))
                    .unwrap_err();
            assert_eq!(
                error,
                "DAFLASH_EXPERT_BATCH=1 requires arena, prepared projection and device misses"
            );
        }
        for value in ["", "true", "2"] {
            let error = HybridOptions::resolve_serve(Some(dir), |key| {
                (key == "DAFLASH_EXPERT_BATCH").then(|| value.into())
            })
            .unwrap_err();
            assert_eq!(error, "DAFLASH_EXPERT_BATCH must be 0 or 1");
        }
    }

    #[test]
    fn serving_prefill_defaults_and_overrides_are_resolved_before_open() {
        let resolve = |preset, width: Option<&str>, dense: Option<&str>| {
            serve_prefill_width(preset, width.map(Into::into), dense.map(Into::into))
        };
        assert_eq!(resolve(true, None, None).unwrap(), Some(32));
        assert_eq!(resolve(false, None, None).unwrap(), None);
        assert_eq!(resolve(true, Some("16"), None).unwrap(), Some(16));
        assert_eq!(resolve(true, Some("0"), None).unwrap(), None);
        assert_eq!(resolve(true, None, Some("0")).unwrap(), None);
        assert_eq!(resolve(true, Some("0"), Some("0")).unwrap(), None);
        assert_eq!(resolve(false, Some("512"), Some("1")).unwrap(), Some(512));
        assert!(resolve(false, None, Some("1")).is_err());
        assert!(resolve(false, Some("32"), None).is_err());
        assert!(resolve(true, Some("2"), Some("0")).is_err());
        assert!(resolve(true, Some("0"), Some("1")).is_err());
        assert!(resolve(true, Some("1"), None).is_err());
        assert!(resolve(true, Some("513"), None).is_err());
        assert!(resolve(true, None, Some("")).is_err());

        let err = HybridOptions::resolve_serve(Some(Path::new("/cubin")), |key| match key {
            "DAFLASH_EXPERT_BATCH" => Some("0".into()),
            "DAFLASH_HYBRID_PREFILL" => Some("32".into()),
            _ => None,
        })
        .unwrap_err();
        assert!(err.contains("dense prefill requires"));
    }

    #[test]
    fn prompt_attention_defaults_to_auto_and_refuses_other_values() {
        let resolve = |value: Option<&str>| {
            let mut vars = vec![
                ("DAFLASH_QSA_CUBIN", "qsa.cubin"),
                ("DAFLASH_QSA_MODE", "full"),
                ("DAFLASH_QSA_LAYERS", "all"),
            ];
            if let Some(value) = value {
                vars.push((PREFILL_KERNEL_ENV, value));
            }
            opts(&vars, false)
        };
        assert_eq!(
            resolve(None).unwrap().qsa_prefill_kernel(),
            QsaPrefillKernel::Auto
        );
        for (value, kernel) in [
            ("auto", QsaPrefillKernel::Auto),
            ("ordinary", QsaPrefillKernel::Ordinary),
        ] {
            assert_eq!(
                resolve(Some(value)).unwrap().qsa_prefill_kernel(),
                kernel,
                "{value}"
            );
        }
        for value in ["", "tiled", "1", "online"] {
            assert_eq!(
                resolve(Some(value)).unwrap_err(),
                "DAFLASH_QSA_PREFILL_KERNEL must be auto or ordinary"
            );
        }
        // Like every other device setting, a CPU-only eval ignores it.
        assert!(opts(&[(PREFILL_KERNEL_ENV, "tiled")], false).is_ok());
    }

    #[test]
    fn disabled_devices_ignore_unused_settings() {
        let opts = opts(
            &[
                ("DAFLASH_EXPERT_CUBIN", "unused.cubin"),
                ("DAFLASH_QSA_LAYERS", "bad"),
                ("DAFLASH_GDN_LAYERS", "bad"),
            ],
            false,
        )
        .unwrap();
        assert!(!opts.has_mixers());
        assert!(opts.experts().is_none());
        assert!(expert_image(|_| None).is_err());
        let experts = HybridOptions::parse(|_| None, Some("experts.cubin".into()), false).unwrap();
        assert!(!experts.has_mixers());
        assert_eq!(experts.experts(), Some(Path::new("experts.cubin")));
    }

    #[test]
    fn captures_defaults_and_owned_non_unicode_paths() {
        let name = OsString::from_vec(b"qsa-\xff.cubin".to_vec());
        let opts = HybridOptions::parse(
            |k| (k == "DAFLASH_QSA_CUBIN").then(|| name.clone()),
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            opts.qsa(),
            Some((Path::new(&name), "ordinary", false, false))
        );
        let opts = self::opts(
            &[
                ("DAFLASH_QSA_CUBIN", "qsa.cubin"),
                ("DAFLASH_QSA_MODE", "full"),
                ("DAFLASH_QSA_KERNEL", "online"),
                ("DAFLASH_QSA_LAYERS", "all"),
                ("DAFLASH_GDN_CUBIN", "gdn.cubin"),
                ("DAFLASH_GDN_LAYERS", "all"),
                ("DAFLASH_HC_CUBIN", "hc.cubin"),
            ],
            false,
        )
        .unwrap();
        assert_eq!(
            opts.qsa(),
            Some((Path::new("qsa.cubin"), "online", true, true))
        );
        assert_eq!(opts.gdn(), Some((Path::new("gdn.cubin"), true)));
        assert_eq!(opts.hc(), Some(Path::new("hc.cubin")));
    }

    #[test]
    fn validates_only_selected_mixer_layers() {
        let opts = opts(
            &[
                ("DAFLASH_GDN_CUBIN", "gdn.cubin"),
                ("DAFLASH_QSA_KERNEL", "unused"),
                ("DAFLASH_QSA_LAYERS", "unused"),
            ],
            false,
        )
        .unwrap();
        assert_eq!(opts.gdn(), Some((Path::new("gdn.cubin"), false)));
        assert!(opts.qsa().is_none());
        assert!(self::opts(&[("DAFLASH_QSA_MODE", "full")], false).is_err());
        assert!(self::opts(&[("DAFLASH_HC_CUBIN", "hc.cubin")], false).is_err());
        assert!(
            self::opts(
                &[
                    ("DAFLASH_GDN_CUBIN", "gdn.cubin"),
                    ("DAFLASH_GDN_LAYERS", "layer3")
                ],
                false
            )
            .is_err()
        );
        assert_eq!(
            self::opts(&[("DAFLASH_HC_CUBIN", "hc.cubin")], true).unwrap_err(),
            "slice capture requires CPU-only eval"
        );
    }
}
