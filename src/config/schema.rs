//! Typed startup fields. Only fields with a real startup caller are known, an
//! unknown or repeated key is an error, and a value must use the scalar style
//! its type requires: plain decimal for a count, `env:NAME` for a reference.
//!
//! The Panel can report these fields, but this module neither resolves the
//! environment reference nor binds a listener, model or slot pool.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use super::ConfigError;
use super::source::Source;
use super::yaml::{Node, Scalar};
use crate::profiles::{LoopedAdapterPolicy, MAX_QUALIFIED_PASSES, PolicyError};

/// Largest context a release profile can serve; the `serve` CLI checks the
/// same bound.
pub const MAX_CONTEXT: usize = 4096;

/// Default completion budget the wire applies when a request names none. It is
/// small because the Panel may hot-apply it and every request reserves it.
pub const DEFAULT_MAX_TOKENS: usize = 256;

/// Largest completion budget the Panel may persist.
pub(super) const MAX_DEFAULT_MAX_TOKENS: usize = 4096;
const MAX_AUTH_NAME: usize = 128;
const BYTES_PER_MIB: usize = 1 << 20;
/// Longest adapter path or base revision this module keeps.
const MAX_LOOPED_PATH: usize = 4096;
const MAX_BASE_REVISION: usize = 256;
/// A SHA-256 digest as lowercase hexadecimal.
const SHA256_HEX: usize = 64;
/// Operator default when `looped_adapter.default_passes` is omitted.
const DEFAULT_LOOPED_PASSES: u32 = 2;

const PATH_GPU_HYBRID: &str = "gpu.hybrid";
const PATH_GPU_CUBINS: &str = "gpu.hybrid.cubin_dir";
const PATH_CONTEXT: &str = "profiles.context_limit";
const PATH_SLOTS: &str = "slots.limit";
const PATH_STATE: &str = "scheduler.state_budget_mib";
const PATH_AUTH: &str = "panel.operator_token_ref";
const PATH_REVISION: &str = "daflash_meta.revision";
const PATH_WIRE: &str = "wire.default_max_tokens";
const PATH_LOOPED: &str = "looped_adapter";
const PATH_LOOPED_PATH: &str = "looped_adapter.path";
const PATH_LOOPED_SHA256: &str = "looped_adapter.sha256";
const PATH_LOOPED_BASE: &str = "looped_adapter.base_revision";
const PATH_LOOPED_MAX: &str = "looped_adapter.max_passes";
const PATH_LOOPED_DEFAULT: &str = "looped_adapter.default_passes";
const PATH_LOOPED_QUALIFIED: &str = "looped_adapter.qualified_passes";

/// Startup settings with their defaults. A `profiles.context_limit` stays
/// unset until an operator states one, because the release has no default that
/// a model identity would justify.
#[derive(Debug, PartialEq, Eq)]
pub struct StartupOptions {
    context_limit: Option<usize>,
    slot_limit: usize,
    state_budget_mib: usize,
    default_max_tokens: usize,
    auth_ref: Option<AuthRef>,
    /// One recurrent-depth adapter (PRO-07). Configured here; loading,
    /// verification and qualification happen outside this module.
    looped_adapter: Option<LoopedAdapterConfig>,
    hybrid_cubin_dir: Option<HybridCubinDir>,
    revision: u64,
    /// Present when the options were read from a file. It keeps the resolved
    /// location, the exact validated bytes and the opened file's identity and
    /// baseline so the store can rewrite two values without re-encoding the
    /// operator's document; all of it stays private.
    source: Option<Source>,
}

impl Default for StartupOptions {
    fn default() -> Self {
        Self {
            context_limit: None,
            slot_limit: crate::slots::DEFAULT_SLOT_CAP,
            state_budget_mib: crate::serving::DEFAULT_STATE_BUDGET_MIB,
            default_max_tokens: DEFAULT_MAX_TOKENS,
            auth_ref: None,
            looped_adapter: None,
            hybrid_cubin_dir: None,
            revision: 0,
            source: None,
        }
    }
}

impl StartupOptions {
    /// The revision the operator last persisted; zero when the key is omitted.
    /// Deriving a wire revision from these bytes is the store's decision.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn context_limit(&self) -> Option<usize> {
        self.context_limit
    }

    pub fn slot_limit(&self) -> usize {
        self.slot_limit
    }

    pub fn state_budget_mib(&self) -> usize {
        self.state_budget_mib
    }

    /// The persisted completion budget, or [`DEFAULT_MAX_TOKENS`] when the key
    /// is omitted.
    pub fn default_max_tokens(&self) -> usize {
        self.default_max_tokens
    }

    /// Always `Some` after validation; the arithmetic is kept explicit so the
    /// ceiling cannot become an unchecked multiply.
    pub fn state_budget_bytes(&self) -> Option<usize> {
        self.state_budget_mib.checked_mul(BYTES_PER_MIB)
    }

    pub fn auth_ref(&self) -> Option<&AuthRef> {
        self.auth_ref.as_ref()
    }

    /// The configured recurrent-depth adapter, when the operator declared one.
    pub fn looped_adapter(&self) -> Option<&LoopedAdapterConfig> {
        self.looped_adapter.as_ref()
    }

    /// An explicit opt-in to the validated single-slot hybrid preset.
    pub fn hybrid_cubin_dir(&self) -> Option<&Path> {
        self.hybrid_cubin_dir.as_ref().map(|dir| dir.0.as_path())
    }

    /// The file these options were read from, if any. Redacted on purpose: a
    /// caller needs it to persist a change, not to print it.
    pub(super) fn source(&self) -> Option<&Source> {
        self.source.as_ref()
    }

    pub(super) fn attach_source(&mut self, source: Source) {
        self.source = Some(source);
    }
}

#[derive(PartialEq, Eq)]
struct HybridCubinDir(PathBuf);

impl fmt::Debug for HybridCubinDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HybridCubinDir([redacted])")
    }
}

/// A startup credential reference. Only the environment is named; the value is
/// resolved by startup and never printed, serialized into status or copied
/// into an error.
#[derive(Clone, PartialEq, Eq)]
pub struct AuthRef(String);

impl fmt::Debug for AuthRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AuthRef([redacted])")
    }
}

impl AuthRef {
    /// Accept `env:NAME` with an uppercase ASCII environment name.
    pub fn parse(text: &str) -> Option<Self> {
        let name = text.strip_prefix("env:")?;
        let mut bytes = name.bytes();
        let first = bytes.next()?;
        ((first.is_ascii_uppercase() || first == b'_')
            && name.len() <= MAX_AUTH_NAME
            && bytes.all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_'))
        .then(|| Self(text.to_owned()))
    }

    /// The environment name, for startup's authorized lookup. Never the value.
    pub fn env_name(&self) -> &str {
        &self.0[4..]
    }
}

/// One recurrent-depth adapter (PRO-07) exactly as the operator declared it.
/// This module validates the syntax and the pass bounds; it reads no file,
/// hashes nothing and claims no qualification. `path`, `sha256` and
/// `base_revision` are operator input, so `Debug` reports them redacted.
#[derive(PartialEq, Eq)]
pub struct LoopedAdapterConfig {
    path: String,
    sha256: String,
    base_revision: String,
    policy: LoopedAdapterPolicy,
}

impl fmt::Debug for LoopedAdapterConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LoopedAdapterConfig([redacted])")
    }
}

impl LoopedAdapterConfig {
    /// Where the operator says the overlay is. Nothing opens it here.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The declared overlay digest as the operator spelled it.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// The base revision the overlay is pinned against.
    pub fn base_revision(&self) -> &str {
        &self.base_revision
    }

    /// The typed bounds and digest this route serves.
    pub fn policy(&self) -> &LoopedAdapterPolicy {
        &self.policy
    }
}

pub(super) fn read(root: &Node) -> Result<StartupOptions, ConfigError> {
    let Some(groups) = root.mapping() else {
        return Err(ConfigError::general("the document is a mapping"));
    };
    let mut options = StartupOptions::default();
    let mut slots_explicit = false;
    for (group, value) in groups {
        if group == PATH_LOOPED {
            options.looped_adapter = Some(looped_adapter(value)?);
            continue;
        }
        let section: &'static str = match group.as_str() {
            "gpu" => "gpu",
            "profiles" => "profiles",
            "slots" => "slots",
            "scheduler" => "scheduler",
            "panel" => "panel",
            "wire" => "wire",
            "daflash_meta" => "daflash_meta",
            _ => return Err(ConfigError::unexpected(group.clone())),
        };
        let Some(fields) = value.mapping() else {
            return Err(ConfigError::field(section, "a section is a mapping"));
        };
        for (name, field) in fields {
            match (section, name.as_str()) {
                ("profiles", "context_limit") => {
                    options.context_limit = Some(count(field, PATH_CONTEXT, 1, MAX_CONTEXT)?);
                }
                ("gpu", "hybrid") => options.hybrid_cubin_dir = Some(hybrid_dir(field)?),
                ("slots", "limit") => {
                    slots_explicit = true;
                    options.slot_limit =
                        count(field, PATH_SLOTS, 1, crate::slots::DEFAULT_SLOT_CAP)?;
                }
                ("scheduler", "state_budget_mib") => {
                    options.state_budget_mib = count(field, PATH_STATE, 1, usize::MAX)?;
                    if options
                        .state_budget_mib
                        .checked_mul(BYTES_PER_MIB)
                        .is_none()
                    {
                        return Err(ConfigError::field(PATH_STATE, "the byte budget overflows"));
                    }
                }
                ("panel", "operator_token_ref") => {
                    let value = plain(field, PATH_AUTH)?;
                    options.auth_ref = Some(AuthRef::parse(&value.text).ok_or_else(|| {
                        ConfigError::field(PATH_AUTH, "expected env:NAME for an environment name")
                    })?);
                }
                ("wire", "default_max_tokens") => {
                    options.default_max_tokens =
                        count(field, PATH_WIRE, 1, MAX_DEFAULT_MAX_TOKENS)?;
                }
                ("daflash_meta", "revision") => {
                    let value = plain(field, PATH_REVISION)?;
                    if value.text.len() > 1 && value.text.starts_with('0') {
                        return Err(ConfigError::field(
                            PATH_REVISION,
                            "expected canonical decimal without leading zeros",
                        ));
                    }
                    options.revision = decimal(&value.text).ok_or_else(|| {
                        ConfigError::field(PATH_REVISION, "expected a decimal integer")
                    })?;
                }
                _ => return Err(ConfigError::unexpected(format!("{section}.{name}"))),
            }
        }
    }
    if options.hybrid_cubin_dir.is_some() && !slots_explicit {
        options.slot_limit = 1;
    }
    Ok(options)
}

fn hybrid_dir(section: &Node) -> Result<HybridCubinDir, ConfigError> {
    let fields = section
        .mapping()
        .ok_or_else(|| ConfigError::field(PATH_GPU_HYBRID, "a section is a mapping"))?;
    let mut dir = None;
    for (key, field) in fields {
        if key != "cubin_dir" {
            return Err(ConfigError::unexpected(format!("{PATH_GPU_HYBRID}.{key}")));
        }
        let path = PathBuf::from(text(
            field,
            PATH_GPU_CUBINS,
            MAX_LOOPED_PATH,
            "the path is longer than 4096 bytes",
        )?);
        if !path.is_absolute() {
            return Err(ConfigError::field(
                PATH_GPU_CUBINS,
                "expected an absolute directory path",
            ));
        }
        dir = Some(HybridCubinDir(path));
    }
    dir.ok_or_else(|| ConfigError::field(PATH_GPU_CUBINS, MISSING))
}

fn plain<'a>(field: &'a Node, path: &'static str) -> Result<&'a Scalar, ConfigError> {
    let Node::Scalar(value) = field else {
        return Err(ConfigError::field(path, "expected one scalar value"));
    };
    if !value.plain {
        return Err(ConfigError::field(path, "expected an unquoted value"));
    }
    Ok(value)
}

fn count(field: &Node, path: &'static str, min: usize, max: usize) -> Result<usize, ConfigError> {
    let value = plain(field, path)?;
    let parsed = decimal(&value.text)
        .and_then(|number| usize::try_from(number).ok())
        .ok_or_else(|| ConfigError::field(path, "expected a decimal integer"))?;
    if !(min..=max).contains(&parsed) {
        return Err(ConfigError::field(path, "out of range"));
    }
    Ok(parsed)
}

fn decimal(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Read the one declared adapter. Paths, revisions and the digest are operator
/// input and never reach an error or a `Debug` report. A missing required
/// field, a value of the wrong scalar style, an out-of-bounds count, an
/// unordered qualified list and a digest that is not 64 lowercase hexadecimal
/// characters are all rejections; nothing is repaired.
fn looped_adapter(section: &Node) -> Result<LoopedAdapterConfig, ConfigError> {
    let Some(fields) = section.mapping() else {
        return Err(ConfigError::field(PATH_LOOPED, "a section is a mapping"));
    };
    let mut path = None;
    let mut sha256 = None;
    let mut base_revision = None;
    let mut max_passes = None;
    let mut default_passes = None;
    let mut qualified_passes = Vec::new();
    for (name, field) in fields {
        match name.as_str() {
            "path" => {
                path = Some(text(
                    field,
                    PATH_LOOPED_PATH,
                    MAX_LOOPED_PATH,
                    "the path is longer than 4096 bytes",
                )?)
            }
            "sha256" => sha256 = Some(digest(field)?),
            "base_revision" => {
                base_revision = Some(text(
                    field,
                    PATH_LOOPED_BASE,
                    MAX_BASE_REVISION,
                    "the revision is longer than 256 bytes",
                )?)
            }
            "max_passes" => {
                max_passes = Some(count(field, PATH_LOOPED_MAX, 1, u32::MAX as usize)? as u32)
            }
            "default_passes" => {
                default_passes =
                    Some(count(field, PATH_LOOPED_DEFAULT, 1, u32::MAX as usize)? as u32)
            }
            "qualified_passes" => {
                qualified_passes = passes(field)?;
            }
            _ => return Err(ConfigError::unexpected(format!("{PATH_LOOPED}.{name}"))),
        }
    }
    let path = path.ok_or_else(|| ConfigError::field(PATH_LOOPED_PATH, MISSING))?;
    let (sha256, digest) = sha256.ok_or_else(|| ConfigError::field(PATH_LOOPED_SHA256, MISSING))?;
    let base_revision =
        base_revision.ok_or_else(|| ConfigError::field(PATH_LOOPED_BASE, MISSING))?;
    let max_passes = max_passes.ok_or_else(|| ConfigError::field(PATH_LOOPED_MAX, MISSING))?;
    let policy = LoopedAdapterPolicy::new(
        digest,
        default_passes.unwrap_or(DEFAULT_LOOPED_PASSES),
        max_passes,
        qualified_passes,
    )
    .map_err(policy_rejection)?;
    Ok(LoopedAdapterConfig {
        path,
        sha256,
        base_revision,
        policy,
    })
}

const MISSING: &str = "the key is required";

/// One path or revision: an unquoted, nonempty, bounded scalar.
fn text(
    field: &Node,
    path: &'static str,
    max: usize,
    too_long: &'static str,
) -> Result<String, ConfigError> {
    let value = plain(field, path)?;
    if value.text.is_empty() {
        return Err(ConfigError::field(path, "expected a nonempty value"));
    }
    if value.text.len() > max {
        return Err(ConfigError::field(path, too_long));
    }
    Ok(value.text.clone())
}

/// `sha256` keeps the operator's spelling for display and yields the bytes the
/// policy pins, so the two can never disagree.
fn digest(field: &Node) -> Result<(String, [u8; 32]), ConfigError> {
    let value = plain(field, PATH_LOOPED_SHA256)?;
    let Some(bytes) = hex(&value.text) else {
        return Err(ConfigError::field(
            PATH_LOOPED_SHA256,
            "expected 64 lowercase hexadecimal characters",
        ));
    };
    Ok((value.text.clone(), bytes))
}

fn hex(text: &str) -> Option<[u8; 32]> {
    if text.len() != SHA256_HEX {
        return None;
    }
    let mut bytes = [0u8; 32];
    for (slot, pair) in bytes.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

/// Lowercase only, so one digest has one spelling in a config file.
fn nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// A block list of pass counts. Ascending, uniqueness and the bound against
/// `max_passes` stay with [`LoopedAdapterPolicy::new`], so both readers agree.
fn passes(field: &Node) -> Result<Vec<u32>, ConfigError> {
    let Node::Seq(items) = field else {
        return Err(ConfigError::field(
            PATH_LOOPED_QUALIFIED,
            "expected a block list of pass counts",
        ));
    };
    if items.len() > MAX_QUALIFIED_PASSES {
        return Err(ConfigError::field(
            PATH_LOOPED_QUALIFIED,
            "is longer than the 64-entry bound",
        ));
    }
    items
        .iter()
        .map(|item| {
            if !item.plain {
                return Err(ConfigError::field(
                    PATH_LOOPED_QUALIFIED,
                    "expected an unquoted pass count",
                ));
            }
            if item.text.len() > 1 && item.text.starts_with('0') {
                return Err(ConfigError::field(
                    PATH_LOOPED_QUALIFIED,
                    "expected canonical decimal without leading zeros",
                ));
            }
            decimal(&item.text)
                .and_then(|number| u32::try_from(number).ok())
                .ok_or_else(|| {
                    ConfigError::field(PATH_LOOPED_QUALIFIED, "expected a decimal integer")
                })
        })
        .collect()
}

/// The constructor's rejection as the field path it came from. Every reason is
/// static, so no configured value reaches a log line.
fn policy_rejection(error: PolicyError) -> ConfigError {
    match error {
        PolicyError::InvalidPassBounds { .. } => ConfigError::field(
            PATH_LOOPED_DEFAULT,
            "expected a pass count in 1..=max_passes",
        ),
        PolicyError::TooManyQualifiedPasses { .. } => {
            ConfigError::field(PATH_LOOPED_QUALIFIED, "is longer than the 64-entry bound")
        }
        _ => ConfigError::field(
            PATH_LOOPED_QUALIFIED,
            "expected strictly ascending counts within 1..=max_passes",
        ),
    }
}
