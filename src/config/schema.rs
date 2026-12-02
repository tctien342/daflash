//! Typed startup fields. Only fields with a real startup caller are known, an
//! unknown or repeated key is an error, and a value must use the scalar style
//! its type requires: plain decimal for a count, `env:NAME` for a reference.
//!
//! The Panel can report these fields, but this module neither resolves the
//! environment reference nor binds a listener, model or slot pool.

use std::fmt;

use super::ConfigError;
use super::source::Source;
use super::yaml::{Node, Scalar};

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

const PATH_CONTEXT: &str = "profiles.context_limit";
const PATH_SLOTS: &str = "slots.limit";
const PATH_STATE: &str = "scheduler.state_budget_mib";
const PATH_AUTH: &str = "panel.operator_token_ref";
const PATH_REVISION: &str = "daflash_meta.revision";
const PATH_WIRE: &str = "wire.default_max_tokens";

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

    /// The file these options were read from, if any. Redacted on purpose: a
    /// caller needs it to persist a change, not to print it.
    pub(super) fn source(&self) -> Option<&Source> {
        self.source.as_ref()
    }

    pub(super) fn attach_source(&mut self, source: Source) {
        self.source = Some(source);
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

pub(super) fn read(root: &Node) -> Result<StartupOptions, ConfigError> {
    let Some(groups) = root.mapping() else {
        return Err(ConfigError::general("the document is a mapping"));
    };
    let mut options = StartupOptions::default();
    for (group, value) in groups {
        let section: &'static str = match group.as_str() {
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
                ("slots", "limit") => {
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
    Ok(options)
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
