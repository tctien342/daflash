//! API-07 startup configuration: a bounded, strict YAML subset and the typed
//! startup fields the release reads. Parsing is side-effect free. The file
//! side keeps the resolved location, the exact validated bytes and the opened
//! file's identity and baseline so `store` can replace two values atomically,
//! and reading never writes.
//!
//! The accepted subset is one UTF-8 document of two-space block mappings,
//! scalar values, `- ` block lists and `#` comments. Anchors, aliases, tags,
//! flow collections, block scalars, directives, merge keys, document markers
//! and multiple documents are rejected. Keys are plain ASCII
//! (`A-Za-z0-9_.-`), an unknown or duplicated key is an error, and every value
//! is validated against its typed field.
//!
//! Proposed Panel status shape for the later apply/status step, not published
//! here: one entry per descriptor with its `path`, effective value, `secret`,
//! `mutable` and a static `reason` when the runtime cannot apply a change.
//! `panel.operator_token_ref` reports as secret with no effective value.

use std::fmt;
use std::path::Path;

mod schema;
mod source;
mod store;
#[cfg(test)]
mod tests;
mod yaml;

pub use schema::{AuthRef, DEFAULT_MAX_TOKENS, LoopedAdapterConfig, MAX_CONTEXT, StartupOptions};
pub(crate) use store::{ApplyError, ApplyOutcome, ApplyStore};

/// Largest configuration file this module reads. A longer file is rejected
/// instead of being loaded into memory.
pub const MAX_CONFIG_BYTES: u64 = 256 * 1024;

/// A rejection carries one enumerated path or unexpected key and a static
/// reason. Raw values never become part of an error, so a malformed secret
/// reference cannot leak through a log line.
#[derive(Clone, PartialEq, Eq)]
pub struct ConfigError {
    /// An enumerated setting path.
    pub path: Option<&'static str>,
    /// A parsed dotted key that is not a startup setting.
    pub key: Option<String>,
    pub reason: &'static str,
    /// One-based line for a YAML syntax error.
    pub line: Option<u32>,
}

impl ConfigError {
    pub(super) const fn general(reason: &'static str) -> Self {
        Self {
            path: None,
            key: None,
            reason,
            line: None,
        }
    }

    pub(super) const fn at(line: u32, reason: &'static str) -> Self {
        Self {
            path: None,
            key: None,
            reason,
            line: Some(line),
        }
    }

    pub(super) const fn field(path: &'static str, reason: &'static str) -> Self {
        Self {
            path: Some(path),
            key: None,
            reason,
            line: None,
        }
    }

    pub(super) fn unexpected(key: String) -> Self {
        Self {
            path: None,
            key: Some(key),
            reason: "not a startup setting",
            line: None,
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: ")?;
        }
        match (&self.path, &self.key) {
            (Some(path), _) => write!(f, "{path}: ")?,
            // An unknown key is document text, so a log line only says that
            // the key is unknown; the parsed key stays available to callers.
            (None, Some(_)) => f.write_str("unknown key: ")?,
            (None, None) => {}
        }
        f.write_str(self.reason)
    }
}

impl fmt::Debug for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl std::error::Error for ConfigError {}

impl StartupOptions {
    /// Parse and validate one configuration document.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ConfigError> {
        if bytes.len() as u64 > MAX_CONFIG_BYTES {
            return Err(ConfigError::general("configuration is larger than 256 KiB"));
        }
        schema::read(&yaml::parse(bytes)?.root)
    }

    /// Read one file through a bounded reader, then validate it. The selected
    /// path is resolved once, so a symlink is followed; the file is read only
    /// and nothing is created or replaced. The options keep the resolved
    /// location and the exact bytes, so [`ApplyStore::from_startup`] can
    /// persist a change.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let source = source::Source::read(path)?;
        let mut options = Self::from_bytes(source.bytes())?;
        options.attach_source(source);
        Ok(options)
    }
}
