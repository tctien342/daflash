//! AUX-03 helper state: bounded regex, request settings and the session scratchpad.
//!
//! The registry decides which helpers a request may see, keeps one scratchpad per
//! session scope and journals the boundary at which each effort change takes
//! effect. These types hold only that state: no I/O, no provider policy and no
//! journal of their own.

use std::collections::BTreeMap;
use std::time::Instant;

/// Caps bound one call's cost. A rejected call changes no state and returns no
/// partial result.
const MAX_PATTERN_BYTES: usize = 4 * 1024;
const MAX_TEXT_BYTES: usize = 64 * 1024;
/// Compile cost is bounded apart from the linear-time match.
const MAX_PROGRAM_BYTES: usize = 1 << 20;
const MAX_DFA_BYTES: usize = 1 << 20;

const MAX_TEMPERATURE: f64 = 2.0;

const MAX_SCRATCHPAD_ENTRIES: usize = 32;
const MAX_SCRATCHPAD_KEY_BYTES: usize = 64;
const MAX_SCRATCHPAD_VALUE_BYTES: usize = 4 * 1024;
const MAX_SCRATCHPAD_BYTES: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum HelperError {
    PatternTooLarge,
    TextTooLarge,
    InvalidPattern,
    DeadlineExceeded,
    InvalidTemperature,
    UnknownReasoningEffort,
    InvalidScratchpadKey,
    ScratchpadLimit,
    InvalidZoneName,
    ZoneUnavailable,
    InvalidZoneData,
    TimestampOutOfRange,
}

/// An opaque runtime probe; this build has no runtime to report on.
pub(super) fn runtime_status() -> &'static str {
    "unavailable"
}

/// Match `pattern` against `text` within the caller's deadline.
///
/// The pattern and the text are capped before either is touched, the compiled
/// program and its DFA are capped during the build, and the deadline is checked
/// before the build and after the match. `regex` matches in linear time, so the
/// input cap is the match bound. A match that finishes after the deadline is
/// reported as expired rather than as its result.
pub(super) fn regex_is_match(
    pattern: &str,
    text: &str,
    deadline: Instant,
) -> Result<bool, HelperError> {
    if pattern.len() > MAX_PATTERN_BYTES {
        return Err(HelperError::PatternTooLarge);
    }
    if text.len() > MAX_TEXT_BYTES {
        return Err(HelperError::TextTooLarge);
    }
    if Instant::now() >= deadline {
        return Err(HelperError::DeadlineExceeded);
    }
    let compiled = match regex::RegexBuilder::new(pattern)
        .size_limit(MAX_PROGRAM_BYTES)
        .dfa_size_limit(MAX_DFA_BYTES)
        .build()
    {
        Ok(compiled) => compiled,
        // A build that outlived the deadline reports the deadline, not the pattern.
        Err(_) if Instant::now() >= deadline => return Err(HelperError::DeadlineExceeded),
        Err(_) => return Err(HelperError::InvalidPattern),
    };
    if Instant::now() >= deadline {
        return Err(HelperError::DeadlineExceeded);
    }
    let matched = compiled.is_match(text);
    if Instant::now() >= deadline {
        return Err(HelperError::DeadlineExceeded);
    }
    Ok(matched)
}

/// The temperature and effort one request asked for.
///
/// A value is set only when the client asked for it; absent means the template
/// default applies. Nothing here is shared between requests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct RequestSettings {
    temperature: Option<f64>,
    reasoning_effort: Option<&'static str>,
}

impl RequestSettings {
    pub(super) fn set_temperature(&mut self, temperature: f64) -> Result<(), HelperError> {
        if !temperature.is_finite() || !(0.0..=MAX_TEMPERATURE).contains(&temperature) {
            return Err(HelperError::InvalidTemperature);
        }
        self.temperature = Some(temperature);
        Ok(())
    }

    pub(super) fn set_reasoning_effort(&mut self, effort: &str) -> Result<(), HelperError> {
        self.reasoning_effort = Some(match effort {
            "low" => "low",
            "medium" => "medium",
            "high" => "high",
            _ => return Err(HelperError::UnknownReasoningEffort),
        });
        Ok(())
    }

    pub(super) fn temperature(&self) -> Option<f64> {
        self.temperature
    }

    pub(super) fn reasoning_effort(&self) -> Option<&'static str> {
        self.reasoning_effort
    }
}

struct Entry {
    version: u64,
    value: String,
}

/// One session's scratchpad.
///
/// The registry creates one per session scope, so two sessions never observe
/// each other's entries. `version` advances on every accepted write and an entry
/// keeps the version it was written at, which lets a reader tell a later value
/// from an earlier one.
#[derive(Default)]
pub(super) struct Scratchpad {
    version: u64,
    bytes: usize,
    entries: BTreeMap<String, Entry>,
}

impl Scratchpad {
    pub(super) fn put(&mut self, key: &str, value: &str) -> Result<u64, HelperError> {
        if key.is_empty() || key.len() > MAX_SCRATCHPAD_KEY_BYTES {
            return Err(HelperError::InvalidScratchpadKey);
        }
        if value.len() > MAX_SCRATCHPAD_VALUE_BYTES {
            return Err(HelperError::ScratchpadLimit);
        }
        let replaced = self.entries.get(key).map_or(0, |entry| entry.value.len());
        let bytes = self.bytes - replaced + value.len();
        if bytes > MAX_SCRATCHPAD_BYTES
            || (!self.entries.contains_key(key) && self.entries.len() == MAX_SCRATCHPAD_ENTRIES)
        {
            return Err(HelperError::ScratchpadLimit);
        }
        self.version += 1;
        self.bytes = bytes;
        self.entries.insert(
            key.to_owned(),
            Entry {
                version: self.version,
                value: value.to_owned(),
            },
        );
        Ok(self.version)
    }

    /// The stored value and the session version at which it was written.
    pub(super) fn get(&self, key: &str) -> Option<(u64, &str)> {
        self.entries
            .get(key)
            .map(|entry| (entry.version, entry.value.as_str()))
    }

    pub(super) fn version(&self) -> u64 {
        self.version
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn deadline_in(millis: u64) -> Instant {
        Instant::now() + Duration::from_millis(millis)
    }

    #[test]
    fn regex_rejects_oversized_input_expired_deadline_and_bad_pattern() {
        let pattern = "a".repeat(MAX_PATTERN_BYTES + 1);
        assert_eq!(
            regex_is_match(&pattern, "a", deadline_in(1_000)),
            Err(HelperError::PatternTooLarge)
        );
        let text = "a".repeat(MAX_TEXT_BYTES + 1);
        assert_eq!(
            regex_is_match("a", &text, deadline_in(1_000)),
            Err(HelperError::TextTooLarge)
        );
        let expired = Instant::now() - Duration::from_millis(1);
        assert_eq!(
            regex_is_match("a", "a", expired),
            Err(HelperError::DeadlineExceeded)
        );
        assert_eq!(
            regex_is_match("(", "a", deadline_in(1_000)),
            Err(HelperError::InvalidPattern)
        );
        // An expiring deadline wins over the pattern's own build error.
        let almost_expired = Instant::now() + Duration::from_nanos(1);
        assert_eq!(
            regex_is_match("(", "a", almost_expired),
            Err(HelperError::DeadlineExceeded)
        );
        assert_eq!(regex_is_match("^a+$", "aaa", deadline_in(1_000)), Ok(true));
        assert_eq!(regex_is_match("^a+$", "aab", deadline_in(1_000)), Ok(false));
    }

    #[test]
    fn request_settings_stay_request_local_and_keep_the_last_good_value() {
        let mut first = RequestSettings::default();
        let mut second = RequestSettings::default();
        assert_eq!(first.temperature(), None);
        assert_eq!(first.reasoning_effort(), None);

        first.set_temperature(0.25).unwrap();
        first.set_reasoning_effort("high").unwrap();
        assert_eq!(first.temperature(), Some(0.25));
        assert_eq!(first.reasoning_effort(), Some("high"));
        assert_eq!(second.temperature(), None);
        assert_eq!(second.reasoning_effort(), None);

        for rejected in [f64::NAN, f64::INFINITY, -0.5, MAX_TEMPERATURE + 0.5] {
            assert_eq!(
                first.set_temperature(rejected),
                Err(HelperError::InvalidTemperature)
            );
        }
        assert_eq!(
            first.set_reasoning_effort("max"),
            Err(HelperError::UnknownReasoningEffort)
        );
        assert_eq!(first.temperature(), Some(0.25));
        assert_eq!(first.reasoning_effort(), Some("high"));

        second.set_temperature(0.0).unwrap();
        assert_eq!(second.temperature(), Some(0.0));
        assert_eq!(first.temperature(), Some(0.25));
    }

    #[test]
    fn scratchpad_versions_writes_and_stays_within_one_session() {
        let mut first = Scratchpad::default();
        let second = Scratchpad::default();
        assert_eq!(first.get("plan"), None);

        assert_eq!(first.put("plan", "a"), Ok(1));
        assert_eq!(first.get("plan"), Some((1, "a")));
        assert_eq!(first.put("plan", "ab"), Ok(2));
        assert_eq!(first.get("plan"), Some((2, "ab")));
        assert_eq!(first.put("notes", "n"), Ok(3));
        assert_eq!(first.get("plan"), Some((2, "ab")));
        assert_eq!(first.get("notes"), Some((3, "n")));
        assert_eq!(first.version(), 3);
        assert_eq!(second.get("plan"), None);
        assert_eq!(second.version(), 0);

        assert_eq!(first.put("", "x"), Err(HelperError::InvalidScratchpadKey));
        let long_key = "k".repeat(MAX_SCRATCHPAD_KEY_BYTES + 1);
        assert_eq!(
            first.put(&long_key, "x"),
            Err(HelperError::InvalidScratchpadKey)
        );
        let long_value = "v".repeat(MAX_SCRATCHPAD_VALUE_BYTES + 1);
        assert_eq!(
            first.put("big", &long_value),
            Err(HelperError::ScratchpadLimit)
        );
        assert_eq!(first.get("big"), None);
        assert_eq!(first.version(), 3);
    }

    #[test]
    fn scratchpad_caps_stored_bytes_and_keeps_accepted_writes() {
        let value = "v".repeat(MAX_SCRATCHPAD_VALUE_BYTES);
        let mut bytes = Scratchpad::default();
        for index in 0..(MAX_SCRATCHPAD_BYTES / MAX_SCRATCHPAD_VALUE_BYTES) {
            bytes.put(&format!("k{index}"), &value).unwrap();
        }
        assert_eq!(
            bytes.put("k-over", &value),
            Err(HelperError::ScratchpadLimit)
        );
        assert_eq!(bytes.get("k-over"), None);
        // An overwrite replaces the bytes it frees instead of adding to them.
        assert_eq!(
            bytes.put("k0", "small"),
            Ok(MAX_SCRATCHPAD_BYTES as u64 / 4096 + 1)
        );
        assert_eq!(
            bytes.get("k0"),
            Some((MAX_SCRATCHPAD_BYTES as u64 / 4096 + 1, "small"))
        );

        let mut entries = Scratchpad::default();
        for index in 0..MAX_SCRATCHPAD_ENTRIES {
            entries.put(&format!("k{index}"), "v").unwrap();
        }
        assert_eq!(
            entries.put("k-over", "v"),
            Err(HelperError::ScratchpadLimit)
        );
        assert_eq!(entries.get("k-over"), None);
        let rewritten = entries.put("k0", "vv").unwrap();
        assert_eq!(rewritten, MAX_SCRATCHPAD_ENTRIES as u64 + 1);
        assert_eq!(entries.get("k0"), Some((rewritten, "vv")));
    }

    #[test]
    fn runtime_status_is_an_opaque_stub() {
        assert_eq!(runtime_status(), "unavailable");
    }
}
