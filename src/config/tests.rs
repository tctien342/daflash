//! Focused fixtures for the startup YAML subset and its typed fields.

use super::yaml;
use super::{ConfigError, MAX_CONFIG_BYTES, StartupOptions};

fn accept(text: &str) -> StartupOptions {
    StartupOptions::from_bytes(text.as_bytes()).expect("the document is accepted")
}

fn reject(text: &str) -> ConfigError {
    StartupOptions::from_bytes(text.as_bytes()).expect_err("the document is rejected")
}

fn rejection(text: &str) -> &'static str {
    reject(text).reason
}

#[test]
fn defaults_apply_when_keys_are_omitted() {
    for text in [
        "",
        "# only comments\n\n   \n",
        "daflash_meta:\n  revision: 0\n",
    ] {
        let options = accept(text);
        assert_eq!(options.context_limit(), None);
        assert_eq!(options.slot_limit(), crate::slots::DEFAULT_SLOT_CAP);
        assert_eq!(
            options.state_budget_mib(),
            crate::serving::DEFAULT_STATE_BUDGET_MIB
        );
        assert_eq!(options.revision(), 0);
        assert!(options.auth_ref().is_none());
    }
}

#[test]
fn known_fields_are_read() {
    let options = accept(
        "profiles:\n  context_limit: 2048\nslots:\n  limit: 2\nscheduler:\n  state_budget_mib: 512\npanel:\n  operator_token_ref: env:DAFLASH_PANEL_TOKEN\n",
    );
    assert_eq!(options.context_limit(), Some(2048));
    assert_eq!(options.slot_limit(), 2);
    assert_eq!(options.state_budget_mib(), 512);
    assert_eq!(options.state_budget_bytes(), Some(512 << 20));
    assert_eq!(options.revision(), 0);
    let auth = options.auth_ref().expect("the reference is kept");
    assert_eq!(auth.env_name(), "DAFLASH_PANEL_TOKEN");
    assert_eq!(format!("{auth:?}"), "AuthRef([redacted])");
}

#[test]
fn unknown_groups_and_fields_are_rejected() {
    for (text, key) in [
        ("loader:\n  model_dir: /models\n", "loader"),
        ("profiles:\n  adapters:\n    - q4\n", "profiles.adapters"),
        ("slots:\n  limit: 2\n  cap: 3\n", "slots.cap"),
    ] {
        let error = reject(text);
        assert_eq!(error.reason, "not a startup setting", "{text}");
        assert_eq!(error.key.as_deref(), Some(key), "{text}");
    }
}

#[test]
fn duplicate_keys_are_rejected() {
    for text in [
        "slots:\n  limit: 2\n  limit: 3\n",
        "slots:\n  limit: 2\nslots:\n  limit: 3\n",
    ] {
        assert_eq!(
            rejection(text),
            "the key is defined twice in one mapping",
            "{text}"
        );
    }
}

#[test]
fn unsupported_yaml_constructs_are_rejected() {
    const UNSUPPORTED: &str =
        "anchors, aliases, tags, block scalars and flow collections are unsupported";
    for text in [
        "slots:\n  limit: &cap 2\n",
        "panel:\n  operator_token_ref: *token\n",
        "slots:\n  limit: !!int 2\n",
        "slots: {limit: 2}\n",
        "panel:\n  operator_token_ref: |\n    env:TOKEN\n",
    ] {
        assert_eq!(rejection(text), UNSUPPORTED, "{text}");
    }
    for text in ["slots:\n  <<: *base\n  limit: 2\n", "slots:\n  lim it: 2\n"] {
        assert_eq!(
            rejection(text),
            "a key is a plain name of ASCII letters, digits, underscore, dot or hyphen",
            "{text}"
        );
    }
    for text in [
        "slots:\n  limit: 2\n---\nprofiles:\n  context_limit: 1\n",
        "---\nslots:\n  limit: 2\n",
        "...\n",
    ] {
        assert_eq!(
            rejection(text),
            "document markers are unsupported",
            "{text}"
        );
    }
}

#[test]
fn bad_blocks_and_indentation_are_rejected() {
    for (text, reason) in [
        (
            " slots:\n  limit: 2\n",
            "indentation is a multiple of two spaces",
        ),
        (
            "slots:\n    limit: 2\n",
            "a nested block indents by two more spaces",
        ),
        ("slots:\n\tlimit: 2\n", "tabs are unsupported"),
        (
            "  slots:\n    limit: 2\n",
            "the first entry starts at column one",
        ),
        ("slots:\n", "the key has no value"),
        ("slots:\n  limit: # note\n", "the key has no value"),
        (
            "slots:\n  limit: 2\n  - 3\n",
            "a list item and a mapping entry are mixed in one block",
        ),
        ("- slots\n", "the document is a mapping"),
        (
            "panel:\n  operator_token_ref: 'env:TOKEN\n",
            "the quoted scalar is not closed",
        ),
        (
            "panel:\n  operator_token_ref: 'env:TOKEN' x\n",
            "a character follows the closing quote",
        ),
        (
            "panel:\n  operator_token_ref: \"env:\\q\"\n",
            "the escape is unsupported",
        ),
        (
            "slots:\n  limit: a: b\n",
            "the scalar is ambiguous without quotes",
        ),
        (
            "slots:\n  limit: a:\n",
            "the scalar is ambiguous without quotes",
        ),
    ] {
        assert_eq!(rejection(text), reason, "{text}");
    }
    assert_eq!(accept("slots:\n  limit: 2 # cap\n").slot_limit(), 2);
}

#[test]
fn typed_fields_reject_lists_mappings_and_quoted_values() {
    for (text, path) in [
        (
            "profiles:\n  context_limit:\n    - 1\n",
            "profiles.context_limit",
        ),
        ("slots:\n  limit:\n    x: 1\n", "slots.limit"),
        ("slots:\n  limit: \"2\"\n", "slots.limit"),
        ("daflash_meta:\n  revision: '7'\n", "daflash_meta.revision"),
    ] {
        let error = reject(text);
        assert_eq!(error.path, Some(path), "{text}");
        assert!(
            error.reason.starts_with("expected"),
            "{}: {error}",
            "the reason names the expected shape"
        );
    }
    let section = reject("slots:\n  - 2\n");
    assert_eq!(section.path, Some("slots"));
    assert_eq!(section.reason, "a section is a mapping");
}

#[test]
fn bounds_and_overflow_are_rejected() {
    for text in [
        "profiles:\n  context_limit: 0\n",
        "profiles:\n  context_limit: 4097\n",
    ] {
        assert_eq!(
            reject(text).to_string(),
            "profiles.context_limit: out of range",
            "{text}"
        );
    }
    for text in ["slots:\n  limit: 0\n", "slots:\n  limit: 5\n"] {
        assert_eq!(
            reject(text).to_string(),
            "slots.limit: out of range",
            "{text}"
        );
    }
    assert_eq!(
        rejection("scheduler:\n  state_budget_mib: 0\n"),
        "out of range"
    );
    assert_eq!(
        rejection("scheduler:\n  state_budget_mib: 18446744073709551616\n"),
        "expected a decimal integer"
    );
    assert_eq!(
        rejection("scheduler:\n  state_budget_mib: 17592186044416\n"),
        "the byte budget overflows"
    );
    assert_eq!(
        rejection("profiles:\n  context_limit: 99999999999999999999\n"),
        "expected a decimal integer"
    );
}

#[test]
fn revision_is_a_canonical_decimal() {
    assert_eq!(accept("daflash_meta:\n  revision: 7\n").revision(), 7);
    for (text, reason) in [
        (
            "daflash_meta:\n  revision: 007\n",
            "expected canonical decimal without leading zeros",
        ),
        (
            "daflash_meta:\n  revision: -1\n",
            "expected a decimal integer",
        ),
        (
            "daflash_meta:\n  revision: 18446744073709551616\n",
            "expected a decimal integer",
        ),
        (
            "daflash_meta:\n  revision: latest\n",
            "expected a decimal integer",
        ),
    ] {
        assert_eq!(rejection(text), reason, "{text}");
    }
}

#[test]
fn auth_reference_shape_is_enforced() {
    for name in ["env:TOKEN", "env:_TOKEN_2", "env:A"] {
        let options = accept(&format!("panel:\n  operator_token_ref: {name}\n"));
        assert_eq!(
            options.auth_ref().map(|auth| auth.env_name()),
            Some(&name[4..])
        );
    }
    for text in [
        "panel:\n  operator_token_ref: env:lower\n",
        "panel:\n  operator_token_ref: DAFLASH_TOKEN\n",
        "panel:\n  operator_token_ref: env:2TOKEN\n",
        "panel:\n  operator_token_ref: env:TO-KEN\n",
    ] {
        assert_eq!(
            rejection(text),
            "expected env:NAME for an environment name",
            "{text}"
        );
    }
}

#[test]
fn malformed_auth_reference_does_not_leak_into_errors() {
    let error = reject("panel:\n  operator_token_ref: env:sk_live_5f3c9d2b7a\n");
    let shown = format!("{error} {error:?}");
    assert!(
        !shown.contains("sk_live_5f3c9d2b7a"),
        "the rejected reference stays private: {shown}"
    );
    assert!(shown.contains("panel.operator_token_ref"), "{shown}");
}

#[test]
fn oversized_input_is_rejected_before_parsing() {
    let mut bytes = vec![b'#'; MAX_CONFIG_BYTES as usize + 1];
    bytes.push(b'\n');
    assert_eq!(
        StartupOptions::from_bytes(&bytes).unwrap_err().reason,
        "configuration is larger than 256 KiB"
    );
}

#[test]
fn load_reads_a_bounded_file() {
    let directory = std::env::temp_dir();
    let path = directory.join(format!("daflash-config-{}.yaml", std::process::id()));
    std::fs::write(&path, "slots:\n  limit: 3\n").expect("the fixture is written");
    let options = StartupOptions::load(&path).expect("the fixture is accepted");
    assert_eq!(options.slot_limit(), 3);

    std::fs::write(&path, "# pad\n".repeat(MAX_CONFIG_BYTES as usize / 6 + 2))
        .expect("the pad is written");
    assert_eq!(
        StartupOptions::load(&path).unwrap_err().reason,
        "configuration is larger than 256 KiB"
    );
    std::fs::remove_file(&path).expect("the fixture is removed");
    assert_eq!(
        StartupOptions::load(&path).unwrap_err().reason,
        "configuration file cannot be read"
    );
}

#[test]
fn tree_encoding_roundtrips_semantically() {
    let source = "# operator settings\nprofiles:\n  context_limit: 2048\n  adapters:\n    - 'q4'\n    - \"quoted: text\"\n    - 'it''s'\npanel:\n  operator_token_ref: env:TOKEN\ndaflash_meta:\n  revision: 7\n";
    let document = yaml::parse(source.as_bytes()).expect("the tree parses");
    let encoded = yaml::encode(&document);
    let again = yaml::parse(encoded.as_bytes()).expect("the encoding parses");
    assert_eq!(document, again, "{encoded}");
    assert_eq!(yaml::encode(&again), encoded, "encoding is canonical");
}

#[test]
fn typed_document_roundtrips_through_the_emitter() {
    let source = "profiles:\n  context_limit: 4096\nslots:\n  limit: 1\nscheduler:\n  state_budget_mib: 1024\npanel:\n  operator_token_ref: env:A\n";
    let document = yaml::parse(source.as_bytes()).expect("the tree parses");
    let options = accept(source);
    let again = accept(&yaml::encode(&document));
    assert_eq!(again, options);
    assert_eq!(yaml::encode(&document), source);
}

#[test]
fn raw_control_characters_are_rejected_in_every_scalar_style() {
    for text in [
        "panel:\n  operator_token_ref: env:A\u{1}\n",
        "panel:\n  operator_token_ref: 'env:A\u{1}'\n",
        "panel:\n  operator_token_ref: \"env:A\u{1}\"\n",
        "panel:\n  operator_token_ref: env:A\u{7f}\n",
        "panel:\n  operator_token_ref: 'env:A\u{7f}'\n",
        "panel:\n  operator_token_ref: \"env:A\u{7f}\"\n",
    ] {
        assert_eq!(
            rejection(text),
            "a value cannot contain a control character",
            "{text:?}"
        );
    }
}

#[test]
fn unknown_keys_are_not_echoed_in_logged_errors() {
    for text in [
        "sentinel_secret_key:\n  x: 1\n",
        "slots:\n  sentinel_secret_key: 2\n",
    ] {
        let error = reject(text);
        assert!(error.key.is_some(), "{text}");
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("sentinel_secret_key"), "{shown}");
        assert!(shown.contains("unknown key"), "{shown}");
    }
}
