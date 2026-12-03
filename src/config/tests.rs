//! Focused fixtures for the startup YAML subset and its typed fields.

use std::path::PathBuf;

use super::store::Fault;
use super::yaml;
use super::{
    ApplyError, ApplyOutcome, ApplyStore, ConfigError, DEFAULT_MAX_TOKENS, MAX_CONFIG_BYTES,
    StartupOptions,
};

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
        assert_eq!(options.default_max_tokens(), DEFAULT_MAX_TOKENS);
        assert!(options.auth_ref().is_none());
        assert!(options.hybrid_cubin_dir().is_none());
    }
}

#[test]
fn hybrid_is_optional_and_defaults_to_one_slot_only_when_omitted() {
    let gpu = "gpu:\n  hybrid:\n    cubin_dir: /operator/private/gpu\n";
    let options = accept(gpu);
    assert_eq!(
        options.hybrid_cubin_dir(),
        Some(std::path::Path::new("/operator/private/gpu"))
    );
    assert_eq!(options.slot_limit(), 1);
    assert!(!format!("{options:?}").contains("/operator/private"));
    let slots = "slots:\n  limit: 2\n";
    assert_eq!(accept(&format!("{gpu}{slots}")).slot_limit(), 2);
    assert_eq!(accept(&format!("{slots}{gpu}")).slot_limit(), 2);
    assert_eq!(
        reject("gpu:\n  hybrid:\n    cubin_dir: relative\n").path,
        Some("gpu.hybrid.cubin_dir")
    );
    reject("gpu:\n  hybrid: true\n");
    reject("gpu:\n  hybrid:\n    expert_batch: true\n");
    reject("gpu:\n  hybrid:\n    cubin_dir: /one\n    cubin_dir: /two\n");
}

#[test]
fn known_fields_are_read() {
    let options = accept(
        "profiles:\n  context_limit: 2048\nslots:\n  limit: 2\nscheduler:\n  state_budget_mib: 512\nwire:\n  default_max_tokens: 1024\npanel:\n  operator_token_ref: env:DAFLASH_PANEL_TOKEN\n",
    );
    assert_eq!(options.context_limit(), Some(2048));
    assert_eq!(options.slot_limit(), 2);
    assert_eq!(options.state_budget_mib(), 512);
    assert_eq!(options.default_max_tokens(), 1024);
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
        (
            "wire:\n  default_max_tokens: '2'\n",
            "wire.default_max_tokens",
        ),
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
    for text in [
        "wire:\n  default_max_tokens: 0\n",
        "wire:\n  default_max_tokens: 4097\n",
    ] {
        assert_eq!(
            reject(text).to_string(),
            "wire.default_max_tokens: out of range",
            "{text}"
        );
    }
    assert_eq!(
        accept("wire:\n  default_max_tokens: 1\n").default_max_tokens(),
        1
    );
    assert_eq!(
        accept("wire:\n  default_max_tokens: 4096\n").default_max_tokens(),
        4096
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
    let encoded = yaml::encode(&document.root);
    let again = yaml::parse(encoded.as_bytes()).expect("the encoding parses");
    assert_eq!(document.root, again.root, "{encoded}");
    assert_eq!(yaml::encode(&again.root), encoded, "encoding is canonical");
}

#[test]
fn typed_document_roundtrips_through_the_emitter() {
    let source = "profiles:\n  context_limit: 4096\nslots:\n  limit: 1\nscheduler:\n  state_budget_mib: 1024\npanel:\n  operator_token_ref: env:A\n";
    let document = yaml::parse(source.as_bytes()).expect("the tree parses");
    let options = accept(source);
    let again = accept(&yaml::encode(&document.root));
    assert_eq!(again, options);
    assert_eq!(yaml::encode(&document.root), source);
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

/// One temporary directory with a fixture file, removed with the test.
struct Fixture {
    directory: PathBuf,
    path: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let directory = std::env::temp_dir().join(format!(
            "daflash-config-store-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir(&directory).expect("the fixture directory is created");
        // The store resolves the selected path at load, so the fixture compares
        // against the same canonical location.
        let directory =
            std::fs::canonicalize(&directory).expect("the fixture directory is canonicalized");
        Self {
            path: directory.join("daflash.yaml"),
            directory,
        }
    }

    fn write(&self, text: &str) {
        std::fs::write(&self.path, text).expect("the fixture file is written");
    }

    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.path).expect("the fixture file is read")
    }

    fn text(&self) -> String {
        String::from_utf8(self.bytes()).expect("the fixture file is UTF-8")
    }

    fn store(&self) -> ApplyStore {
        ApplyStore::from_startup(&StartupOptions::load(&self.path).expect("the fixture loads"))
            .expect("a file-backed configuration has a store")
    }

    /// Every name in the fixture directory, so a leftover temporary file fails
    /// the check that only the configuration remains.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.directory)
            .expect("the fixture directory is listed")
            .map(|entry| {
                entry
                    .expect("the entry is read")
                    .file_name()
                    .into_string()
                    .expect("the name is UTF-8")
            })
            .collect();
        names.sort();
        names
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

#[test]
fn a_file_backed_configuration_has_a_store_and_parsed_bytes_do_not() {
    let fixture = Fixture::new("origin");
    fixture.write("slots:\n  limit: 2\n");
    assert!(ApplyStore::from_startup(&accept("slots:\n  limit: 2\n")).is_none());
    let options = StartupOptions::load(&fixture.path).expect("the fixture loads");
    let store = ApplyStore::from_startup(&options).expect("the load keeps its source");
    assert_eq!(store.snapshot(), (0, DEFAULT_MAX_TOKENS));
    assert_eq!(store.default_max_tokens(), DEFAULT_MAX_TOKENS);
    // Neither the path nor the bytes reach a `Debug` report.
    let shown = format!("{options:?} {store:?}");
    assert!(shown.contains("redacted"), "{shown}");
    assert!(!shown.contains("daflash.yaml"), "{shown}");
    assert!(!shown.contains("slots"), "{shown}");
}

#[test]
fn apply_rewrites_only_the_two_values_and_a_restart_reads_them() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("roundtrip");
    const BEFORE: &str = "\
# operator settings; keep this comment
daflash_meta:
  revision: 7   # bumped by the Panel
wire:
  default_max_tokens: 128
gpu:
  hybrid:
    cubin_dir: /operator/cubins
panel:
  operator_token_ref: env:DAFLASH_PANEL_TOKEN
";
    fixture.write(BEFORE);
    std::fs::set_permissions(&fixture.path, std::fs::Permissions::from_mode(0o640))
        .expect("the fixture mode is set");
    let store = fixture.store();
    assert_eq!(store.snapshot(), (7, 128));
    assert_eq!(
        store.apply(7, 512),
        Ok(ApplyOutcome::Applied {
            revision: 8,
            default_max_tokens: 512,
            durable: true,
        })
    );
    assert_eq!(store.snapshot(), (8, 512));
    assert_eq!(store.default_max_tokens(), 512);
    let expected = BEFORE
        .replace("revision: 7", "revision: 8")
        .replace("default_max_tokens: 128", "default_max_tokens: 512");
    assert_eq!(fixture.text(), expected);
    let mode = std::fs::metadata(&fixture.path)
        .expect("the fixture is listed")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o640, "the target keeps its access mode");
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
    let reloaded = StartupOptions::load(&fixture.path).expect("the rewritten file loads");
    assert_eq!(
        (reloaded.revision(), reloaded.default_max_tokens()),
        (8, 512)
    );
    assert_eq!(
        reloaded.auth_ref().map(|auth| auth.env_name()),
        Some("DAFLASH_PANEL_TOKEN")
    );
    assert_eq!(
        reloaded.hybrid_cubin_dir(),
        Some(std::path::Path::new("/operator/cubins"))
    );
    assert_eq!(reloaded.slot_limit(), 1);
    // An unchanged submission performs no write at all.
    assert_eq!(
        store.apply(8, 512),
        Ok(ApplyOutcome::Unchanged {
            revision: 8,
            default_max_tokens: 512,
        })
    );
    assert_eq!(fixture.text(), expected);
}

#[test]
fn apply_appends_missing_sections_and_keeps_the_rest_of_the_document() {
    let fixture = Fixture::new("append");
    fixture.write("# header\nslots:\n  limit: 2 # inline\n");
    assert_eq!(
        fixture.store().apply(0, 300),
        Ok(ApplyOutcome::Applied {
            revision: 1,
            default_max_tokens: 300,
            durable: true,
        })
    );
    assert_eq!(
        fixture.text(),
        "# header\nslots:\n  limit: 2 # inline\ndaflash_meta:\n  revision: 1\nwire:\n  default_max_tokens: 300\n"
    );
    let reloaded = StartupOptions::load(&fixture.path).expect("the appended file loads");
    assert_eq!(
        (reloaded.revision(), reloaded.default_max_tokens()),
        (1, 300)
    );
    assert_eq!(reloaded.slot_limit(), 2);

    // A document without a trailing newline still appends a clean block.
    let without_newline = Fixture::new("append-no-newline");
    without_newline.write("slots:\n  limit: 2");
    assert!(without_newline.store().apply(0, 300).is_ok());
    assert_eq!(
        without_newline.text(),
        "slots:\n  limit: 2\ndaflash_meta:\n  revision: 1\nwire:\n  default_max_tokens: 300\n"
    );
    assert!(StartupOptions::load(&without_newline.path).is_ok());
}

#[test]
fn stale_or_externally_edited_files_conflict_without_a_write() {
    let fixture = Fixture::new("conflict");
    fixture.write("daflash_meta:\n  revision: 5\nwire:\n  default_max_tokens: 100\n");
    let store = fixture.store();
    let before = fixture.bytes();
    assert_eq!(store.apply(4, 300), Err(ApplyError::Conflict));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);

    // Semantically equal edits are still external edits.
    let edited = String::from_utf8(before.clone()).expect("the fixture is UTF-8");
    fixture.write(&(edited.clone() + "# operator touched the file\n"));
    assert_eq!(store.apply(5, 300), Err(ApplyError::Conflict));
    assert_eq!(store.snapshot(), (5, 100));
    assert_eq!(store.default_max_tokens(), 100);

    // A fresh load accepts the file as it stands now.
    let refreshed = fixture.store();
    assert!(matches!(
        refreshed.apply(5, 300),
        Ok(ApplyOutcome::Applied { revision: 6, .. })
    ));
    // The first store now sees bytes it did not write, and the file is gone.
    assert_eq!(store.apply(5, 300), Err(ApplyError::Conflict));
    std::fs::rename(&fixture.path, fixture.directory.join("moved.yaml"))
        .expect("the fixture is moved away");
    assert_eq!(refreshed.apply(6, 400), Err(ApplyError::Conflict));
    assert_eq!(refreshed.snapshot(), (6, 300));
}

#[test]
fn invalid_values_and_a_full_revision_are_rejected() {
    let fixture = Fixture::new("invalid");
    fixture.write(
        "daflash_meta:\n  revision: 18446744073709551615\nwire:\n  default_max_tokens: 100\n",
    );
    let store = fixture.store();
    let before = fixture.bytes();
    for cap in [0, 4097, usize::MAX] {
        assert_eq!(store.apply(u64::MAX, cap), Err(ApplyError::Invalid));
    }
    assert_eq!(
        store.apply(u64::MAX, 300),
        Err(ApplyError::Invalid),
        "overflow"
    );
    // The bounds are checked before the base revision.
    assert_eq!(store.apply(0, 5000), Err(ApplyError::Invalid));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn a_failed_rename_stage_leaves_the_target_and_cleans_up() {
    let fixture = Fixture::new("rename-failure");
    fixture.write("daflash_meta:\n  revision: 3\nwire:\n  default_max_tokens: 100\n");
    let store = fixture.store();
    let before = fixture.bytes();
    store.fail_before_rename();
    assert_eq!(store.apply(3, 300), Err(ApplyError::Write));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(store.snapshot(), (3, 100));
    assert_eq!(store.default_max_tokens(), 100);
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn a_failed_directory_sync_publishes_and_reports_uncertain_durability() {
    let fixture = Fixture::new("directory-sync");
    fixture.write("daflash_meta:\n  revision: 3\nwire:\n  default_max_tokens: 100\n");
    let store = fixture.store();
    store.fail(Fault::DirectorySync);
    assert_eq!(
        store.apply(3, 300),
        Ok(ApplyOutcome::Applied {
            revision: 4,
            default_max_tokens: 300,
            durable: false,
        })
    );
    // The rename already committed: the snapshot and a restart both see it.
    assert_eq!(store.snapshot(), (4, 300));
    assert_eq!(store.default_max_tokens(), 300);
    let reloaded = StartupOptions::load(&fixture.path).expect("the committed file loads");
    assert_eq!(
        (reloaded.revision(), reloaded.default_max_tokens()),
        (4, 300)
    );
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn concurrent_writers_at_one_base_leave_exactly_one_winner() {
    use std::sync::{Arc, Barrier};

    let fixture = Fixture::new("serialized");
    fixture.write("daflash_meta:\n  revision: 0\nwire:\n  default_max_tokens: 100\n");
    let store = Arc::new(fixture.store());
    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|index| {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let (base, _) = store.snapshot();
                barrier.wait();
                store.apply(base, 200 + index)
            })
        })
        .collect();
    let outcomes: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().expect("the writer thread finishes"))
        .collect();
    assert_eq!(
        outcomes
            .iter()
            .filter(|outcome| matches!(outcome, Ok(ApplyOutcome::Applied { revision: 1, .. })))
            .count(),
        1,
        "{outcomes:?}"
    );
    assert_eq!(
        outcomes
            .iter()
            .filter(|outcome| **outcome == Err(ApplyError::Conflict))
            .count(),
        3,
        "{outcomes:?}"
    );
    let snapshot = store.snapshot();
    assert_eq!(snapshot.0, 1);
    let reloaded = StartupOptions::load(&fixture.path).expect("the rewritten file loads");
    assert_eq!(
        (reloaded.revision(), reloaded.default_max_tokens()),
        snapshot
    );
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn a_symlinked_selection_saves_the_real_file_and_keeps_the_link() {
    let fixture = Fixture::new("symlink");
    let real = fixture.directory.join("real.yaml");
    std::fs::write(
        &real,
        "daflash_meta:\n  revision: 2\nwire:\n  default_max_tokens: 100\n",
    )
    .expect("the real file is written");
    std::os::unix::fs::symlink(&real, &fixture.path).expect("the link is created");
    let store = fixture.store();
    assert_eq!(
        store.apply(2, 300),
        Ok(ApplyOutcome::Applied {
            revision: 3,
            default_max_tokens: 300,
            durable: true,
        })
    );
    assert!(
        std::fs::symlink_metadata(&fixture.path)
            .expect("the link is listed")
            .file_type()
            .is_symlink(),
        "the operator's link is not replaced by a regular file"
    );
    assert_eq!(fixture.store().snapshot(), (3, 300));
    let real_options = StartupOptions::load(&real).expect("the real file loads");
    assert_eq!(
        (real_options.revision(), real_options.default_max_tokens()),
        (3, 300)
    );
}

#[test]
fn a_broken_link_or_a_directory_is_a_read_error() {
    let fixture = Fixture::new("selection");
    std::os::unix::fs::symlink(fixture.directory.join("missing.yaml"), &fixture.path)
        .expect("the broken link is created");
    assert_eq!(
        StartupOptions::load(&fixture.path).unwrap_err().reason,
        "configuration file cannot be read"
    );
    let directory = fixture.directory.join("nested");
    std::fs::create_dir(&directory).expect("the nested directory is created");
    assert_eq!(
        StartupOptions::load(&directory).unwrap_err().reason,
        "configuration file is not a regular file"
    );
}

#[test]
fn a_mode_change_after_load_conflicts() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("baseline");
    fixture.write("daflash_meta:\n  revision: 3\nwire:\n  default_max_tokens: 100\n");
    std::fs::set_permissions(&fixture.path, std::fs::Permissions::from_mode(0o640))
        .expect("the fixture mode is set");
    let store = fixture.store();
    std::fs::set_permissions(&fixture.path, std::fs::Permissions::from_mode(0o600))
        .expect("the fixture mode is changed");
    let before = fixture.bytes();
    assert_eq!(store.apply(3, 300), Err(ApplyError::Conflict));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(store.snapshot(), (3, 100));
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn an_edit_during_temporary_preparation_is_a_conflict() {
    let fixture = Fixture::new("edit-before-verify");
    const BEFORE: &str = "daflash_meta:\n  revision: 3\nwire:\n  default_max_tokens: 100\n";
    fixture.write(BEFORE);
    let store = fixture.store();
    store.fail(Fault::EditBeforeVerify);
    assert_eq!(store.apply(3, 300), Err(ApplyError::Conflict));
    assert_eq!(fixture.text(), format!("{BEFORE}# external edit\n"));
    assert_eq!(store.snapshot(), (3, 100));
    assert_eq!(store.default_max_tokens(), 100);
    assert_eq!(fixture.names(), vec!["daflash.yaml".to_owned()]);
}

#[test]
fn a_bare_file_name_syncs_the_current_directory() {
    let module = super::store::directory_of;
    assert_eq!(
        module(std::path::Path::new("daflash.yaml")),
        std::path::Path::new(".")
    );
    assert_eq!(
        module(std::path::Path::new("/etc/daflash.yaml")),
        std::path::Path::new("/etc")
    );
}

// PRO-07: the operator's recurrent-depth adapter. These fixtures cover the
// declared syntax and the typed policy; nothing here reads or hashes an overlay.
const LOOPED_SHA256: &str = "a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5";
const LOOPED: &str = "\
looped_adapter:
  path: /models/looped/ckpt_final.safetensors
  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
  base_revision: hf@2026-11-30
  max_passes: 8
  default_passes: 3
  qualified_passes:
    - 1
    - 2
    - 3
";

#[test]
fn looped_adapter_is_read_into_a_typed_policy() {
    let mixed = format!("slots:\n  limit: 2\n{LOOPED}profiles:\n  context_limit: 2048\n");
    for (source, slot_limit) in [
        (LOOPED, crate::slots::DEFAULT_SLOT_CAP),
        (mixed.as_str(), 2),
    ] {
        let options = accept(source);
        assert_eq!(options.slot_limit(), slot_limit);
        let adapter = options
            .looped_adapter()
            .expect("the section configures one adapter");
        assert_eq!(adapter.path(), "/models/looped/ckpt_final.safetensors");
        assert_eq!(adapter.sha256(), LOOPED_SHA256);
        assert_eq!(adapter.base_revision(), "hf@2026-11-30");
        let policy = adapter.policy();
        assert_eq!(policy.digest(), [0xa5; 32]);
        assert_eq!(policy.default_passes(), 3);
        assert_eq!(policy.max_passes(), 8);
        assert_eq!(policy.qualified_passes(), [1, 2, 3]);
        // The operator's spelling and `Debug` reports stay out of a log line.
        let shown = format!("{options:?} {adapter:?}");
        assert!(shown.contains("redacted"), "{shown}");
        for secret in [LOOPED_SHA256, "ckpt_final", "hf@2026-11-30"] {
            assert!(!shown.contains(secret), "{secret} leaked in {shown}");
        }
    }

    assert!(accept("").looped_adapter().is_none());
    // An omitted default is the publisher's evaluated 2; an omitted qualified
    // list qualifies nothing.
    let minimal = accept(
        "looped_adapter:\n  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 4\n",
    );
    let policy = minimal.looped_adapter().unwrap().policy();
    assert_eq!(policy.default_passes(), 2);
    assert_eq!(policy.max_passes(), 4);
    assert!(policy.qualified_passes().is_empty());

    // The canonical encoder round-trips the block list the store leaves alone.
    let document = yaml::parse(LOOPED.as_bytes()).expect("the tree parses");
    let encoded = yaml::encode(&document.root);
    assert_eq!(encoded, LOOPED);
    assert_eq!(
        accept(&encoded).looped_adapter(),
        accept(LOOPED).looped_adapter()
    );
}

#[test]
fn looped_adapter_rejections_name_the_field_without_the_value() {
    const HEAD: &str = "looped_adapter:\n";
    let section = reject("looped_adapter: 2\n");
    assert_eq!(section.path, Some("looped_adapter"));
    assert_eq!(section.reason, "a section is a mapping");
    for (body, path, reason) in [
        ("  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.path", "the key is required"),
        ("  path: /m/ckpt.safetensors\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.sha256", "the key is required"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  max_passes: 4\n".to_owned(), "looped_adapter.base_revision", "the key is required"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n".to_owned(), "looped_adapter.max_passes", "the key is required"),
        ("  path: '/m/ckpt.safetensors'\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.path", "expected an unquoted value"),
        ("  path: /m/ckpt.safetensors\n  sha256: 'A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5'\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.sha256", "expected an unquoted value"),
        ("  path: /m/ckpt.safetensors\n  sha256: A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.sha256", "expected 64 lowercase hexadecimal characters"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5\n  base_revision: r1\n  max_passes: 4\n".to_owned(), "looped_adapter.sha256", "expected 64 lowercase hexadecimal characters"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: 'r1'\n  max_passes: 4\n".to_owned(), "looped_adapter.base_revision", "expected an unquoted value"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 0\n".to_owned(), "looped_adapter.max_passes", "out of range"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 4294967296\n".to_owned(), "looped_adapter.max_passes", "out of range"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  default_passes: 9\n".to_owned(), "looped_adapter.default_passes", "expected a pass count in 1..=max_passes"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes: 2\n".to_owned(), "looped_adapter.qualified_passes", "expected a block list of pass counts"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - '1'\n".to_owned(), "looped_adapter.qualified_passes", "expected an unquoted pass count"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - x\n".to_owned(), "looped_adapter.qualified_passes", "expected a decimal integer"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - 01\n".to_owned(), "looped_adapter.qualified_passes", "expected canonical decimal without leading zeros"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - 3\n    - 2\n".to_owned(), "looped_adapter.qualified_passes", "expected strictly ascending counts within 1..=max_passes"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - 2\n    - 2\n".to_owned(), "looped_adapter.qualified_passes", "expected strictly ascending counts within 1..=max_passes"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - 0\n".to_owned(), "looped_adapter.qualified_passes", "expected strictly ascending counts within 1..=max_passes"),
        ("  path: /m/ckpt.safetensors\n  sha256: a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n  base_revision: r1\n  max_passes: 8\n  qualified_passes:\n    - 8\n    - 9\n".to_owned(), "looped_adapter.qualified_passes", "expected strictly ascending counts within 1..=max_passes"),
    ] {
        let text = format!("{HEAD}{body}");
        let error = reject(&text);
        assert_eq!(error.path, Some(path), "{text}");
        assert_eq!(error.reason, reason, "{text}");
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("ckpt.safetensors"), "{shown}");
    }
    assert_eq!(
        reject(&format!(
            "looped_adapter:\n  path: /m/ckpt.safetensors\n  sha256: {LOOPED_SHA256}\n  base_revision: r1\n  max_passes: 4\n  digest: x\n"
        ))
        .key
        .as_deref(),
        Some("looped_adapter.digest")
    );
}

#[test]
fn looped_adapter_bounds_its_qualified_list_and_its_strings() {
    let mut text = format!(
        "looped_adapter:\n  path: /m/ckpt.safetensors\n  sha256: {LOOPED_SHA256}\n  base_revision: r1\n  max_passes: 100\n  qualified_passes:\n"
    );
    for passes in 1..=65 {
        text.push_str(&format!("    - {passes}\n"));
    }
    assert_eq!(rejection(&text), "is longer than the 64-entry bound");

    let long_path = format!("  path: /{}\n", "m".repeat(4096));
    let error = reject(&format!(
        "looped_adapter:\n{long_path}  sha256: {LOOPED_SHA256}\n  base_revision: r1\n  max_passes: 4\n"
    ));
    assert_eq!(error.path, Some("looped_adapter.path"));
    assert_eq!(error.reason, "the path is longer than 4096 bytes");

    let long_revision = format!("  base_revision: {}\n", "r".repeat(257));
    let error = reject(&format!(
        "looped_adapter:\n  path: /m/ckpt.safetensors\n  sha256: {LOOPED_SHA256}\n{long_revision}  max_passes: 4\n"
    ));
    assert_eq!(error.path, Some("looped_adapter.base_revision"));
    assert_eq!(error.reason, "the revision is longer than 256 bytes");
}

#[test]
fn apply_keeps_the_looped_adapter_section() {
    let fixture = Fixture::new("looped");
    fixture.write(&format!(
        "daflash_meta:\n  revision: 3\nwire:\n  default_max_tokens: 128\n{LOOPED}"
    ));
    let store = fixture.store();
    assert_eq!(
        store.apply(3, 256),
        Ok(ApplyOutcome::Applied {
            revision: 4,
            default_max_tokens: 256,
            durable: true,
        })
    );
    let reloaded = StartupOptions::load(&fixture.path).expect("the rewritten file loads");
    assert_eq!(
        (reloaded.revision(), reloaded.default_max_tokens()),
        (4, 256)
    );
    let adapter = reloaded.looped_adapter().expect("the section survives");
    assert_eq!(adapter.path(), "/models/looped/ckpt_final.safetensors");
    assert_eq!(adapter.policy().default_passes(), 3);
    assert_eq!(adapter.policy().qualified_passes(), [1, 2, 3]);
    let written = fixture.text();
    assert!(written.contains("looped_adapter:"), "{written}");
    assert!(
        written.contains("base_revision: hf@2026-11-30"),
        "{written}"
    );
}
