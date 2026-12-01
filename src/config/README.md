# Startup configuration codec (API-07)

Purpose: turn the operator-selected YAML file into the typed startup settings the
release reads, and fail closed on anything it cannot represent exactly. The
[Panel contract](../../docs/panel-config.md) owns the operator-facing behavior.

Entry points: `StartupOptions::from_bytes` parses and validates one document;
`StartupOptions::load` reads one file through a bounded reader and then calls it.
`StartupOptions` exposes the revision, context limit, slot limit, state budget,
its byte conversion and the optional credential reference. `AuthRef` exposes
only `env_name()` and a redacted `Debug`.

- `mod.rs` is the public seam: bounds, `ConfigError`, and the two constructors.
- `yaml.rs` is the codec: a `Node` tree with plain/quoted scalar style, a
  recursive-descent block parser and a canonical encoder used by the fixtures.
  The encoder has no release caller; the store will own the write path.
- `schema.rs` holds the known fields, their bounds and their defaults.
- `tests.rs` is the fixture set.

Dependencies: standard library only. No libyaml, C shim, new crate or package
feature.

Inputs: at most 256 KiB of UTF-8 from `from_bytes`, 4096 block entries, scalars
up to 64 KiB and nesting up to eight blocks. Outputs: `StartupOptions` or a
`ConfigError`.

State and side effects: none. `load` opens the selected file for reading and
creates nothing. The module never writes, renames, syncs or caches, and the
credential reference is resolved by startup, not here.

Errors are fail-closed and static: an enumerated setting path or a static
unknown-key report, a reason, and a line number for a syntax error. No value or
document key from the input is copied into an error, a `Debug` report or a
display string, so a malformed reference or an attacker-chosen key cannot leak.
Unsupported YAML (anchors, aliases, tags, flow collections, block scalars,
directives, markers, several documents, tabs, raw control characters, odd
indentation, unquoted hashes, ambiguous scalars) and typed violations (unknown
or repeated key, a list or mapping where a scalar belongs, a quoted count, a
bound or an overflow) are all rejections rather than repairs.

Verification: `cargo test --offline --locked --lib config` covers defaults,
known fields, unknown and duplicate keys, the unsupported-syntax set,
indentation, tab and control-character errors, typed rejections, bounds and
overflow, unknown-key redaction, the revision shape, the reference shape and its
redaction, the input bound, the bounded file read and the semantic roundtrip of
a parsed document through the canonical encoder.
