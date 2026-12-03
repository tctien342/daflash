# Startup configuration codec and apply store (API-07)

**Contracts:** [protocols](../../modules/protocols/README.md) (API-07 Panel configuration) and [profiles](../../modules/profiles/README.md) (PRO-07 adapters). This page describes the implementation; the contracts above are the specification.

Purpose: turn the operator-selected YAML file into the typed startup settings the
release reads, fail closed on anything it cannot represent exactly, and persist
the two values the Panel may change. The
[Panel contract](../../docs/panel-config.md) owns the operator-facing behavior.

Entry points: `StartupOptions::from_bytes` parses and validates one document;
`StartupOptions::load` reads one file through a bounded reader and then calls it.
`StartupOptions` exposes the revision, context limit, slot limit, state budget,
default completion budget (`wire.default_max_tokens`, bounded `1..=4096`, default
`DEFAULT_MAX_TOKENS = 256`), its byte conversion and the optional credential
reference. `AuthRef` exposes only `env_name()` and a redacted `Debug`.
`StartupOptions::looped_adapter()` returns optional validated [startup metadata](../../docs/panel-config.md#looped-adapter-metadata).
`LoopedAdapterConfig::policy()` exposes the typed digest and pass eligibility.
It never opens an adapter path, and its `Debug` redacts all metadata.
`StartupOptions::hybrid_cubin_dir()` returns the optional absolute directory
from the block `gpu.hybrid.cubin_dir`. Parsing touches no GPU files or devices;
with a preset and no `slots.limit`, the slot default is one. See the
[hybrid serving route](../serving/README.md) for startup behavior. The
fixtures check typed validation, redaction, bounds and preservation through apply.

An options value read by `load` also keeps the resolved location, the exact
validated bytes, the identity of the regular file that produced them and its
mode and owner baseline. A symlinked selection is followed once at load: the
save writes the real file, the operator's link is left in place, and a broken
link or a directory is a read error. `ApplyStore::from_startup(&StartupOptions)`
returns `None` for `from_bytes` options and otherwise one shareable writer,
cloned through `Arc` by the caller. `snapshot()` returns the coherent
`(revision, default_max_tokens)` pair under one short mutex that is never held
across a disk operation; `default_max_tokens()` is the same read.
`apply(base, default_max_tokens)` returns
`ApplyOutcome::Applied { revision, default_max_tokens, durable }` or
`Unchanged { .. }`, or one of `ApplyError::{Invalid, Conflict, Write}`. The
variants carry no value, so a path, a byte or an operating-system error cannot
reach a log line, and `Debug` reports of the source and the store are redacted.
Under `cfg(test)` the store exposes `fail_before_rename()` so the Panel socket
fixture can drive the persistence-failure path through the real listener.

- `mod.rs` is the public seam: bounds, `ConfigError`, and the two constructors.
- `yaml.rs` is the codec: a `Node` tree with plain/quoted scalar style, a
  recursive-descent block parser that also records each mapping value's byte
  span, and a canonical encoder used by the fixtures.
- `schema.rs` holds the known fields, their bounds and their defaults.
- `source.rs` owns the file side of a load and the value rewrite.
- `store.rs` owns serialization, the atomic replacement and the published pair.
- `tests.rs` is the fixture set.

Dependencies: standard library only. No libyaml, C shim, new crate or package
feature.

Inputs: at most 256 KiB of UTF-8 from `from_bytes`, 4096 block entries, scalars
up to 64 KiB and nesting up to eight blocks. Outputs: `StartupOptions`,
`ApplyOutcome` or `ConfigError`/`ApplyError`.

State and side effects: parsing is side-effect free. `load` resolves the
selected path, opens that regular file read-only, takes its device, inode, mode
and owner from the same handle and creates nothing. `apply` serializes writers
with one mutex per store and holds it across the transaction. It first requires
the same device, inode, mode and owner the store last saw and exactly the
committed bytes — a stale base revision, a deleted, replaced, invalid or
externally edited file, or a changed mode or owner, is a `Conflict`, even when
the edit is semantically equal. It then replaces only the
plain scalar tokens of `daflash_meta.revision` and `wire.default_max_tokens` in
the committed bytes, appending a missing section at the end, so operator
comments, ordering, quoting style, the credential reference and unrelated
settings survive. A value outside the bounds, a revision that cannot grow, an
unchanged value (which writes nothing) or a document the rewrite cannot
represent are `Invalid`/`Unchanged`/`Conflict`.

The new bytes go to a unique same-directory temporary file opened with
`create_new` and mode `0600`, which is written, given the target's baseline mode
and owner, `sync_all`ed, and whose own device and inode are recorded instead of
stating the path again. The target is verified once more, and the temporary file
is only then renamed into place. Every failure before the rename removes the
temporary file and leaves both the target and the snapshot unchanged; a target
edited during that preparation is a `Conflict`. The rename is the commit point:
the new pair is published immediately after it and only then is the directory
synced, so a failed sync reports `durable: false` while a restart still reads the
new values. A bare file name would sync the current directory, though the load
makes the location absolute. Nothing claims a rollback after the rename. The
operator owns the directory and the file, so there is no cross-process
compare-and-swap, and an external edit landing between the last check and the
rename wins that documented race. No watcher, timer or new dependency is
involved.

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
overflow, unknown-key redaction, the revision and reference shapes and their
redaction, the input bound, the bounded file read and the semantic roundtrip of
a parsed document through the canonical encoder. For the store it covers a
rewrite that touches only the two values and a restart that reads them back,
appended sections, an unchanged submission, a stale base, an overflowed
revision, out-of-bounds values, a semantically equal external edit, a deleted
file, a changed mode, an edit during temporary preparation, a symlinked
selection that keeps the link, a broken link and a directory selection, four
writers at one base, a failure before the rename with its cleanup, the
current-directory fallback for a bare name, and a rename whose directory sync
failed.
