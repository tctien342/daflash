import test from "node:test";
import assert from "node:assert/strict";

await import("../panel.js");
const core = globalThis.DaFlashPanelCore;

if (!core) {
  throw new Error("panel.js did not export DaFlashPanelCore without a document");
}

function field(path, extra = {}) {
  return Object.assign({ path, type: "string", effective: "x", mutable: true,
                         activation: "next_request" }, extra);
}

function status(overrides = {}) {
  return Object.assign({
    revision: "rev-a",
    write_state: "ready",
    fields: [
      field("server.host", { type: "string", effective: "127.0.0.1" }),
      field("server.port", { type: "int", effective: 8123,
                             constraints: { min: 1, max: 65535 } }),
      field("quality.default", { type: "enum", effective: "lossless",
                                 constraints: { choices: ["lossless", "performance"] } }),
      field("logging.trace", { type: "bool", effective: false }),
      field("auth.token_ref", { type: "string", effective: null, secret: true }),
      field("engine.startup_only", { type: "string", effective: "fixed", mutable: false,
                                     activation: "startup", reason: "startup-only setting" }),
      field("profiles.adapters", { type: "adapter_list", activation: "next_request",
                                   effective: [{ namespace: "swift", artifact: "swift-r16", weight: 0.5 }],
                                   constraints: { artifact_choices: ["swift-r16", "uncen-r8"] } })
    ]
  }, overrides);
}

function model(overrides = {}) {
  return core.modelFromStatus(core.normaliseStatus(status(overrides)));
}

test("humanise, slug and group are stable", () => {
  assert.equal(core.humanise("profiles.adapters"), "Adapters");
  assert.equal(core.humanise("server.host"), "Host");
  assert.equal(core.slugify("profiles.adapters"), "profiles-adapters");
  assert.equal(core.slugify("a.b[2].c"), "a-b-2-c");
  assert.equal(core.groupOf("profiles.adapters"), "profiles");
  assert.equal(core.groupOf("server"), "server");
});

test("formatValue distinguishes null, absent and empty string", () => {
  assert.equal(core.formatValue(null), "null");
  assert.equal(core.formatValue(undefined), "not reported");
  assert.equal(core.formatValue(""), '""');
  assert.equal(core.formatValue(false), "false");
  assert.equal(core.formatValue([1]), "[1]");
});

test("status normalisation keeps effective values and secret redaction", () => {
  const parsed = core.normaliseStatus(status());
  assert.equal(parsed.revision, "rev-a");
  assert.equal(parsed.writeState, "ready");
  const secret = parsed.fields.find((entry) => entry.path === "auth.token_ref");
  assert.equal(secret.secret, true);
  assert.equal(secret.effective, null);
  assert.equal(parsed.catalog.length, 2);
  assert.deepEqual(parsed.catalog.map((entry) => entry.id), ["swift-r16", "uncen-r8"]);
});

test("malformed status is rejected instead of half-rendered", () => {
  assert.throws(() => core.normaliseStatus(null), /malformed_status|status is not an object/);
  assert.throws(() => core.normaliseStatus({ revision: "", write_state: "ready", fields: [] }),
                /revision/);
  assert.throws(() => core.normaliseStatus({ revision: "r", write_state: "editor", fields: [] }),
                /write_state/);
  assert.throws(() => core.normaliseStatus({ revision: "r", write_state: "ready", fields: [{}] }),
                /path/);
  assert.throws(() => core.normaliseStatus({
    revision: "r", write_state: "ready",
    fields: [field("a"), field("a")]
  }), /duplicate/);
});

test("control mapping follows the published types", () => {
  const parsed = core.normaliseStatus(status());
  const byPath = Object.fromEntries(parsed.fields.map((entry) => [entry.path, entry]));
  assert.equal(core.controlFor(byPath["logging.trace"], parsed.catalog).kind, "checkbox");
  assert.equal(core.controlFor(byPath["server.port"], parsed.catalog).kind, "number");
  assert.equal(core.controlFor(byPath["server.port"], parsed.catalog).step, 1);
  assert.deepEqual(core.controlFor(byPath["quality.default"], parsed.catalog).options,
                   ["lossless", "performance"]);
  assert.equal(core.controlFor(byPath["auth.token_ref"], parsed.catalog).kind, "readonly");
  assert.match(core.controlFor(byPath["auth.token_ref"], parsed.catalog).reason,
               /secret values cannot be viewed or edited/);
  assert.equal(core.controlFor(byPath["engine.startup_only"], parsed.catalog).kind, "readonly");
  assert.match(core.controlFor(byPath["engine.startup_only"], parsed.catalog).reason,
               /startup-only/);
});

test("an unsupported type renders read-only with a reason, never a guess", () => {
  const parsed = core.normaliseStatus(status({ fields: [field("x", { type: "duration", effective: 3 })] }));
  const control = core.controlFor(parsed.fields[0], parsed.catalog);
  assert.equal(control.kind, "readonly");
  assert.match(control.reason, /unsupported field type duration/);
});

test("adapter list is editable only with a complete catalog", () => {
  const parsed = core.normaliseStatus(status());
  const adapters = parsed.fields.find((entry) => entry.path === "profiles.adapters");
  const control = core.controlFor(adapters, parsed.catalog);
  assert.equal(control.kind, "adapter_list");
  assert.equal(control.rows.length, 1);

  const noCatalog = core.normaliseStatus(status({
    fields: [field("profiles.adapters", { type: "adapter_list", effective: [] })]
  }));
  const blocked = core.controlFor(noCatalog.fields[0], noCatalog.catalog);
  assert.equal(blocked.kind, "readonly");
  assert.match(blocked.reason, /does not publish an adapter catalog/);

  const outside = core.normaliseStatus(status({
    fields: [field("profiles.adapters", {
      type: "adapter_list",
      effective: [{ namespace: "x", artifact: "not-approved", weight: 1 }],
      constraints: { artifact_choices: ["swift-r16"] }
    })]
  }));
  const refused = core.controlFor(outside.fields[0], outside.catalog);
  assert.equal(refused.kind, "readonly");
  assert.match(refused.reason, /outside the published catalog/);
});

test("drafts track dirtiness and revert cleanly", () => {
  let state = model();
  assert.equal(core.dirtyCount(state), 0);
  state = core.setDraft(state, "server.host", "0.0.0.0");
  assert.equal(core.dirtyCount(state), 1);
  assert.equal(state.drafts["server.host"].value, "0.0.0.0");
  state = core.setDraft(state, "server.host", "127.0.0.1");
  assert.equal(core.dirtyCount(state), 0);
});

test("number, enum and boolean drafts validate before submit", () => {
  const base = model();
  assert.match(core.setDraft(base, "server.port", "")["drafts"]["server.port"].error, /Enter a number/);
  assert.match(core.setDraft(base, "server.port", "65,000")["drafts"]["server.port"].error,
               /finite/);
  assert.match(core.setDraft(base, "server.port", "70000")["drafts"]["server.port"].error,
               /at most 65535/);
  assert.match(core.setDraft(base, "server.port", "1.5")["drafts"]["server.port"].error,
               /whole number/);
  assert.match(core.setDraft(base, "quality.default", "turbo")["drafts"]["quality.default"].error,
               /reported values/);
  const bool = core.setDraft(base, "logging.trace", true);
  assert.equal(bool.drafts["logging.trace"].value, true);
  assert.equal(core.buildEdits(bool).edits[0].value, true);
});

test("invalid drafts block save and are reported per path", () => {
  let state = core.setDraft(model(), "server.port", "70000");
  assert.equal(core.canSave(state).ok, false);
  const built = core.buildEdits(state);
  assert.equal(built.edits.length, 0);
  assert.equal(built.invalid[0].path, "server.port");
});

test("adapter rows submit one whole typed list", () => {
  let state = model();
  const field = state.fieldByPath["profiles.adapters"];
  const rows = field.effective.concat([{ namespace: "uncen", artifact: "uncen-r8", weight: 0.25 }]);
  state = core.setAdapterRows(state, "profiles.adapters", rows);
  const built = core.buildEdits(state);
  assert.equal(built.invalid.length, 0);
  assert.deepEqual(built.edits, [{ path: "profiles.adapters", value: rows }]);
  assert.equal(core.canSave(Object.assign({}, state, { hasToken: true })).ok, true);
});

test("adapter rows reject duplicates, empty names and unknown artifacts", () => {
  const base = model();
  const two = (first, second) => core.setAdapterRows(base, "profiles.adapters", [
    { namespace: first, artifact: "swift-r16", weight: 1 },
    { namespace: second, artifact: "uncen-r8", weight: 1 }
  ]);
  assert.match(two("a", "a").drafts["profiles.adapters"].error, /Row 2: Duplicate namespace/);
  assert.match(two("", "b").drafts["profiles.adapters"].error, /Row 1: Enter a namespace/);
  const unknown = core.setAdapterRows(base, "profiles.adapters",
    [{ namespace: "a", artifact: "other", weight: 1 }]);
  assert.match(unknown.drafts["profiles.adapters"].error, /published artifact/);
  const badWeight = core.setAdapterRows(base, "profiles.adapters",
    [{ namespace: "a", artifact: "swift-r16", weight: null }]);
  assert.match(badWeight.drafts["profiles.adapters"].error, /finite weight/);
  assert.equal(core.buildEdits(unknown).edits.length, 0);
});

test("canSave gates on connection, write state, review and drafts", () => {
  const connected = model();
  connected.hasToken = true;
  assert.equal(core.canSave(connected).ok, false);
  assert.match(core.canSave(connected).reason, /no changes/);
  const dirty = core.setDraft(connected, "server.host", "0.0.0.0");
  assert.equal(core.canSave(dirty).ok, true);
  assert.match(core.canSave(Object.assign({}, dirty, { writeState: "read_only" })).reason,
               /write state read_only/);
  assert.match(core.canSave(Object.assign({}, dirty, { reviewRequired: true })).reason,
               /refresh and review/);
  assert.match(core.canSave(Object.assign({}, dirty, { hasToken: false })).reason,
               /operator token/);
});

test("applyResponse maps outcomes by exact path and adopts the new revision", () => {
  let state = core.setDraft(model(), "server.host", "0.0.0.0");
  const submitted = core.buildEdits(state).edits;
  state = core.applyResponse(state, {
    revision: "rev-b",
    outcomes: [{ path: "server.host", outcome: "skipped", reason: "startup boundary" }]
  }, submitted);
  assert.equal(state.revision, "rev-b");
  assert.equal(state.outcomes["server.host"].outcome, "skipped");
  assert.equal(state.outcomes["server.host"].reason, "startup boundary");
  assert.match(state.notice, /1 skipped/);
  assert.equal(state.drafts["server.host"].value, "0.0.0.0");
});

test("applyResponse never claims success it cannot see", () => {
  let state = core.setDraft(model(), "server.host", "0.0.0.0");
  const submitted = core.buildEdits(state).edits;
  const missing = core.applyResponse(state, { revision: "rev-b", outcomes: [] }, submitted);
  assert.equal(missing.outcomes["server.host"].outcome, "unknown");
  assert.match(missing.notice, /without a reported outcome/);

  const junk = core.applyResponse(state, { revision: "", outcomes: [] }, submitted);
  assert.equal(junk.outcomes["server.host"], undefined);
  assert.equal(junk.alert.code, "malformed_receipt");
  assert.equal(junk.reviewRequired, true);
  assert.equal(junk.submitting, false);

  const unknownPath = core.applyResponse(state, {
    revision: "rev-b",
    outcomes: [{ path: "not.requested", outcome: "applied" }]
  }, submitted);
  assert.equal(unknownPath.outcomes["server.host"].outcome, "unknown");
  assert.equal(unknownPath.outcomes["not.requested"], undefined);
});

test("unchanged outcome clears the draft", () => {
  let state = core.setDraft(model(), "server.host", "0.0.0.0");
  const submitted = core.buildEdits(state).edits;
  state = core.applyResponse(state, {
    revision: "rev-b", outcomes: [{ path: "server.host", outcome: "unchanged" }]
  }, submitted);
  assert.equal(core.dirtyCount(state), 0);
});

test("errors map to honest kinds without echoing values", () => {
  const conflict = core.applyError(model(), 409, {
    error: { code: "revision_conflict", message: "stale" }, last_confirmed_revision: "rev-a"
  });
  assert.equal(conflict.conflict.code, "revision_conflict");
  assert.equal(conflict.conflict.lastConfirmedRevision, "rev-a");
  assert.equal(conflict.reviewRequired, true);

  const rejected = core.applyError(model(), 422, {
    error: { code: "validation_failed", message: "port out of range", path: "server.port" },
    last_confirmed_revision: "rev-a"
  });
  assert.equal(rejected.fieldErrors["server.port"], "port out of range");
  assert.equal(rejected.lastConfirmedRevision, "rev-a");
  assert.match(rejected.alert.text, /Last confirmed revision: rev-a/);

  const foreignPath = core.applyError(model(), 422, {
    error: { code: "validation_failed", message: "nope", path: "made.up" }
  });
  assert.equal(foreignPath.fieldErrors["made.up"], undefined);

  assert.equal(core.applyError(model(), 503,
    { error: { code: "reconciliation_required", message: "" } }).reviewRequired, true);
  assert.equal(core.applyError(model(), 503,
    { error: { code: "busy", message: "" } }).alert.kind, "busy");
  assert.equal(core.applyError(model(), 500,
    { error: { code: "persistence_failed", message: "" } }).alert.kind, "failed");
  assert.equal(core.applyError(model(), 401, null).alert.kind, "auth");
  const lost = core.applyError(model(), 0, null);
  assert.equal(lost.alert.kind, "network");
  assert.equal(lost.reviewRequired, true);
  assert.equal(core.applyError(model(), 418, { error: { code: "teapot", message: "" } }).alert.code,
               "teapot");
});

test("reconcile drops a draft the server has already accepted", () => {
  let state = model();
  state.hasToken = true;
  state = core.setDraft(state, "server.host", "0.0.0.0");
  const accepted = core.normaliseStatus(status({ revision: "rev-b", fields: [
    field("server.host", { effective: "0.0.0.0" })
  ] }));
  assert.equal(core.dirtyCount(core.reconcile(state, accepted)), 0);
});

test("reconcile keeps dirty drafts and clears stale outcomes", () => {
  let state = model();
  state.hasToken = true;
  state = core.setDraft(state, "server.host", "0.0.0.0");
  state = core.applyResponse(state, {
    revision: "rev-b", outcomes: [{ path: "server.host", outcome: "applied" }]
  }, [{ path: "server.host", value: "0.0.0.0" }]);
  const next = core.normaliseStatus(status({ revision: "rev-c" }));
  const mergedState = core.reconcile(state, next);
  assert.equal(mergedState.revision, "rev-c");
  assert.equal(Object.keys(mergedState.outcomes).length, 0);
  assert.equal(core.dirtyCount(mergedState), 1);
  assert.equal(mergedState.drafts["server.host"].value, "0.0.0.0");
});

test("view exposes one row per field with reasons and outcomes", () => {
  let state = model();
  state = core.setDraft(state, "server.port", 9000);
  state = core.applyResponse(state, {
    revision: "rev-b",
    outcomes: [{ path: "server.port", outcome: "applied", reason: "next request" }]
  }, core.buildEdits(state).edits);
  const rendered = core.view(state);
  assert.equal(rendered.revision, "rev-b");
  assert.equal(rendered.writeState, "ready");
  const rows = rendered.groups.flatMap((group) => group.rows);
  const port = rows.find((row) => row.path === "server.port");
  assert.equal(port.outcome, "applied");
  assert.equal(port.outcomeReason, "next request");
  const secret = rows.find((row) => row.path === "auth.token_ref");
  assert.equal(secret.effectiveText, "configured — value not shown");
  const readonly = rows.find((row) => row.path === "engine.startup_only");
  assert.equal(readonly.readOnly, true);
  assert.match(readonly.reason, /startup-only/);
  const adapters = rows.find((row) => row.path === "profiles.adapters");
  assert.equal(adapters.adapterRows.length, 1);
  assert.equal(adapters.adapterOptions.length, 2);
});
