/*
 * DaFlash operator configuration panel.
 *
 * Two layers in one built-in asset:
 *   - core: pure functions over a model derived from wire v1 (no DOM), exported
 *     as globalThis.DaFlashPanelCore so tests exercise these exact bytes;
 *   - dom: a thin renderer and event layer that only calls the core and the
 *     management endpoint.
 *
 * Hard rules: no storage, no cookies, no inline HTML from data, no automatic
 * retry, no invented paths, no success without a server outcome, and no secret
 * value in the document. A typed adapter list is submitted as one field value,
 * never as dynamic per-namespace paths.
 */
(function (global) {
  "use strict";

  var STATUS_PATH = "/panel/api/status";
  var APPLY_PATH = "/panel/api/apply";
  var UI_REVISION_PATH = "/panel/api/ui-revision";
  var PANEL_PAGE_PATH = "/panel/";
  var UI_REVISION_BYTES = 256;
  var POLL_DEADLINE_MS = 1000;
  var POLL_CADENCE_MS = 2000;
  var POLL_RETRY_MS = 10000;
  var DOCUMENT_PATH = /^\/panel\/ui\/([0-9a-f]{64})\.html$/;
  var API_VERSION = /^([1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})$/;
  var UI_REVISION_HEX = /^[0-9a-f]{64}$/;
  var WRITE_STATES = ["ready", "read_only", "reconciliation_required"];
  var OUTCOMES = ["applied", "skipped", "unchanged"];
  var NUMBER_TYPES = ["int", "integer", "float", "number"];
  var BOOL_TYPES = ["bool", "boolean"];
  var TEXT_TYPES = ["string", "path", "text", "secret"];
  var ENUM_TYPES = ["enum", "choice", "choices"];
  var LIST_TYPES = ["adapter_list"];

  function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
  }

  function hasOwn(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
  }

  function fail(code, message) {
    var error = new Error(message || code);
    error.code = code;
    return error;
  }

  function slugify(path) {
    return String(path)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "field";
  }

  function humanise(path) {
    var last = String(path).split(".").pop() || String(path);
    var words = last.replace(/[_-]+/g, " ").trim();
    if (!words) {
      return String(path);
    }
    return words.charAt(0).toUpperCase() + words.slice(1);
  }

  function groupOf(path) {
    var first = String(path).split(".")[0];
    return first || "root";
  }

  function formatValue(value) {
    if (value === null) {
      return "null";
    }
    if (value === undefined) {
      return "not reported";
    }
    if (typeof value === "string") {
      return value === "" ? '""' : value;
    }
    if (typeof value === "number" || typeof value === "boolean") {
      return String(value);
    }
    try {
      return JSON.stringify(value);
    } catch (error) {
      return String(value);
    }
  }

  function valuesEqual(left, right) {
    if (left === right) {
      return true;
    }
    if (left === null || right === null || left === undefined || right === undefined) {
      return false;
    }
    try {
      return JSON.stringify(left) === JSON.stringify(right);
    } catch (error) {
      return false;
    }
  }

  function normaliseChoices(raw) {
    if (!Array.isArray(raw)) {
      return [];
    }
    return raw.map(function (entry) {
      if (typeof entry === "string") {
        return entry;
      }
      if (isRecord(entry) && typeof entry.id === "string") {
        return entry.id;
      }
      return null;
    }).filter(function (entry) { return entry !== null; });
  }

  function normaliseCatalog(rawArtifacts, fields) {
    var catalog = [];
    var byId = Object.create(null);
    function add(id, label, base, available) {
      if (typeof id !== "string" || id === "" || byId[id]) {
        return;
      }
      var entry = { id: id, label: typeof label === "string" && label !== "" ? label : id,
                    base: typeof base === "string" ? base : "",
                    available: available !== false };
      byId[id] = entry;
      catalog.push(entry);
    }
    if (Array.isArray(rawArtifacts)) {
      rawArtifacts.filter(isRecord).forEach(function (entry) {
        add(entry.id, entry.label, entry.base, entry.available);
      });
    }
    fields.forEach(function (field) {
      field.artifactChoices.forEach(function (id) { add(id, id, "", true); });
    });
    return catalog;
  }

  function normaliseField(raw, index) {
    if (!isRecord(raw) || typeof raw.path !== "string" || raw.path === "") {
      throw fail("malformed_status", "field " + index + " has no path");
    }
    var type = typeof raw.type === "string" ? raw.type.toLowerCase() : "";
    var constraints = isRecord(raw.constraints) ? raw.constraints : {};
    return {
      path: raw.path,
      type: type,
      effective: raw.secret === true ? null : (hasOwn(raw, "effective") ? raw.effective : undefined),
      mutable: raw.mutable === true,
      activation: typeof raw.activation === "string" ? raw.activation : "",
      reason: typeof raw.reason === "string" ? raw.reason : "",
      secret: raw.secret === true,
      constraints: constraints,
      choices: normaliseChoices(constraints.choices),
      artifactChoices: normaliseChoices(constraints.artifact_choices)
    };
  }

  function normaliseStatus(raw) {
    if (!isRecord(raw)) {
      throw fail("malformed_status", "status is not an object");
    }
    if (typeof raw.revision !== "string" || raw.revision === "") {
      throw fail("malformed_status", "status has no revision");
    }
    if (WRITE_STATES.indexOf(raw.write_state) < 0) {
      throw fail("malformed_status", "status has an unknown write_state");
    }
    if (!Array.isArray(raw.fields)) {
      throw fail("malformed_status", "status has no fields");
    }
    var seen = Object.create(null);
    var fields = raw.fields.map(function (entry, index) {
      var field = normaliseField(entry, index);
      if (seen[field.path]) {
        throw fail("malformed_status", "duplicate field path " + field.path);
      }
      seen[field.path] = true;
      return field;
    });
    return {
      revision: raw.revision,
      writeState: raw.write_state,
      fields: fields,
      catalog: normaliseCatalog(raw.artifacts, fields)
    };
  }

  function controlFor(field, catalog) {
    if (field.secret) {
      return { kind: "readonly",
               reason: "secret values cannot be viewed or edited here" };
    }
    if (!field.mutable) {
      return { kind: "readonly",
               reason: field.reason || "this setting is not editable while the engine is running" };
    }
    if (BOOL_TYPES.indexOf(field.type) >= 0) {
      return { kind: "checkbox" };
    }
    if (NUMBER_TYPES.indexOf(field.type) >= 0) {
      var integer = field.type === "int" || field.type === "integer";
      var control = { kind: "number", step: integer ? 1 : "any" };
      if (typeof field.constraints.min === "number" && isFinite(field.constraints.min)) {
        control.min = field.constraints.min;
      }
      if (typeof field.constraints.max === "number" && isFinite(field.constraints.max)) {
        control.max = field.constraints.max;
      }
      if (!integer && typeof field.constraints.step === "number" && isFinite(field.constraints.step)
          && field.constraints.step > 0) {
        control.step = field.constraints.step;
      }
      return control;
    }
    if (ENUM_TYPES.indexOf(field.type) >= 0) {
      if (field.choices.length === 0) {
        return { kind: "readonly", reason: "enum setting without a choice list" };
      }
      return { kind: "select", options: field.choices };
    }
    if (TEXT_TYPES.indexOf(field.type) >= 0) {
      return { kind: "text", secret: field.secret === true };
    }
    if (LIST_TYPES.indexOf(field.type) >= 0) {
      return adapterListControl(field, catalog);
    }
    return { kind: "readonly",
             reason: field.reason || "unsupported field type " + (field.type || "(missing)") };
  }

  function adapterRows(raw) {
    if (!Array.isArray(raw)) {
      return null;
    }
    return raw.map(function (entry) {
      if (!isRecord(entry)) {
        return null;
      }
      return {
        namespace: typeof entry.namespace === "string" ? entry.namespace : "",
        artifact: typeof entry.artifact === "string" ? entry.artifact : "",
        weight: typeof entry.weight === "number" ? entry.weight : null
      };
    });
  }

  function adapterListControl(field, catalog) {
    var rows = adapterRows(field.effective);
    if (rows === null) {
      return { kind: "readonly", reason: field.reason || "adapter list is not an array of entries" };
    }
    if (catalog.length === 0) {
      return { kind: "readonly", reason: field.reason || "the server does not publish an adapter catalog" };
    }
    var allowed = Object.create(null);
    catalog.forEach(function (entry) { allowed[entry.id] = entry; });
    for (var index = 0; index < rows.length; index += 1) {
      var row = rows[index];
      if (row === null || !allowed[row.artifact]) {
        return { kind: "readonly",
                 reason: field.reason || "a configured namespace uses an artifact outside the published catalog" };
      }
    }
    return { kind: "adapter_list", rows: rows, options: catalog };
  }

  function emptyModel() {
    return {
      revision: null,
      writeState: null,
      fields: [],
      fieldByPath: Object.create(null),
      catalog: [],
      drafts: Object.create(null),
      outcomes: Object.create(null),
      fieldErrors: Object.create(null),
      serverNow: Object.create(null),
      lastConfirmedRevision: null,
      conflict: null,
      alert: null,
      notice: "",
      submitting: false,
      confirming: false,
      connected: false,
      hasToken: false,
      reviewRequired: false,
      reloadRequired: false,
      appliedRevision: null
    };
  }

  function modelFromStatus(status, previous) {
    var model = emptyModel();
    model.revision = status.revision;
    model.writeState = status.writeState;
    model.fields = status.fields;
    status.fields.forEach(function (field) {
      model.fieldByPath[field.path] = field;
    });
    model.catalog = status.catalog;
    model.connected = true;
    model.hasToken = previous ? previous.hasToken : false;
    if (previous) {
      model.drafts = previous.drafts;
      model.outcomes = previous.outcomes;
      model.fieldErrors = previous.fieldErrors;
      model.confirming = previous.confirming === true;
    }
    return model;
  }

  function rawOf(field) {
    if (field.effective === null || field.effective === undefined) {
      return "";
    }
    return String(field.effective);
  }

  function parseDraft(field, control, raw) {
    if (control.kind === "checkbox") {
      return { value: raw === true };
    }
    if (control.kind === "number") {
      var text = String(raw).trim();
      if (text === "") {
        return { error: "Enter a number" };
      }
      var value = Number(text);
      if (!isFinite(value)) {
        return { error: "Enter a finite number" };
      }
      if (control.step === 1 && !Number.isInteger(value)) {
        return { error: "Enter a whole number" };
      }
      if (typeof control.min === "number" && value < control.min) {
        return { error: "Must be at least " + control.min };
      }
      if (typeof control.max === "number" && value > control.max) {
        return { error: "Must be at most " + control.max };
      }
      return { value: value };
    }
    if (control.kind === "select") {
      var found = control.options.some(function (option) { return String(option) === String(raw); });
      return found ? { value: raw } : { error: "Choose one of the reported values" };
    }
    return { value: String(raw) };
  }

  function withDraft(model, path, draft) {
    var next = Object.assign({}, model, {
      drafts: Object.assign(Object.create(null), model.drafts),
      outcomes: Object.assign(Object.create(null), model.outcomes),
      fieldErrors: Object.assign(Object.create(null), model.fieldErrors),
      reviewRequired: false,
      notice: ""
    });
    if (draft.dirty || draft.error) {
      next.drafts[path] = draft;
    } else {
      delete next.drafts[path];
    }
    delete next.outcomes[path];
    delete next.fieldErrors[path];
    return next;
  }

  function setDraft(model, path, raw) {
    var field = model.fieldByPath[path];
    if (!field) {
      return model;
    }
    var control = controlFor(field, model.catalog);
    if (control.kind === "readonly" || control.kind === "adapter_list") {
      return model;
    }
    var parsed = parseDraft(field, control, raw);
    return withDraft(model, path, {
      raw: control.kind === "checkbox" ? (raw === true) : String(raw),
      value: parsed.value,
      error: parsed.error || null,
      dirty: parsed.error ? true : !valuesEqual(parsed.value, field.effective)
    });
  }

  function validateAdapterRows(rows, catalog) {
    var allowed = Object.create(null);
    catalog.forEach(function (entry) { allowed[entry.id] = entry; });
    var seen = Object.create(null);
    var errors = rows.map(function () { return ""; });
    var first = -1;
    rows.forEach(function (row, index) {
      var error = "";
      var namespace = (row && typeof row.namespace === "string") ? row.namespace.trim() : "";
      if (namespace === "") {
        error = "Enter a namespace";
      } else if (seen[namespace]) {
        error = "Duplicate namespace";
      } else if (!allowed[row.artifact]) {
        error = "Choose a published artifact";
      } else if (row.weight === null || !isFinite(row.weight)) {
        error = "Enter a finite weight";
      }
      if (namespace !== "") {
        seen[namespace] = true;
      }
      errors[index] = error;
      if (error !== "" && first < 0) {
        first = index;
      }
    });
    return { errors: errors, firstError: first };
  }

  function setAdapterRows(model, path, rows) {
    var field = model.fieldByPath[path];
    if (!field) {
      return model;
    }
    var control = controlFor(field, model.catalog);
    if (control.kind !== "adapter_list") {
      return model;
    }
    var normalised = rows.map(function (row) {
      return {
        namespace: typeof row.namespace === "string" ? row.namespace : "",
        artifact: typeof row.artifact === "string" ? row.artifact : "",
        weight: typeof row.weight === "number" ? row.weight : null
      };
    });
    var checked = validateAdapterRows(normalised, model.catalog);
    return withDraft(model, path, {
      rows: normalised,
      rowErrors: checked.errors,
      firstError: checked.firstError,
      error: checked.firstError >= 0
        ? "Row " + (checked.firstError + 1) + ": " + checked.errors[checked.firstError] : null,
      dirty: !valuesEqual(normalised, control.rows)
    });
  }

  function draftOf(model, field) {
    return model.drafts[field.path] || null;
  }

  function dirtyCount(model) {
    return Object.keys(model.drafts).length;
  }

  function invalidPaths(model) {
    return Object.keys(model.drafts).filter(function (path) {
      return model.drafts[path].error;
    });
  }

  function canSave(model) {
    if (!model.connected || !model.hasToken) {
      return { ok: false, reason: "connect with an operator token first" };
    }
    if (model.writeState !== "ready") {
      return { ok: false, reason: "the engine reports write state " + String(model.writeState) };
    }
    if (model.reviewRequired) {
      return { ok: false, reason: "refresh and review the engine state before saving again" };
    }
    if (model.reloadRequired) {
      return { ok: false, reason: "reload this page to match the engine panel API" };
    }
    if (model.submitting) {
      return { ok: false, reason: "a submission is in progress" };
    }
    if (model.confirming) {
      return { ok: false, reason: "the last save is waiting for its status confirmation" };
    }
    if (dirtyCount(model) === 0) {
      return { ok: false, reason: "there are no changes to save" };
    }
    if (invalidPaths(model).length > 0) {
      return { ok: false, reason: "fix the invalid values first" };
    }
    return { ok: true, reason: "" };
  }

  function buildEdits(model) {
    var invalid = [];
    var edits = [];
    var unchanged = 0;
    model.fields.forEach(function (field) {
      var draft = draftOf(model, field);
      if (!draft) {
        return;
      }
      if (draft.error) {
        invalid.push({ path: field.path, message: draft.error });
        return;
      }
      if (field.type !== "" && LIST_TYPES.indexOf(field.type) >= 0) {
        if (valuesEqual(draft.rows, adapterRows(field.effective))) {
          unchanged += 1;
          return;
        }
        edits.push({ path: field.path, value: draft.rows });
        return;
      }
      if (valuesEqual(draft.value, field.effective)) {
        unchanged += 1;
        return;
      }
      edits.push({ path: field.path, value: draft.value });
    });
    return { edits: edits, invalid: invalid, unchanged: unchanged };
  }

  function discardDrafts(model) {
    return Object.assign({}, model, {
      drafts: Object.create(null),
      outcomes: Object.create(null),
      fieldErrors: Object.create(null),
      serverNow: Object.create(null),
      notice: ""
    });
  }

  function errorKind(status, body) {
    var code = body && isRecord(body.error) && typeof body.error.code === "string" ? body.error.code : "";
    if (status === 409 && code === "panel_api_incompatible") {
      return "incompatible";
    }
    if (status === 409) {
      return "conflict";
    }
    if (status === 422) {
      return "validation";
    }
    if (status === 503 && code === "reconciliation_required") {
      return "reconciliation";
    }
    if (status === 503) {
      return "busy";
    }
    if (status === 401 || status === 403) {
      return "auth";
    }
    if (status === 500) {
      return "failed";
    }
    if (status === 0) {
      return "network";
    }
    return "unknown";
  }

  var ERROR_TEXT = {
    conflict: "The engine reports a newer revision; this submission was not applied.",
    incompatible: "This page speaks a panel API the engine does not accept. Nothing was written; reload this page to match the engine.",
    validation: "The engine rejected the submission. Nothing was written.",
    reconciliation: "The engine needs a reconciliation read before it accepts edits.",
    busy: "The engine is busy with another configuration change. Review and try again.",
    auth: "The operator token was rejected. Enter it again.",
    failed: "The engine could not complete the change. The previous revision stays active.",
    network: "The response was lost. Nothing was retried automatically; refresh and review.",
    unknown: "The engine returned an error this page does not recognise."
  };

  function applyError(model, status, body) {
    var kind = errorKind(status, body);
    var error = body && isRecord(body.error) ? body.error : {};
    var message = typeof error.message === "string" ? error.message : "";
    var code = typeof error.code === "string" ? error.code : "http_" + status;
    var path = typeof error.path === "string" ? error.path : "";
    var last = body && typeof body.last_confirmed_revision === "string"
      ? body.last_confirmed_revision : null;
    var next = Object.assign({}, model, { submitting: false, notice: "" });
    next.alert = {
      kind: kind,
      code: code,
      message: message,
      path: path,
      text: ERROR_TEXT[kind] + (message ? " " + message : "")
        + (last ? " Last confirmed revision: " + last + "." : "")
    };
    if (last !== null) {
      next.lastConfirmedRevision = last;
    }
    if (kind === "conflict") {
      next.conflict = { code: code, lastConfirmedRevision: last };
      next.reviewRequired = true;
    }
    if (kind === "incompatible") {
      next.reloadRequired = true;
    }
    if (kind === "validation") {
      if (path && hasOwn(model.fieldByPath, path)) {
        next.fieldErrors = Object.assign(Object.create(null), model.fieldErrors);
        next.fieldErrors[path] = message || "rejected by the engine";
      }
    }
    if (kind === "reconciliation" || kind === "network" || kind === "auth") {
      next.reviewRequired = true;
    }
    return next;
  }

  function receiptError(model) {
    return Object.assign({}, model, {
      submitting: false,
      reviewRequired: true,
      notice: "",
      alert: {
        kind: "receipt",
        code: "malformed_receipt",
        message: "",
        path: "",
        text: "The engine answered 200 but the receipt could not be read. Nothing is assumed; refresh and review before saving again."
      }
    });
  }

  function applyResponse(model, body, submitted) {
    if (!isRecord(body) || typeof body.revision !== "string" || body.revision === ""
        || !Array.isArray(body.outcomes)) {
      return receiptError(model);
    }
    var outcomes = Object.create(null);
    var known = Object.create(null);
    submitted.forEach(function (edit) { known[edit.path] = true; });
    body.outcomes.forEach(function (entry) {
      if (!isRecord(entry) || typeof entry.path !== "string" || !known[entry.path]) {
        return;
      }
      if (OUTCOMES.indexOf(entry.outcome) < 0) {
        return;
      }
      outcomes[entry.path] = {
        outcome: entry.outcome,
        reason: typeof entry.reason === "string" ? entry.reason : ""
      };
    });
    submitted.forEach(function (edit) {
      if (!outcomes[edit.path]) {
        outcomes[edit.path] = { outcome: "unknown", reason: "the engine did not report this path" };
      }
    });
    var counts = { applied: 0, skipped: 0, unchanged: 0, unknown: 0 };
    Object.keys(outcomes).forEach(function (path) {
      counts[outcomes[path].outcome] = (counts[outcomes[path].outcome] || 0) + 1;
    });
    var drafts = Object.assign(Object.create(null), model.drafts);
    submitted.forEach(function (edit) {
      if (outcomes[edit.path].outcome === "unchanged") {
        delete drafts[edit.path];
      }
    });
    // The save keeps ownership through its status confirmation via `confirming`,
    // which only the save itself releases.
    return Object.assign({}, model, {
      revision: body.revision,
      outcomes: outcomes,
      drafts: drafts,
      submitting: false,
      alert: null,
      conflict: null,
      appliedRevision: body.revision,
      notice: "Engine revision " + body.revision + ": " + counts.applied + " applied, "
        + counts.skipped + " skipped, " + counts.unchanged + " unchanged"
        + (counts.unknown ? ", " + counts.unknown + " without a reported outcome" : "") + "."
    });
  }

  function reconcile(model, status) {
    var base = modelFromStatus(status, model);
    var drafts = Object.create(null);
    var serverNow = Object.create(null);
    Object.keys(model.drafts).forEach(function (path) {
      var draft = model.drafts[path];
      var field = base.fieldByPath[path];
      if (!field) {
        return;
      }
      var current = draft.rows !== undefined ? draft.rows : draft.value;
      if (!draft.error && valuesEqual(current, field.effective)) {
        return;
      }
      if (draft.error || draft.dirty) {
        drafts[path] = draft;
        var shown = field.secret ? "configured — value not shown" : formatValue(field.effective);
        if (!valuesEqual(current, field.effective)) {
          serverNow[path] = shown;
        }
      }
    });
    base.drafts = drafts;
    base.outcomes = status.revision === model.revision ? model.outcomes : Object.create(null);
    base.fieldErrors = Object.create(null);
    base.serverNow = serverNow;
    base.conflict = null;
    base.alert = null;
    base.reviewRequired = false;
    base.notice = model.notice;
    return base;
  }

  function adapterRowState(field, control, draft) {
    var rows = draft ? draft.rows : (control.rows || []);
    var rowErrors = draft ? draft.rowErrors : rows.map(function () { return ""; });
    return rows.map(function (row, index) {
      return {
        index: index,
        namespace: row.namespace,
        artifact: row.artifact,
        weight: row.weight === null ? "" : String(row.weight),
        error: rowErrors[index] || ""
      };
    });
  }

  function view(model) {
    var groups = [];
    var byGroup = Object.create(null);
    model.fields.forEach(function (field) {
      var control = controlFor(field, model.catalog);
      var draft = model.drafts[field.path] || null;
      var outcome = model.outcomes[field.path] || null;
      var error = model.fieldErrors[field.path] || (draft && draft.error) || "";
      var groupName = groupOf(field.path);
      var group = byGroup[groupName];
      if (!group) {
        group = { name: groupName, slug: slugify(groupName), label: humanise(groupName), rows: [] };
        byGroup[groupName] = group;
        groups.push(group);
      }
      var rowModel = {
        path: field.path,
        slug: slugify(field.path),
        label: humanise(field.path),
        rawPath: field.path,
        type: field.type,
        control: control,
        effectiveText: field.secret ? "configured — value not shown" : formatValue(field.effective),
        secret: field.secret,
        mutable: field.mutable,
        activation: field.activation,
        reason: control.kind === "readonly" ? control.reason : field.reason,
        draftRaw: draft ? draft.raw : rawOf(field),
        dirty: Boolean(draft && draft.dirty),
        outcome: outcome ? outcome.outcome : "",
        outcomeReason: outcome ? outcome.reason : "",
        error: error,
        serverNow: model.serverNow[field.path] || "",
        readOnly: control.kind === "readonly",
        adapterRows: control.kind === "adapter_list" ? adapterRowState(field, control, draft) : [],
        adapterOptions: control.kind === "adapter_list" ? model.catalog : []
      };
      group.rows.push(rowModel);
    });
    var save = canSave(model);
    var counts = { applied: 0, skipped: 0, unchanged: 0, unknown: 0 };
    Object.keys(model.outcomes).forEach(function (path) {
      var outcome = model.outcomes[path].outcome;
      counts[outcome] = (counts[outcome] || 0) + 1;
    });
    return {
      revision: model.revision || "",
      writeState: model.writeState || "disconnected",
      connected: model.connected,
      hasToken: model.hasToken,
      groups: groups,
      catalog: model.catalog,
      dirtyCount: dirtyCount(model),
      canSave: save.ok,
      blockedReason: save.reason,
      alert: model.alert,
      conflict: model.conflict,
      notice: model.notice,
      counts: counts,
      appliedRevision: model.appliedRevision || "",
      lastConfirmedRevision: model.lastConfirmedRevision || "",
      submitting: model.submitting,
      reloadRequired: model.reloadRequired === true
    };
  }

  /* ---------------------------------------------- versioned document (PNL-01)
   *
   * The loaded document is exactly /panel/ui/<64 lowercase hex>.html and carries
   * one head meta daflash-panel-api with a canonical nonzero u16 major.minor.
   * Both are read once at boot: a document identity is never derived from a
   * response, and a page without both stays a legacy preview with no watch.
   */

  function documentIdentity(location, apiMeta) {
    var pathname = location && typeof location.pathname === "string" ? location.pathname : "";
    var search = location && typeof location.search === "string" ? location.search : "";
    var path = DOCUMENT_PATH.exec(pathname);
    if (!path || search !== "") {
      return { ok: false, reason: "document_path" };
    }
    if (typeof apiMeta !== "string") {
      return { ok: false, reason: "api_meta" };
    }
    var version = API_VERSION.exec(apiMeta);
    if (!version || Number(version[1]) > 65535 || Number(version[2]) > 65535) {
      return { ok: false, reason: "api_version" };
    }
    return {
      ok: true,
      reason: "",
      documentHash: path[1],
      apiHeader: version[1] + "." + version[2]
    };
  }

  /* ------------------------------------------------- revision body (PNL-02)
   *
   * A reload hint is a bounded UTF-8 object with exactly the one member
   * ui_revision holding 64 lowercase hex characters. No escape sequence is
   * accepted and the literal member name occurs exactly once, so a repeated
   * member cannot be collapsed by a JSON parser.
   */

  function parseUiRevision(bytes) {
    if (!(bytes instanceof Uint8Array) || bytes.length === 0 || bytes.length > UI_REVISION_BYTES) {
      return { ok: false, reason: "body_size" };
    }
    if (typeof TextDecoder !== "function") {
      return { ok: false, reason: "no_decoder" };
    }
    var text;
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    } catch (error) {
      return { ok: false, reason: "body_encoding" };
    }
    if (text.indexOf("\\") !== -1) {
      return { ok: false, reason: "body_escape" };
    }
    if (text.split('"ui_revision"').length !== 2) {
      return { ok: false, reason: "body_fields" };
    }
    var parsed;
    try {
      parsed = JSON.parse(text);
    } catch (error) {
      return { ok: false, reason: "body_json" };
    }
    if (!isRecord(parsed) || Object.keys(parsed).length !== 1
        || typeof parsed.ui_revision !== "string" || !UI_REVISION_HEX.test(parsed.ui_revision)) {
      return { ok: false, reason: "body_fields" };
    }
    return { ok: true, reason: "", uiRevision: parsed.ui_revision };
  }

  /* -------------------------------------------- reload eligibility (PNL-03)
   *
   * A hint is only authority for a visible, authenticated, clean, idle and fully
   * reconciled tab. The decision is taken again at the moment of leaving, so a
   * draft that appears after a poll was dispatched still blocks the reload.
   */

  function reloadEligibility(model, hidden) {
    if (hidden === true) {
      return { ok: false, reason: "hidden" };
    }
    if (!model.connected || !model.hasToken) {
      return { ok: false, reason: "disconnected" };
    }
    if (model.submitting) {
      return { ok: false, reason: "submitting" };
    }
    if (model.confirming) {
      return { ok: false, reason: "confirming" };
    }
    if (model.reviewRequired) {
      return { ok: false, reason: "review" };
    }
    if (model.conflict) {
      return { ok: false, reason: "conflict" };
    }
    if (model.alert) {
      return { ok: false, reason: "alert" };
    }
    if (Object.keys(model.fieldErrors).length > 0) {
      return { ok: false, reason: "field_errors" };
    }
    if (dirtyCount(model) > 0) {
      return { ok: false, reason: "drafts" };
    }
    return { ok: true, reason: "" };
  }

  var core = {
    STATUS_PATH: STATUS_PATH,
    APPLY_PATH: APPLY_PATH,
    UI_REVISION_PATH: UI_REVISION_PATH,
    PANEL_PAGE_PATH: PANEL_PAGE_PATH,
    UI_REVISION_BYTES: UI_REVISION_BYTES,
    POLL_DEADLINE_MS: POLL_DEADLINE_MS,
    POLL_CADENCE_MS: POLL_CADENCE_MS,
    POLL_RETRY_MS: POLL_RETRY_MS,
    documentIdentity: documentIdentity,
    parseUiRevision: parseUiRevision,
    reloadEligibility: reloadEligibility,
    WRITE_STATES: WRITE_STATES,
    OUTCOMES: OUTCOMES,
    slugify: slugify,
    humanise: humanise,
    groupOf: groupOf,
    formatValue: formatValue,
    valuesEqual: valuesEqual,
    normaliseStatus: normaliseStatus,
    controlFor: controlFor,
    modelFromStatus: modelFromStatus,
    emptyModel: emptyModel,
    setDraft: setDraft,
    setAdapterRows: setAdapterRows,
    draftOf: draftOf,
    dirtyCount: dirtyCount,
    canSave: canSave,
    invalidPaths: invalidPaths,
    buildEdits: buildEdits,
    discardDrafts: discardDrafts,
    applyResponse: applyResponse,
    applyError: applyError,
    reconcile: reconcile,
    view: view,
    errorKind: errorKind
  };
  global.DaFlashPanelCore = core;

  if (typeof document === "undefined") {
    return;
  }

  /* ------------------------------------------------------------------ DOM */

  var auth = { token: "" };
  var state = { model: emptyModel(), mounted: "", focusTarget: "" };
  var loaded = { identity: documentIdentity(global.location, apiMetaContent()) };
  var reloadBlockedByConfirmation = false;

  function byId(id) {
    return document.getElementById(id);
  }

  function element(tag, options) {
    var node = document.createElement(tag);
    var settings = options || {};
    if (settings.className) {
      node.className = settings.className;
    }
    if (settings.text !== undefined) {
      node.textContent = settings.text;
    }
    if (settings.attrs) {
      Object.keys(settings.attrs).forEach(function (name) {
        node.setAttribute(name, settings.attrs[name]);
      });
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function setHidden(node, hidden) {
    node.hidden = hidden;
  }

  function announce(text, isError) {
    var node = byId(isError ? "panel-alert" : "panel-notice");
    node.textContent = text || "";
    setHidden(node, !text);
  }

  function applyChrome(modelView) {
    var root = byId("panel");
    root.setAttribute("data-revision", modelView.revision);
    root.setAttribute("data-write-state", modelView.connected ? modelView.writeState : "disconnected");

    var revision = byId("panel-revision");
    revision.textContent = modelView.revision || "not read";
    revision.setAttribute("data-revision", modelView.revision);

    var writeState = byId("panel-write-state");
    writeState.textContent = modelView.connected ? modelView.writeState : "disconnected";
    writeState.setAttribute("data-state", modelView.connected ? modelView.writeState : "disconnected");

    var dirty = byId("panel-dirty");
    dirty.textContent = String(modelView.dirtyCount);
    dirty.setAttribute("data-count", String(modelView.dirtyCount));

    var connection = byId("panel-connection");
    connection.textContent = modelView.connected ? "Connected with an operator token" : "Not connected";
    connection.setAttribute("data-connected", modelView.connected ? "true" : "false");
    setHidden(byId("panel-token-form"), modelView.connected);

    var save = byId("panel-save");
    save.disabled = !modelView.canSave;
    save.setAttribute("aria-disabled", modelView.canSave ? "false" : "true");
    byId("panel-actions-note").textContent = modelView.canSave
      ? modelView.dirtyCount + " change(s) ready to submit against revision " + modelView.revision
      : (modelView.blockedReason || "no changes");

    var conflict = byId("panel-conflict");
    if (modelView.conflict) {
      conflict.textContent = "Revision conflict (" + modelView.conflict.code + "). Last confirmed revision: "
        + (modelView.conflict.lastConfirmedRevision || "unknown")
        + ". Drafts are kept; refresh to compare with the engine before saving again.";
      conflict.setAttribute("data-code", modelView.conflict.code);
      conflict.setAttribute("data-last-confirmed-revision", modelView.conflict.lastConfirmedRevision || "");
      setHidden(conflict, false);
    } else {
      conflict.textContent = "";
      conflict.setAttribute("data-code", "");
      conflict.setAttribute("data-last-confirmed-revision", "");
      setHidden(conflict, true);
    }

    var alert = byId("panel-alert");
    if (modelView.alert) {
      alert.textContent = modelView.alert.text;
      alert.setAttribute("data-code", modelView.alert.code);
      alert.setAttribute("data-last-confirmed-revision", modelView.lastConfirmedRevision);
      setHidden(alert, false);
    } else {
      alert.textContent = "";
      alert.setAttribute("data-code", "");
      alert.setAttribute("data-last-confirmed-revision", "");
      setHidden(alert, true);
    }

    announce(modelView.notice, false);
    byId("panel-endpoint").textContent = "Management endpoint: " + location.origin + STATUS_PATH;
  }

  function mountGroups(modelView) {
    var toc = byId("panel-groups");
    var content = byId("panel-groups-content");
    clear(toc);
    clear(content);
    modelView.groups.forEach(function (group) {
      var item = element("li", { className: "toc-item" });
      item.appendChild(element("a", {
        text: group.label + " (" + group.rows.length + ")",
        attrs: { href: "#group-" + group.slug }
      }));
      toc.appendChild(item);

      var section = element("section", {
        className: "group",
        attrs: { id: "group-" + group.slug, "data-group": group.name,
                 "aria-labelledby": "group-" + group.slug + "-title" }
      });
      var head = element("div", { className: "group-head" });
      head.appendChild(element("h2", { text: group.label,
                                       attrs: { id: "group-" + group.slug + "-title" } }));
      head.appendChild(element("p", { className: "group-note",
                                      text: group.rows.length + " setting(s) in this group" }));
      section.appendChild(head);
      var list = element("ul", { className: "fields" });
      group.rows.forEach(function (row) { list.appendChild(mountRow(row)); });
      section.appendChild(list);
      content.appendChild(section);
    });
    setHidden(byId("panel-empty"), modelView.groups.length > 0);
  }

  function mountRow(row) {
    var item = element("li", {
      className: "field",
      attrs: {
        "data-field": row.path,
        "data-type": row.type || "",
        "data-mutable": row.mutable ? "true" : "false",
        "data-secret": row.secret ? "true" : "false",
        "data-dirty": row.dirty ? "true" : "false"
      }
    });
    var head = element("div", { className: "field-head" });
    if (row.control.kind === "adapter_list") {
      head.appendChild(element("span", {
        className: "field-label",
        text: row.label,
        attrs: { id: "field-" + row.slug + "-label" }
      }));
    } else {
      head.appendChild(element("label", { text: row.label, attrs: { for: "field-" + row.slug } }));
    }
    head.appendChild(element("code", { className: "path", text: row.rawPath }));
    item.appendChild(head);

    var effective = element("p", { className: "effective" });
    effective.appendChild(element("span", { className: "effective-label", text: "Effective" }));
    effective.appendChild(element("code", {
      className: "effective-value",
      text: row.effectiveText,
      attrs: { id: "field-" + row.slug + "-effective" }
    }));
    if (row.secret) {
      effective.appendChild(element("span", { className: "badge", text: "secret reference" }));
    }
    item.appendChild(effective);

    var control = element("div", { className: "control" });
    control.appendChild(buildControl(row));
    item.appendChild(control);

    item.appendChild(element("p", {
      className: "hint",
      text: row.activation ? "Activation boundary: " + row.activation : "Activation boundary not reported",
      attrs: { id: "field-" + row.slug + "-help" }
    }));
    if (row.reason) {
      item.appendChild(element("p", {
        className: "reason",
        text: row.reason,
        attrs: { id: "field-" + row.slug + "-reason", "data-reason": row.reason }
      }));
    }
    item.appendChild(element("p", {
      className: "outcome",
      attrs: { id: "field-" + row.slug + "-outcome", "data-outcome": row.outcome }
    }));
    item.appendChild(element("p", {
      className: "field-error",
      attrs: { id: "field-" + row.slug + "-error", role: "alert" }
    }));
    return item;
  }

  function buildControl(row) {
    var id = "field-" + row.slug;
    if (row.control.kind === "readonly") {
      var readonly = element("output", {
        className: "readonly",
        attrs: { id: id }
      });
      if (row.reason) {
        readonly.setAttribute("aria-describedby", "field-" + row.slug + "-reason");
      }
      readonly.textContent = "read-only";
      return readonly;
    }
    if (row.control.kind === "adapter_list") {
      return buildAdapterList(row);
    }
    if (row.control.kind === "checkbox") {
      var box = element("input", { attrs: { id: id, type: "checkbox" } });
      box.checked = row.draftRaw === true || row.draftRaw === "true";
      return box;
    }
    if (row.control.kind === "select") {
      var select = element("select", { attrs: { id: id } });
      row.control.options.forEach(function (option) {
        var node = element("option", { text: String(option), attrs: { value: String(option) } });
        if (String(option) === String(row.draftRaw)) {
          node.selected = true;
        }
        select.appendChild(node);
      });
      return select;
    }
    var input = element("input", {
      attrs: {
        id: id,
        type: row.control.kind === "number" ? "number" : "text",
        autocomplete: "off",
        spellcheck: "false",
        "aria-describedby": "field-" + row.slug + "-help"
          + (row.reason ? " field-" + row.slug + "-reason" : "")
      }
    });
    if (row.control.kind === "number") {
      if (row.control.min !== undefined) {
        input.setAttribute("min", String(row.control.min));
      }
      if (row.control.max !== undefined) {
        input.setAttribute("max", String(row.control.max));
      }
      if (row.control.step !== undefined) {
        input.setAttribute("step", String(row.control.step));
      }
    }
    if (row.control.secret) {
      input.placeholder = "reference name only";
    }
    input.value = row.draftRaw === undefined || row.draftRaw === null ? "" : String(row.draftRaw);
    return input;
  }

  function buildAdapterList(row) {
    var wrapper = element("div", {
      className: "adapter-list",
      attrs: { "data-adapter-list": row.path, role: "group",
               "aria-labelledby": "field-" + row.slug + "-label",
               "aria-describedby": "field-" + row.slug + "-help" }
    });
    var list = element("ol", { className: "adapter-rows" });
    row.adapterRows.forEach(function (entry) {
      list.appendChild(buildAdapterRow(row, entry));
    });
    wrapper.appendChild(list);
    var add = element("button", {
      className: "btn btn-quiet",
      text: "Add namespace",
      attrs: { type: "button", id: "field-" + row.slug + "-add", "data-adapter-row-add": row.path }
    });
    wrapper.appendChild(add);
    return wrapper;
  }

  function buildAdapterRow(row, entry) {
    var base = "field-" + row.slug + "-row-" + entry.index;
    var item = element("li", {
      className: "adapter-row",
      attrs: { "data-adapter-row": String(entry.index), "data-adapter-field": row.path }
    });
    var namespace = element("input", {
      attrs: { id: base + "-namespace", type: "text", autocomplete: "off", spellcheck: "false",
               "data-part": "namespace", "aria-label": "Namespace" }
    });
    namespace.value = entry.namespace;
    item.appendChild(labelled("Namespace", base + "-namespace", namespace));

    var select = element("select", {
      attrs: { id: base + "-artifact", "data-part": "artifact", "aria-label": "Adapter artifact" }
    });
    row.adapterOptions.forEach(function (option) {
      var node = element("option", { text: option.label || option.id, attrs: { value: option.id } });
      if (option.id === entry.artifact) {
        node.selected = true;
      }
      select.appendChild(node);
    });
    item.appendChild(labelled("Artifact", base + "-artifact", select));

    var weight = element("input", {
      attrs: { id: base + "-weight", type: "number", step: "0.01", autocomplete: "off",
               "data-part": "weight", "aria-label": "Weight" }
    });
    weight.value = entry.weight;
    item.appendChild(labelled("Weight", base + "-weight", weight));

    item.appendChild(element("button", {
      className: "btn btn-quiet",
      text: "Remove",
      attrs: { type: "button", "data-adapter-row-remove": String(entry.index),
               "aria-label": "Remove namespace row " + (entry.index + 1) }
    }));
    item.appendChild(element("p", {
      className: "field-error",
      attrs: { id: base + "-error", role: "alert", "data-row-error": String(entry.index) }
    }));
    return item;
  }

  function labelled(text, id, control) {
    var wrapper = element("div", { className: "control" });
    wrapper.appendChild(element("label", { text: text, attrs: { for: id } }));
    wrapper.appendChild(control);
    return wrapper;
  }

  function cssEscape(value) {
    if (global.CSS && typeof global.CSS.escape === "function") {
      return global.CSS.escape(value);
    }
    return String(value).replace(/["\\]/g, "\\$&");
  }

  function render() {
    var modelView = view(state.model);
    applyChrome(modelView);
    var signature = modelView.groups.map(function (group) {
      return group.rows.map(function (row) {
        return row.slug + ":" + row.adapterRows.length + ":" + row.control.kind;
      }).join(",");
    }).join("|");
    if (signature !== state.mounted) {
      state.mounted = signature;
      mountGroups(modelView);
    }
    modelView.groups.forEach(function (group) {
      group.rows.forEach(function (row) { updateRow(modelView, row); });
    });
    if (state.focusTarget) {
      var target = document.querySelector(state.focusTarget);
      state.focusTarget = "";
      if (target && typeof target.focus === "function") {
        target.focus();
      }
    }
    watchObserve();
  }

  function updateRow(modelView, row) {
    var item = document.querySelector('[data-field="' + cssEscape(row.path) + '"]');
    if (!item) {
      return;
    }
    item.setAttribute("data-dirty", row.dirty ? "true" : "false");
    var effective = item.querySelector("#field-" + row.slug + "-effective");
    if (effective) {
      effective.textContent = row.effectiveText;
    }
    var outcome = item.querySelector("#field-" + row.slug + "-outcome");
    if (outcome) {
      outcome.setAttribute("data-outcome", row.outcome);
      outcome.textContent = row.outcome
        ? "Outcome: " + row.outcome + (row.outcomeReason ? " — " + row.outcomeReason : "")
        : "";
    }
    var error = item.querySelector("#field-" + row.slug + "-error");
    if (error) {
      error.textContent = row.error || "";
    }
    row.adapterRows.forEach(function (entry) {
      var rowError = item.querySelector("#field-" + row.slug + "-row-" + entry.index + "-error");
      if (rowError) {
        rowError.textContent = entry.error || "";
      }
      ["namespace", "artifact", "weight"].forEach(function (part) {
        var control = item.querySelector("#field-" + row.slug + "-row-" + entry.index + "-" + part);
        if (!control) {
          return;
        }
        if (entry.error) {
          control.setAttribute("aria-invalid", "true");
        } else {
          control.removeAttribute("aria-invalid");
        }
      });
    });
    if (!row.readOnly) {
      var fieldControl = item.querySelector("#field-" + row.slug + ", #field-" + row.slug + "-add");
      if (fieldControl && !row.adapterRows.length) {
        if (row.error) {
          fieldControl.setAttribute("aria-invalid", "true");
        } else {
          fieldControl.removeAttribute("aria-invalid");
        }
      }
    }
    var serverNow = item.querySelector(".server-now");
    if (row.serverNow) {
      if (!serverNow) {
        serverNow = element("p", { className: "server-now" });
        item.appendChild(serverNow);
      }
      serverNow.textContent = "Server now: " + row.serverNow;
    } else if (serverNow) {
      serverNow.remove();
    }
  }

  /* One request helper for every call the panel makes. `options.signal` and
   * `options.limit` belong to the revision poll only: a bounded read returns raw
   * bytes, while a configuration response keeps its parsed-body shape. */
  function request(method, path, body, options) {
    var settings = options || {};
    var headers = { Authorization: "Bearer " + auth.token, "Cache-Control": "no-store" };
    var init = {
      method: method,
      headers: headers,
      credentials: "omit",
      cache: "no-store",
      redirect: "error",
      mode: "same-origin"
    };
    if (settings.signal) {
      init.signal = settings.signal;
    }
    if (method === "POST") {
      headers["Content-Type"] = "application/json";
      headers["X-DaFlash-Panel"] = "1";
      if (loaded.identity.ok) {
        headers["X-DaFlash-Panel-API"] = loaded.identity.apiHeader;
      }
      init.body = JSON.stringify(body);
    }
    return fetch(path, init).then(function (response) {
      return readResponse(response, settings).then(function (read) {
        return { status: response.status, body: read.body, bytes: read.bytes, overflow: read.overflow };
      }, function () {
        return { status: 0, body: null, bytes: null, overflow: false };
      });
    }, function () {
      return { status: 0, body: null, bytes: null, overflow: false };
    });
  }

  function readResponse(response, settings) {
    if (settings.limit) {
      return readBounded(response, settings.limit);
    }
    return response.text().then(function (text) {
      var parsed = null;
      if (text !== "") {
        try {
          parsed = JSON.parse(text);
        } catch (error) {
          parsed = null;
        }
      }
      return { body: parsed, bytes: null, overflow: false };
    });
  }

  function readBounded(response, limit) {
    var stream = response ? response.body : null;
    if (!stream || typeof stream.getReader !== "function") {
      return Promise.resolve({ body: null, bytes: null, overflow: false });
    }
    var reader = stream.getReader();
    var chunks = [];
    var total = 0;
    function next() {
      return reader.read().then(function (chunk) {
        if (!chunk || chunk.done) {
          var bytes = new Uint8Array(total);
          var offset = 0;
          chunks.forEach(function (part) {
            bytes.set(part, offset);
            offset += part.length;
          });
          return { body: null, bytes: bytes, overflow: false };
        }
        var part = chunk.value instanceof Uint8Array ? chunk.value : new Uint8Array(chunk.value || 0);
        total += part.length;
        if (total > limit) {
          if (typeof reader.cancel === "function") {
            try {
              reader.cancel();
            } catch (error) {
              /* the poll is already without authority */
            }
          }
          return { body: null, bytes: null, overflow: true };
        }
        chunks.push(part);
        return next();
      });
    }
    return next();
  }

  function refresh() {
    if (!auth.token) {
      state.model = Object.assign({}, state.model, {
        alert: { kind: "auth", code: "missing_token", text: "Enter the operator token first." }
      });
      state.focusTarget = "#panel-token";
      render();
      return Promise.resolve(false);
    }
    return request("GET", STATUS_PATH).then(function (result) {
      var applied = false;
      if (result.status === 200 && isRecord(result.body)) {
        var status;
        try {
          status = normaliseStatus(result.body);
        } catch (error) {
          state.model = Object.assign({}, state.model, {
            submitting: false,
            alert: { kind: "unknown", code: "malformed_status",
                     text: "The engine returned a status this page cannot render." }
          });
          render();
          return false;
        }
        var next = state.model.connected ? reconcile(state.model, status)
          : modelFromStatus(status, Object.assign({}, state.model, { hasToken: true }));
        next.hasToken = true;
        state.model = next;
        applied = true;
      } else {
        state.model = applyError(Object.assign({}, state.model, { submitting: false }),
                                 result.status, result.body);
        if (result.status === 401 || result.status === 403) {
          auth.token = "";
          state.model = Object.assign({}, state.model, {
            connected: false, hasToken: false, fields: [], fieldByPath: Object.create(null)
          });
          state.focusTarget = "#panel-token";
        }
      }
      render();
      if (state.model.conflict) {
        state.focusTarget = "#panel-refresh";
        render();
      }
      return applied;
    });
  }

  function save() {
    var decision = canSave(state.model);
    if (!decision.ok) {
      state.model = Object.assign({}, state.model, {
        alert: { kind: "validation", code: "not_submitted", text: decision.reason }
      });
      render();
      return Promise.resolve();
    }
    var built = buildEdits(state.model);
    if (built.invalid.length > 0) {
      state.model = Object.assign({}, state.model, {
        alert: { kind: "validation", code: "invalid_draft",
                 text: "Fix the invalid values before saving." }
      });
      focusInvalid(built.invalid[0].path);
      render();
      return Promise.resolve();
    }
    if (built.edits.length === 0) {
      state.model = Object.assign({}, state.model, {
        notice: built.unchanged > 0
          ? "No submitted change differs from the effective values; nothing was written."
          : "There are no changes to submit."
      });
      render();
      return Promise.resolve();
    }
    var baseRevision = state.model.revision;
    // `confirming` is set with the submission and released only by this save's
    // own status read, so an unrelated refresh cannot hand the tab to a reload.
    state.model = Object.assign({}, state.model,
                                { submitting: true, confirming: true, alert: null, notice: "" });
    render();
    return request("POST", APPLY_PATH, { base_revision: baseRevision, edits: built.edits })
      .then(function (result) {
        if (result.status === 200) {
          state.model = applyResponse(state.model, result.body, built.edits);
          render();
          if (state.model.reviewRequired) {
            return settleSave();
          }
          return refresh().then(settleConfirmation, function () {
            settleConfirmation(false);
          });
        }
        state.model = applyError(state.model, result.status, result.body);
        if (state.model.conflict) {
          state.focusTarget = "#panel-refresh";
        } else if (result.status === 422 && result.body && isRecord(result.body.error)
                   && typeof result.body.error.path === "string") {
          focusInvalid(result.body.error.path);
        }
        render();
        return settleSave();
      });
  }

  function settleConfirmation(applied) {
    // A failed confirmation blocks auto-reload for this document, not Save.
    // Latch it before settling the save, which renders and rechecks navigation.
    if (!applied) {
      reloadBlockedByConfirmation = true;
    }
    settleSave();
  }

  function settleSave() {
    state.model = Object.assign({}, state.model, { confirming: false });
    render();
  }

  function focusInvalid(path) {
    var slug = slugify(path);
    state.focusTarget = '#field-' + slug + ', #field-' + slug + '-row-0-namespace, '
      + '#field-' + slug + '-row-0-artifact, #field-' + slug + '-row-0-weight';
  }

  /* ------------------------------------------------ revision watch (PNL-02)
   *
   * The watch owns one timer slot and at most one pending GET. It never changes
   * a configuration revision, never acknowledges a save and never touches the
   * inference route: a valid answer is only a hint that the loaded document is
   * no longer the current one. Polling continues while the tab is dirty; only
   * navigation (PNL-03) needs a clean, idle, reconciled tab.
   */

  var watch = {
    timer: 0,
    pending: null,
    failed: false,
    hint: "",
    navigating: false,
    disarmed: false
  };

  function apiMetaContent() {
    var nodes = document.querySelectorAll('head meta[name="daflash-panel-api"]');
    return nodes.length === 1 ? nodes[0].getAttribute("content") : null;
  }

  function watchPrimitives() {
    return typeof global.setTimeout === "function"
      && typeof global.clearTimeout === "function"
      && typeof global.AbortController === "function";
  }

  function watchHidden() {
    return document.visibilityState === "hidden";
  }

  function watchClearTimer() {
    if (watch.timer !== 0) {
      global.clearTimeout(watch.timer);
      watch.timer = 0;
    }
  }

  function watchSchedule(delay) {
    watchClearTimer();
    watch.timer = global.setTimeout(watchStep, delay);
  }

  /* Drop the pending observation and every hint derived from it. The settled
   * flag is set synchronously, so a mock that ignores abort cannot revive a
   * response from a previous visibility or authentication epoch. */
  function watchInvalidate() {
    watchClearTimer();
    if (watch.pending) {
      var poll = watch.pending;
      watch.pending = null;
      poll.settled = true;
      poll.controller.abort();
    }
    watch.hint = "";
  }

  function watchPause() {
    watchInvalidate();
  }

  function watchDisarm() {
    watchInvalidate();
    watch.disarmed = true;
  }

  function watchRestart() {
    watch.disarmed = false;
    watchInvalidate();
    watch.failed = false;
    watchObserve();
  }

  function watchSync() {
    if (!loaded.identity.ok || !watchPrimitives() || watch.navigating || watch.disarmed) {
      return;
    }
    if (watchHidden() || !state.model.connected || !state.model.hasToken) {
      if (watch.pending || watch.timer !== 0) {
        watchPause();
      }
      return;
    }
    if (watch.pending || watch.timer !== 0) {
      return;
    }
    watchSchedule(watch.failed ? POLL_RETRY_MS : POLL_CADENCE_MS);
  }

  function watchStep() {
    watch.timer = 0;
    if (!loaded.identity.ok || !watchPrimitives() || watch.navigating || watch.disarmed
        || watchHidden() || !state.model.connected || !state.model.hasToken) {
      watchPause();
      return;
    }
    if (watch.pending) {
      watchObserve();
      return;
    }
    watchPoll();
  }

  function watchSettle(poll, ok) {
    poll.settled = true;
    watchClearTimer();
    if (watch.pending === poll) {
      watch.pending = null;
    }
    watch.failed = !ok;
  }

  function watchPoll() {
    var poll = { controller: new global.AbortController(), settled: false };
    watch.pending = poll;
    watch.timer = global.setTimeout(function () {
      watch.timer = 0;
      if (!poll.settled) {
        watchSettle(poll, false);
        poll.controller.abort();
        watchObserve();
      }
    }, POLL_DEADLINE_MS);
    request("GET", UI_REVISION_PATH, null,
            { signal: poll.controller.signal, limit: UI_REVISION_BYTES })
      .then(function (result) {
        if (poll.settled) {
          return;
        }
        var revision = result.status === 200 ? parseUiRevision(result.bytes) : { ok: false };
        if (!revision.ok || !loaded.identity.ok) {
          watchSettle(poll, false);
          watchObserve();
          return;
        }
        watchSettle(poll, true);
        watch.hint = revision.uiRevision === loaded.identity.documentHash ? "" : revision.uiRevision;
        watchObserve();
      });
  }

  function watchObserve() {
    applyWatchChrome();
    if (!reloadBlockedByConfirmation && watch.hint !== "" && !watch.navigating
        && !watch.disarmed && loaded.identity.ok && reloadEligibility(state.model, watchHidden()).ok) {
      watchNavigate();
      return;
    }
    watchSync();
  }

  /* The only navigation. The target is the fixed same-origin page, never a URL
   * or revision taken from a response. */
  function watchNavigate() {
    watchInvalidate();
    watch.navigating = true;
    applyWatchChrome();
    global.location.assign(PANEL_PAGE_PATH);
  }

  function applyWatchChrome() {
    var node = byId("panel-stale");
    if (!node) {
      return;
    }
    var text = watch.hint === "" ? ""
      : "A newer panel is available. Finish or discard the pending change, review or save confirmation to reload.";
    node.textContent = text;
    setHidden(node, text === "");
  }

  function bind() {
    byId("panel-token-form").addEventListener("submit", function (event) {
      event.preventDefault();
      var input = byId("panel-token");
      var token = input.value.trim();
      input.value = "";
      if (!/^[0-9a-f]{64}$/.test(token)) {
        state.model = Object.assign({}, state.model, {
          alert: { kind: "validation", code: "bad_token",
                   text: "The operator token must be 64 lowercase hexadecimal characters." }
        });
        state.focusTarget = "#panel-token";
        render();
        return;
      }
      auth.token = token;
      state.model = Object.assign({}, state.model, { hasToken: true, alert: null });
      watchRestart();
      refresh();
    });

    byId("panel-refresh").addEventListener("click", refresh);
    byId("panel-save").addEventListener("click", save);
    byId("panel-discard").addEventListener("click", function () {
      state.model = discardDrafts(state.model);
      // Rebuild editor values even when the field layout has not changed.
      state.mounted = null;
      render();
    });

    var content = byId("panel-groups-content");
    content.addEventListener("input", function (event) {
      onFieldInput(event);
    });
    content.addEventListener("change", function (event) {
      onFieldInput(event);
    });
    content.addEventListener("click", function (event) {
      var add = event.target.closest("[data-adapter-row-add]");
      if (add) {
        var field = state.model.fieldByPath[add.getAttribute("data-adapter-row-add")];
        if (!field) {
          return;
        }
        var control = controlFor(field, state.model.catalog);
        var draft = state.model.drafts[field.path];
        var rows = draft ? draft.rows.slice() : (control.rows || []).slice();
        rows.push({ namespace: "", artifact: control.options.length ? control.options[0].id : "", weight: 1 });
        state.model = setAdapterRows(state.model, field.path, rows);
        render();
        return;
      }
      var remove = event.target.closest("[data-adapter-row-remove]");
      if (!remove) {
        return;
      }
      var item = remove.closest("[data-field]");
      var path = item.getAttribute("data-field");
      var fieldEntry = state.model.fieldByPath[path];
      var listControl = controlFor(fieldEntry, state.model.catalog);
      var current = state.model.drafts[path];
      var listRows = current ? current.rows.slice() : (listControl.rows || []).slice();
      listRows.splice(Number(remove.getAttribute("data-adapter-row-remove")), 1);
      state.model = setAdapterRows(state.model, path, listRows);
      render();
    });

    document.addEventListener("visibilitychange", function () {
      if (watchHidden()) {
        watchPause();
      } else {
        watchRestart();
      }
    });
    if (typeof global.addEventListener === "function") {
      global.addEventListener("pagehide", watchDisarm);
    }
  }

  function onFieldInput(event) {
    var row = event.target.closest("[data-adapter-row]");
    if (row) {
      var item = row.closest("[data-field]");
      var path = item.getAttribute("data-field");
      var field = state.model.fieldByPath[path];
      var control = controlFor(field, state.model.catalog);
      var draft = state.model.drafts[path];
      var rows = (draft ? draft.rows : control.rows || []).map(function (entry) {
        return { namespace: entry.namespace, artifact: entry.artifact, weight: entry.weight };
      });
      var index = Number(row.getAttribute("data-adapter-row"));
      var part = event.target.getAttribute("data-part");
      var value = event.target.value;
      if (part === "namespace") {
        rows[index].namespace = value;
      } else if (part === "artifact") {
        rows[index].artifact = value;
      } else if (part === "weight") {
        rows[index].weight = value.trim() === "" ? null : Number(value);
      }
      state.model = setAdapterRows(state.model, path, rows);
      render();
      return;
    }
    var fieldRow = event.target.closest("[data-field]");
    if (!fieldRow) {
      return;
    }
    var fieldPath = fieldRow.getAttribute("data-field");
    var modelField = state.model.fieldByPath[fieldPath];
    if (!modelField) {
      return;
    }
    var fieldControl = controlFor(modelField, state.model.catalog);
    if (fieldControl.kind === "readonly" || fieldControl.kind === "adapter_list") {
      return;
    }
    var raw = fieldControl.kind === "checkbox" ? event.target.checked : event.target.value;
    state.model = setDraft(state.model, fieldPath, raw);
    render();
  }

  function boot() {
    bind();
    render();
    refresh();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
