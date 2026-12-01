import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import path from "node:path";
import { FakeDocument, dispatch } from "./fake-dom.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, "..", "index.html"), "utf8");
const VOID = new Set(["meta", "link", "input", "br", "hr", "img", "source"]);

function parseSkeleton() {
  const doc = new FakeDocument();
  const stack = [doc.body];
  const tokens = html.replace(/<!--[\s\S]*?-->/g, "").match(/<[^>]+>|[^<]+/g) || [];
  for (const token of tokens) {
    if (token.startsWith("</")) {
      if (stack.length > 1) {
        stack.pop();
      }
      continue;
    }
    if (token.startsWith("<!") || token.startsWith("<?")) {
      continue;
    }
    if (token.startsWith("<")) {
      const match = token.match(/^<([a-zA-Z0-9-]+)([\s\S]*?)(\/?)>$/);
      if (!match) {
        continue;
      }
      const node = doc.createElement(match[1]);
      const pattern = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:="([^"]*)")?/g;
      let found;
      while ((found = pattern.exec(match[2] || "")) !== null) {
        if (found[1]) {
          node.setAttribute(found[1], found[2] === undefined ? "" : found[2]);
        }
      }
      node.hidden = node.hasAttribute("hidden");
      node.disabled = node.hasAttribute("disabled");
      stack[stack.length - 1].appendChild(node);
      if (!VOID.has(match[1].toLowerCase()) && match[3] !== "/") {
        stack.push(node);
      }
      continue;
    }
    const text = token.trim();
    if (text) {
      const parent = stack[stack.length - 1];
      parent.text = parent.text ? parent.text + " " + text : text;
    }
  }
  return doc;
}

const TOKEN = "c".repeat(64);
const doc = parseSkeleton();
const requests = [];
let mode = "normal";
let revision = "rev-a";
let status = statusBody();

function statusBody(overrides = {}) {
  return Object.assign({
    revision,
    write_state: "ready",
    fields: [
      { path: "server.host", type: "string", effective: "127.0.0.1",
        mutable: true, activation: "next_request" },
      { path: "server.port", type: "int", effective: 8123, mutable: true,
        activation: "next_controller_admission", constraints: { min: 1, max: 65535 } },
      { path: "auth.token_ref", type: "string", effective: null, secret: true,
        mutable: true, activation: "next_request" },
      { path: "engine.startup_only", type: "string", effective: "fixed", mutable: false,
        activation: "startup", reason: "startup-only setting" },
      { path: "profiles.adapters", type: "adapter_list", mutable: true,
        activation: "next_request",
        effective: [{ namespace: "swift", artifact: "swift-r16", weight: 0.5 }],
        constraints: { artifact_choices: ["swift-r16", "uncen-r8"] } }
    ]
  }, overrides);
}

function respond(request) {
  if (request.method === "GET") {
    if (statusMode === "auth") {
      return { status: 401, body: { error: { code: "unauthorized", message: "token expired" } } };
    }
    return { status: 200, body: status };
  }
  if (mode === "incompatible") {
    return { status: 409, body: { error: { code: "panel_api_incompatible",
                                           message: "the engine accepts panel API 1.1" } } };
  }
  if (mode === "conflict") {
    return { status: 409, body: { error: { code: "revision_conflict", message: "stale revision" },
                                  last_confirmed_revision: "rev-a" } };
  }
  if (mode === "validation") {
    return { status: 422, body: { error: { code: "validation_failed", message: "port out of range",
                                           path: "server.port" },
                                  last_confirmed_revision: "rev-a" } };
  }
  if (mode === "network") {
    throw new Error("connection reset");
  }
  if (mode === "lost-body") {
    return { status: 200, lostBody: true };
  }
  if (mode === "bad-receipt") {
    return { status: 200, body: { revision: "" } };
  }
  if (mode === "unchanged") {
    const edit = request.body.edits[0];
    status = statusBody({ revision: "rev-u" });
    status.fields.find((entry) => entry.path === edit.path).effective = edit.value;
    return { status: 200, body: { revision: "rev-u",
                                  outcomes: [{ path: edit.path, outcome: "unchanged" }] } };
  }
  const path = request.body.edits[0].path;
  const body = {
    revision: "rev-b",
    outcomes: request.body.edits.map((edit) => ({
      path: edit.path,
      outcome: path === "profiles.adapters" ? "applied" : "skipped",
      reason: path === "profiles.adapters" ? "" : "startup boundary"
    }))
  };
  if (mode === "mixed") {
    body.revision = "rev-m";
    body.outcomes = request.body.edits.map((edit) => ({
      path: edit.path,
      outcome: edit.path === "server.port" ? "skipped" : "applied",
      reason: edit.path === "server.port" ? "deferred at the scheduler boundary" : ""
    }));
  }
  if (mode === "partial") {
    body.revision = "rev-partial";
    body.outcomes = [];
  }
  status = statusBody({ revision: body.revision });
  (body.outcomes || []).forEach((outcome) => {
    if (outcome.outcome !== "applied") {
      return;
    }
    const edit = request.body.edits.find((entry) => entry.path === outcome.path);
    const field = status.fields.find((entry) => entry.path === outcome.path);
    if (edit && field) {
      field.effective = edit.value;
    }
  });
  return { status: 200, body };
}

globalThis.document = doc;

const DOC = "b".repeat(64);
const NEXT = "c".repeat(64);
const navigation = [];

globalThis.location = {
  origin: "http://127.0.0.1:8123",
  pathname: "/panel/ui/" + DOC + ".html",
  search: "",
  assign(target) {
    navigation.push(target);
  }
};

// Give the split skeleton a versioned document identity. Use a fixture API
// version other than the packaged 1.0 to catch a hardcoded request header.
const DOCUMENT_API = "1.7";
function versionDocument(target) {
  const meta = target.createElement("meta");
  meta.setAttribute("name", "daflash-panel-api");
  meta.setAttribute("content", DOCUMENT_API);
  target.querySelector("head").appendChild(meta);
  return meta;
}
const apiMeta = versionDocument(doc);

// Deterministic clock: panel.js reads globalThis.setTimeout at call time, so a
// fixture advances time explicitly and nothing waits on a real timer.
const realSetTimeout = globalThis.setTimeout;
function fakeClock() {
  const time = { at: 0, next: 1, timers: new Map() };
  return Object.assign(time, {
    setTimeout(callback, delay) {
      const id = time.next;
      time.next += 1;
      time.timers.set(id, { callback, at: time.at + Math.max(0, Number(delay) || 0) });
      return id;
    },
    clearTimeout(id) {
      time.timers.delete(id);
    }
  });
}
const clock = fakeClock();
globalThis.setTimeout = clock.setTimeout;
globalThis.clearTimeout = clock.clearTimeout;

const pageHandlers = Object.create(null);
globalThis.addEventListener = (type, handler) => {
  (pageHandlers[type] || (pageHandlers[type] = [])).push(handler);
};

function dispatchPage(type) {
  (pageHandlers[type] || []).slice().forEach((handler) => handler({ type }));
}

let statusMode = "ok";
let statusHeld = false;
let statusRelease = null;
const polls = [];
const ui = { revision: DOC, shape: "ok", hold: false };

function releaseUi(uiFixture = ui) {
  const release = uiFixture.release;
  uiFixture.release = null;
  return release?.();
}

function revisionBody(ui) {
  if (ui.shape === "malformed") {
    return new TextEncoder().encode("{\"ui_revision\":");
  }
  if (ui.shape === "utf8") {
    return new Uint8Array([0x7b, 0xff, 0x7d]);
  }
  if (ui.shape === "fields") {
    return new TextEncoder().encode(JSON.stringify({ ui_revision: ui.revision, extra: true }));
  }
  if (ui.shape === "duplicate") {
    return new TextEncoder().encode("{\"ui_revision\":\"" + ui.revision
      + "\",\"ui_revision\":\"" + ui.revision + "\"}");
  }
  if (ui.shape === "oversized") {
    return new TextEncoder().encode(JSON.stringify({ ui_revision: "a".repeat(400) }));
  }
  return new TextEncoder().encode(JSON.stringify({ ui_revision: ui.revision }));
}

function revisionResponse(ui) {
  if (ui.shape === "streamless") {
    return { status: 200 };
  }
  const bytes = revisionBody(ui);
  const chunk = ui.shape === "oversized" ? 64 : bytes.length;
  let offset = 0;
  const reader = {
    read() {
      if (ui.hold) {
        return new Promise((resolve) => {
          ui.release = () => {
            ui.hold = false;
            const chunk = offset >= bytes.length
              ? { done: true }
              : { done: false, value: bytes.slice(offset) };
            offset = bytes.length;
            resolve(chunk);
            return chunk.value;
          };
        });
      }
      if (offset >= bytes.length) {
        return Promise.resolve({ done: true });
      }
      const end = Math.min(bytes.length, offset + chunk);
      const value = bytes.slice(offset, end);
      offset = end;
      return Promise.resolve({ done: false, value });
    },
    cancel() {
      return Promise.resolve();
    }
  };
  return {
    status: ui.shape === "status" ? 503 : 200,
    body: { getReader: () => reader }
  };
}

function reply(response) {
  return {
    status: response.status,
    text: async () => {
      if (response.lostBody) {
        throw new Error("body reset after headers");
      }
      return JSON.stringify(response.body);
    }
  };
}

function requestRecord(requestPath, options) {
  return {
    path: requestPath,
    method: options.method,
    headers: Object.assign({}, options.headers),
    body: options.body ? JSON.parse(options.body) : null,
    credentials: options.credentials,
    cache: options.cache,
    redirect: options.redirect,
    signal: options.signal || null
  };
}

globalThis.fetch = async (requestPath, options) => {
  const request = requestRecord(requestPath, options);
  requests.push(request);
  if (requestPath === "/panel/api/ui-revision") {
    polls.push(request);
    return revisionResponse(ui);
  }
  if (request.method === "GET" && statusMode === "hold" && !statusHeld) {
    statusHeld = true;
    const held = respond(request);
    return new Promise((resolve) => {
      statusRelease = () => resolve(reply(held));
    });
  }
  return reply(respond(request));
};

await import("../panel.js");

async function flush() {
  await new Promise((resolve) => realSetTimeout(resolve, 0));
  await new Promise((resolve) => realSetTimeout(resolve, 0));
  await new Promise((resolve) => realSetTimeout(resolve, 0));
}

async function advance(ms, time = clock) {
  const target = time.at + ms;
  for (let guard = 0; guard < 64; guard += 1) {
    let pick = null;
    for (const [id, timer] of time.timers) {
      if (timer.at <= target && (pick === null || timer.at < pick.timer.at
          || (timer.at === pick.timer.at && id < pick.id))) {
        pick = { id, timer };
      }
    }
    if (pick === null) {
      break;
    }
    time.timers.delete(pick.id);
    time.at = pick.timer.at;
    pick.timer.callback();
    await flush();
  }
  time.at = target;
  await flush();
}

async function fireNext(time = clock) {
  let at = null;
  for (const timer of time.timers.values()) {
    if (at === null || timer.at < at) {
      at = timer.at;
    }
  }
  assert.notEqual(at, null, "the watch armed a timer");
  await advance(at - time.at, time);
}

function connect(token = TOKEN, target = doc) {
  target.getElementById("panel-token").value = token;
  dispatch(target.getElementById("panel-token-form"), "submit");
}

function type(id, value, target = doc) {
  const node = target.getElementById(id);
  assert.ok(node, "control " + id + " exists");
  node.value = value;
  dispatch(node, "input");
}

function posts() {
  return requests.filter((request) => request.method === "POST");
}

test("panel DOM flow", async (t) => {
  await t.test("starts disconnected and refuses a malformed token locally", async () => {
    await flush();
    assert.equal(requests.length, 0);
    assert.match(doc.getElementById("panel-alert").textContent, /Enter the operator token first/);
    doc.getElementById("panel-token").value = "short";
    dispatch(doc.getElementById("panel-token-form"), "submit");
    await flush();
    assert.equal(requests.length, 0);
    assert.match(doc.getElementById("panel-alert").textContent, /64 lowercase hexadecimal/);
  });

  await t.test("renders the complete schema honestly", async () => {
    connect();
    await flush();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].path, "/panel/api/status");
    assert.equal(requests[0].headers.Authorization, "Bearer " + TOKEN);
    assert.equal(requests[0].credentials, "omit");
    assert.equal(requests[0].cache, "no-store");
    assert.equal(requests[0].redirect, "error");

    assert.equal(doc.getElementById("panel").getAttribute("data-revision"), "rev-a");
    assert.equal(doc.getElementById("panel").getAttribute("data-write-state"), "ready");
    assert.equal(doc.getElementById("panel-write-state").getAttribute("data-state"), "ready");
    assert.equal(doc.getElementById("panel-connection").getAttribute("data-connected"), "true");
    assert.equal(doc.getElementById("panel-token").value, "");
    assert.doesNotMatch(doc.body.textContent, new RegExp(TOKEN));

    const rows = doc.querySelectorAll("[data-field]");
    assert.equal(rows.length, 5);
    assert.equal(doc.querySelectorAll("section[data-group]").length, 4);

    const host = doc.querySelector('[data-field="server.host"]');
    assert.ok(host);
    assert.equal(host.querySelector("#field-server-host").value, "127.0.0.1");
    assert.equal(host.querySelector("label").getAttribute("for"), "field-server-host");
    assert.match(host.textContent, /Activation boundary: next_request/);

    const readonly = doc.querySelector('[data-field="engine.startup_only"]');
    assert.equal(readonly.querySelector("#field-engine-startup-only").tagName, "OUTPUT");
    assert.match(readonly.textContent, /startup-only setting/);
    assert.equal(readonly.getAttribute("data-mutable"), "false");

    const secret = doc.querySelector('[data-field="auth.token_ref"]');
    assert.equal(secret.getAttribute("data-secret"), "true");
    assert.match(secret.querySelector("#field-auth-token-ref-effective").textContent,
                 /configured — value not shown/);
    assert.equal(secret.querySelector("#field-auth-token-ref").tagName, "OUTPUT");
    assert.match(secret.querySelector("#field-auth-token-ref").textContent, /read-only/);

    const adapters = doc.querySelector('[data-field="profiles.adapters"]');
    assert.equal(adapters.getAttribute("data-type"), "adapter_list");
    assert.equal(adapters.querySelectorAll("[data-adapter-row]").length, 1);
    assert.equal(adapters.querySelector("#field-profiles-adapters-row-0-namespace").value, "swift");
    assert.equal(adapters.querySelector("#field-profiles-adapters-row-0-artifact").value, "swift-r16");
    assert.equal(adapters.querySelector("#field-profiles-adapters-row-0-artifact")
      .querySelectorAll("option").length, 2);
    assert.ok(adapters.querySelector("#field-profiles-adapters-add"));

    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.equal(doc.getElementById("panel-save").getAttribute("aria-disabled"), "true");
    assert.equal(doc.getElementById("panel-dirty").textContent, "0");
    assert.ok(doc.getElementById("panel-alert").hidden);
  });

  await t.test("submits one patch with the base revision and renders the skipped outcome", async () => {
    type("field-server-host", "0.0.0.0");
    assert.equal(doc.getElementById("panel-dirty").textContent, "1");
    assert.equal(doc.getElementById("panel-save").disabled, false);
    assert.equal(doc.querySelector('[data-field="server.host"]').getAttribute("data-dirty"), "true");

    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    const sent = posts()[before];
    assert.ok(sent);
    assert.equal(sent.headers["X-DaFlash-Panel"], "1");
    assert.equal(sent.headers["Content-Type"], "application/json");
    assert.deepEqual(sent.body, {
      base_revision: "rev-a",
      edits: [{ path: "server.host", value: "0.0.0.0" }]
    });

    const outcome = doc.querySelector("#field-server-host-outcome");
    assert.equal(outcome.getAttribute("data-outcome"), "skipped");
    assert.match(outcome.textContent, /startup boundary/);
    assert.equal(doc.querySelector("#field-server-host").value, "0.0.0.0");
    assert.match(doc.querySelector('[data-field="server.host"]').textContent,
                 /Server now: 127\.0\.0\.1/);
    assert.equal(doc.getElementById("panel-revision").textContent, "rev-b");
    assert.match(doc.getElementById("panel-notice").textContent, /1 skipped/);
  });

  await t.test("one submission can show applied and skipped together", async () => {
    dispatch(doc.getElementById("panel-discard"), "click");
    mode = "mixed";
    type("field-server-host", "10.1.2.3");
    type("field-server-port", "9100");
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(doc.querySelector("#field-server-host-outcome").getAttribute("data-outcome"),
                 "applied");
    assert.equal(doc.querySelector("#field-server-port-outcome").getAttribute("data-outcome"),
                 "skipped");
    assert.match(doc.querySelector("#field-server-port-outcome").textContent,
                 /deferred at the scheduler boundary/);
    assert.equal(doc.getElementById("panel-dirty").textContent, "1");
    assert.equal(doc.querySelector("#field-server-port").value, "9100");
    assert.match(doc.getElementById("panel-notice").textContent, /1 applied, 1 skipped/);
    mode = "normal";
    dispatch(doc.getElementById("panel-discard"), "click");
  });

  await t.test("a conflict keeps drafts, blocks saving and requires refresh", async () => {
    mode = "conflict";
    type("field-server-host", "0.0.0.1");
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(posts().length, before + 1);

    const banner = doc.getElementById("panel-conflict");
    assert.equal(banner.hidden, false);
    assert.equal(banner.getAttribute("data-code"), "revision_conflict");
    assert.equal(banner.getAttribute("data-last-confirmed-revision"), "rev-a");
    assert.match(banner.textContent, /Drafts are kept/);
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.equal(doc.querySelector("#field-server-host").value, "0.0.0.1");

    mode = "normal";
    status = statusBody({ revision: "rev-c" });
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-conflict").hidden, true);
    assert.equal(doc.getElementById("panel-revision").textContent, "rev-c");
    assert.equal(doc.querySelector("#field-server-host").value, "0.0.0.1");
    assert.match(doc.querySelector('[data-field="server.host"]').textContent, /Server now: 127\.0\.0\.1/);
  });

  await t.test("validation errors mark only the reported path and keep the draft", async () => {
    mode = "validation";
    type("field-server-port", "9000");
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.match(doc.querySelector("#field-server-port-error").textContent, /port out of range/);
    assert.equal(doc.querySelector("#field-server-port").getAttribute("aria-invalid"), "true");
    assert.equal(doc.getElementById("panel-alert").getAttribute("data-last-confirmed-revision"),
                 "rev-a");
    assert.match(doc.getElementById("panel-alert").textContent, /Last confirmed revision: rev-a/);
    assert.equal(doc.querySelector("#field-server-port").value, "9000");
    assert.equal(doc.querySelector("#field-server-host").getAttribute("aria-invalid"), null);
    assert.equal(doc.getElementById("panel-save").disabled, false);
    mode = "normal";
  });

  await t.test("adapter rows submit the whole typed list", async () => {
    dispatch(doc.getElementById("panel-discard"), "click");
    assert.equal(doc.getElementById("panel-dirty").textContent, "0");
    dispatch(doc.getElementById("field-profiles-adapters-add"), "click");
    type("field-profiles-adapters-row-1-namespace", "uncen");
    type("field-profiles-adapters-row-1-weight", "0.25");
    type("field-profiles-adapters-row-1-namespace", "uncen");
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    const sent = posts()[before];
    assert.deepEqual(sent.body.edits, [{
      path: "profiles.adapters",
      value: [
        { namespace: "swift", artifact: "swift-r16", weight: 0.5 },
        { namespace: "uncen", artifact: "swift-r16", weight: 0.25 }
      ]
    }]);
    assert.equal(doc.querySelector("#field-profiles-adapters-outcome").getAttribute("data-outcome"),
                 "applied");
  });

  await t.test("duplicate namespaces are rejected before any request", async () => {
    dispatch(doc.getElementById("field-profiles-adapters-add"), "click");
    type("field-profiles-adapters-row-2-namespace", "swift");
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.match(doc.querySelector("#field-profiles-adapters-row-2-error").textContent,
                 /Duplicate namespace/);
    assert.equal(posts().length, before);
    dispatch(doc.getElementById("field-profiles-adapters-row-2-error").closest("[data-field]")
      .querySelector('[data-adapter-row-remove="2"]'), "click");
    assert.equal(doc.querySelector('[data-field="profiles.adapters"]')
      .querySelectorAll("[data-adapter-row]").length, 2);
  });

  await t.test("a body lost after headers clears submitting and requires review", async () => {
    mode = "lost-body";
    type("field-server-host", "10.9.9.9");
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(posts().length, before + 1);
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.match(doc.getElementById("panel-alert").textContent, /response was lost/);
    assert.equal(doc.querySelector("#field-server-host").value, "10.9.9.9");
    mode = "normal";
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
  });

  await t.test("a malformed 200 receipt is not treated as success", async () => {
    mode = "bad-receipt";
    type("field-server-host", "10.9.9.8");
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-alert").getAttribute("data-code"),
                 "malformed_receipt");
    assert.match(doc.getElementById("panel-alert").textContent, /receipt could not be read/);
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.equal(doc.querySelector("#field-server-host").value, "10.9.9.8");
    mode = "normal";
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
  });

  await t.test("a lost response is never retried and requires review", async () => {
    mode = "network";
    type("field-server-host", "0.0.0.5");
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(posts().length, before + 1);
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.match(doc.getElementById("panel-alert").textContent, /response was lost/);
    assert.equal(doc.querySelector("#field-server-host").value, "0.0.0.5");

    mode = "normal";
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-save").disabled, false);
  });

  await t.test("read_only blocks saving and shows the state", async () => {
    status = statusBody({ revision: "rev-d", write_state: "read_only" });
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-write-state").getAttribute("data-state"), "read_only");
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.match(doc.getElementById("panel-actions-note").textContent, /write state read_only/);
    const before = posts().length;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(posts().length, before);
    status = statusBody({ revision: "rev-e" });
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
  });

  await t.test("an outcome the engine did not report is shown as unknown", async () => {
    mode = "partial";
    type("field-server-host", "0.0.0.9");
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    const outcome = doc.querySelector("#field-server-host-outcome");
    assert.equal(outcome.getAttribute("data-outcome"), "unknown");
    assert.match(outcome.textContent, /did not report/);
    assert.equal(doc.querySelector("#field-server-host").value, "0.0.0.9");
    mode = "normal";
  });
});

test("version-aware refresh", async (t) => {
  const core = globalThis.DaFlashPanelCore;
  const postsBefore = posts().length;

  async function cleanTab() {
    mode = "normal";
    statusMode = "ok";
    statusHeld = false;
    ui.shape = "ok";
    ui.hold = false;
    ui.revision = DOC;
    status = statusBody({ revision: "rev-w" });
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    dispatch(doc.getElementById("panel-discard"), "click");
    await flush();
  }

  function stale() {
    return doc.getElementById("panel-stale");
  }

  await t.test("the document identity is exact and comes from one head meta", () => {
    const hash = "a".repeat(64);
    const good = core.documentIdentity({ pathname: "/panel/ui/" + hash + ".html", search: "" }, "1.0");
    assert.equal(good.ok, true);
    assert.equal(good.documentHash, hash);
    assert.equal(good.apiHeader, "1.0");
    assert.equal(core.documentIdentity(
      { pathname: "/panel/ui/" + hash + ".html", search: "" }, "65535.65535").apiHeader, "65535.65535");
    for (const [pathname, meta, search] of [
      ["/panel/", "1.0", ""],
      ["/panel/ui/" + hash + ".htm", "1.0", ""],
      ["/panel/ui/" + hash.toUpperCase() + ".html", "1.0", ""],
      ["/panel/ui/" + hash + ".html", "1.0", "?token=x"],
      ["/panel/ui/" + hash + ".html", null, ""],
      ["/panel/ui/" + hash + ".html", "", ""],
      ["/panel/ui/" + hash + ".html", "0.0", ""],
      ["/panel/ui/" + hash + ".html", "01.0", ""],
      ["/panel/ui/" + hash + ".html", "1.01", ""],
      ["/panel/ui/" + hash + ".html", "1", ""],
      ["/panel/ui/" + hash + ".html", "1.0.0", ""],
      ["/panel/ui/" + hash + ".html", " 1.0", ""],
      ["/panel/ui/" + hash + ".html", "65536.0", ""]
    ]) {
      const result = core.documentIdentity({ pathname, search }, meta);
      assert.equal(result.ok, false, pathname + " / " + String(meta));
      assert.equal(result.apiHeader, undefined);
      assert.equal(result.documentHash, undefined);
    }
    assert.equal(core.documentIdentity(null, "1.0").ok, false);
  });

  await t.test("the revision body is bounded, strict and single-membered", () => {
    const encoder = new TextEncoder();
    const hash = "d".repeat(64);
    const good = core.parseUiRevision(encoder.encode(JSON.stringify({ ui_revision: hash })));
    assert.equal(good.ok, true);
    assert.equal(good.uiRevision, hash);
    for (const bytes of [
      new Uint8Array(0),
      encoder.encode(JSON.stringify({ ui_revision: hash, extra: 1 })),
      encoder.encode(JSON.stringify({})),
      encoder.encode(JSON.stringify({ ui_revision: hash.toUpperCase() })),
      encoder.encode(JSON.stringify({ ui_revision: hash.slice(1) })),
      encoder.encode(JSON.stringify({ ui_revision: hash + "0" })),
      encoder.encode(JSON.stringify([hash])),
      encoder.encode("not json"),
      encoder.encode("{\"ui_revision\":\"" + hash + "\",\"ui_revision\":\"" + hash + "\"}"),
      encoder.encode("{\"ui_revision\":\"" + hash + "\",\"\\u0075i_revision\":\"" + hash + "\"}"),
      new Uint8Array([0x7b, 0xff, 0x7d]),
      encoder.encode(JSON.stringify({ ui_revision: "a".repeat(400) })),
      new Uint8Array(257)
    ]) {
      assert.equal(core.parseUiRevision(bytes).ok, false);
    }
    assert.equal(core.parseUiRevision("{\"ui_revision\":\"" + hash + "\"}").ok, false);
  });

  await t.test("an unauthorised status read stops the poll until a new token", async () => {
    assert.equal(polls.length, 0, "no poll before a token and an advanced clock");
    await cleanTab();
    statusMode = "auth";
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-connection").getAttribute("data-connected"), "false");
    const armed = polls.length;
    await advance(60000);
    assert.equal(polls.length, armed, "a disconnected tab does not poll");
    assert.deepEqual(navigation, []);

    statusMode = "ok";
    connect();
    await flush();
    assert.equal(doc.getElementById("panel-connection").getAttribute("data-connected"), "true");
    assert.equal(polls.length, armed, "a reconnect waits for the cadence");
    await fireNext();
    assert.equal(polls.length, armed + 1, "a fresh read after reconnect");
  });

  await t.test("a hidden tab does not poll and a same-hash answer never navigates", async () => {
    doc.visibilityState = "hidden";
    dispatch(doc, "visibilitychange");
    const armed = polls.length;
    await advance(60000);
    assert.equal(polls.length, armed, "a hidden tab does not poll");

    doc.visibilityState = "visible";
    dispatch(doc, "visibilitychange");
    await fireNext();
    assert.equal(polls.length, armed + 1);
    const poll = polls[polls.length - 1];
    assert.equal(poll.path, "/panel/api/ui-revision");
    assert.equal(poll.method, "GET");
    assert.equal(poll.headers.Authorization, "Bearer " + TOKEN);
    assert.equal(poll.headers["X-DaFlash-Panel"], undefined);
    assert.equal(poll.cache, "no-store");
    assert.equal(poll.redirect, "error");
    assert.equal(poll.credentials, "omit");
    assert.equal(poll.body, null);
    assert.ok(poll.signal, "the poll carries an abort signal");
    assert.equal(ui.revision, DOC);
    assert.deepEqual(navigation, []);
    assert.equal(stale().hidden, true);
  });

  await t.test("a poll without a response is abandoned and retried after ten seconds", async () => {
    ui.revision = NEXT;
    ui.hold = true;
    await fireNext();
    const dispatched = polls.length;
    await fireNext();
    assert.equal(polls.length, dispatched, "the deadline abandons, it does not retry");
    assert.deepEqual(navigation, []);
    assert.equal(stale().hidden, true);

    releaseUi();
    await flush();
    assert.equal(stale().hidden, true, "a late answer is not a hint");
    assert.deepEqual(navigation, []);

    ui.revision = DOC;
    await fireNext();
    assert.equal(polls.length, dispatched + 1, "the failure cadence still fires");
  });

  await t.test("malformed, oversized, streamless and repeated bodies carry no authority", async () => {
    for (const shape of ["malformed", "utf8", "fields", "duplicate", "oversized", "streamless", "status"]) {
      ui.shape = shape;
      ui.revision = NEXT;
      await fireNext();
      assert.deepEqual(navigation, [], shape);
      assert.equal(stale().hidden, true, shape + " is not a hint");
      ui.shape = "ok";
      ui.revision = DOC;
      await fireNext();
      assert.deepEqual(navigation, [], shape + " retry");
    }
  });

  await t.test("a response held across a hide is discarded", async () => {
    ui.revision = NEXT;
    ui.hold = true;
    await fireNext();
    const dispatched = polls.length;
    doc.visibilityState = "hidden";
    dispatch(doc, "visibilitychange");
    releaseUi();
    await flush();
    assert.equal(polls.length, dispatched, "the hidden tab does not poll again");
    assert.equal(stale().hidden, true, "the aborted answer is discarded");
    assert.deepEqual(navigation, []);

    doc.visibilityState = "visible";
    dispatch(doc, "visibilitychange");
    ui.hold = false;
    ui.revision = DOC;
    await fireNext();
    assert.equal(polls.length, dispatched + 1, "a fresh read, not the old response");
    assert.equal(stale().hidden, true);
  });

  await t.test("an incompatible mutation is its own rejection and is never retried", async () => {
    await cleanTab();
    const before = posts().length;
    mode = "incompatible";
    type("field-server-host", "10.6.6.6");
    apiMeta.setAttribute("content", "1.8");
    try {
      dispatch(doc.getElementById("panel-save"), "click");
      await flush();
    } finally {
      apiMeta.setAttribute("content", DOCUMENT_API);
    }
    assert.equal(posts().length, before + 1, "one attempt, no retry");
    const submission = posts()[before];
    assert.equal(submission.headers["X-DaFlash-Panel-API"], DOCUMENT_API,
                 "apply uses the version captured at document load");
    assert.equal(submission.headers["X-DaFlash-Panel"], "1");
    assert.equal(submission.body.base_revision, "rev-w", "the config revision is independent");
    const alert = doc.getElementById("panel-alert");
    assert.equal(alert.getAttribute("data-code"), "panel_api_incompatible");
    assert.match(alert.textContent, /panel API/);
    assert.equal(doc.getElementById("panel-conflict").hidden, true, "not a revision conflict");
    assert.equal(doc.querySelector("#field-server-host").value, "10.6.6.6", "the draft stays");
    assert.equal(doc.getElementById("panel-save").disabled, true);
    assert.match(doc.getElementById("panel-actions-note").textContent, /reload/);

    mode = "normal";
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.equal(doc.getElementById("panel-save").disabled, false,
                 "an explicit refresh releases the reload block");
    assert.equal(doc.getElementById("panel-alert").hidden, true);
  });

  await t.test("page departure disarms the watch and a visible page restarts it", async () => {
    await cleanTab();
    const armed = polls.length;
    dispatchPage("pagehide");
    await advance(60000);
    assert.equal(polls.length, armed, "no poll after departure");
    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    await advance(60000);
    assert.equal(polls.length, armed, "a late render does not restart the watch");

    doc.visibilityState = "visible";
    dispatch(doc, "visibilitychange");
    await fireNext();
    assert.equal(polls.length, armed + 1, "a visible page reads again");
  });

  await t.test("a pending save owns the tab through its confirmation and reloads once", async () => {
    await cleanTab();
    const before = posts().length;
    type("field-server-host", "10.4.4.4");
    ui.revision = NEXT;
    ui.hold = false;
    await fireNext();
    assert.equal(stale().hidden, false, "the hint is announced");
    assert.deepEqual(navigation, [], "a draft blocks the reload");
    assert.equal(posts().length, before, "a hint is not a mutation");

    mode = "unchanged";
    statusMode = "hold";
    statusHeld = false;
    dispatch(doc.getElementById("panel-save"), "click");
    await flush();
    assert.equal(posts().length, before + 1, "one submission");
    assert.equal(doc.getElementById("panel-dirty").textContent, "0", "the receipt cleared the draft");
    assert.equal(doc.getElementById("panel-save").disabled, true, "the confirmation owns the tab");
    assert.equal(stale().hidden, false, "the hint survives the save");
    assert.deepEqual(navigation, [], "no reload before the confirmation lands");
    assert.equal(typeof statusRelease, "function", "the confirmation read is held");

    dispatch(doc.getElementById("panel-refresh"), "click");
    await flush();
    assert.deepEqual(navigation, [], "an unrelated status read does not release the save");
    assert.equal(doc.getElementById("panel-save").disabled, true, "the save still owns the tab");
    assert.equal(posts().length, before + 1, "no second submission");
    assert.equal(typeof statusRelease, "function", "the confirmation is still pending");

    statusRelease();
    statusRelease = null;
    await flush();
    assert.deepEqual(navigation, ["/panel/"], "one fixed same-origin reload");

    const settled = polls.length;
    await advance(60000);
    assert.equal(polls.length, settled, "nothing polls after the decision to leave");
    assert.deepEqual(navigation, ["/panel/"]);
    assert.equal(posts().length, before + 1);
    assert.equal(posts().length, postsBefore + 2, "the watch issued no POST");
    statusMode = "ok";
    mode = "normal";
  });
});

test("C-C read/auth-epoch watch", async () => {
  // A new classic-script realm keeps this navigation terminal without changing
  // the existing watch tests' page. The fakes provide I/O, not auth decisions.
  const tab = parseSkeleton();
  versionDocument(tab);
  const time = fakeClock();
  const seen = [];
  const departures = [];
  const tokenB = "d".repeat(64);
  const hashA = NEXT;
  const hashB = "e".repeat(64);
  const uiFixture = { revision: hashA, shape: "ok", hold: true };
  let confirmed = statusBody({ revision: "auth-a" });
  runInNewContext(readFileSync(path.join(here, "..", "panel.js"), "utf8"), {
    document: tab,
    AbortController, TextDecoder,
    setTimeout: time.setTimeout, clearTimeout: time.clearTimeout,
    location: { ...globalThis.location, assign(target) { departures.push(target); } },
    async fetch(requestPath, options) {
      seen.push(requestRecord(requestPath, options));
      return requestPath === "/panel/api/ui-revision" ? revisionResponse(uiFixture)
        : reply({ status: 200, body: confirmed });
    }
  }, { filename: "web/panel/panel.js" });

  const byId = (id) => tab.getElementById(id);
  const statusPath = "/panel/api/status";
  const pollPath = "/panel/api/ui-revision";
  const reads = () => seen.map((request) =>
    [request.method, request.path, request.headers.Authorization]);
  const connected = () => byId("panel-connection").getAttribute("data-connected");
  const revision = () => byId("panel-revision").textContent;
  const dirty = () => byId("panel-dirty").textContent;
  const draft = () => byId("field-server-host").value;
  const stale = byId("panel-stale");
  const aStatus = ["GET", statusPath, "Bearer " + TOKEN];
  const aPoll = ["GET", pollPath, "Bearer " + TOKEN];
  const bStatus = ["GET", statusPath, "Bearer " + tokenB];
  const bPoll = ["GET", pollPath, "Bearer " + tokenB];

  connect(TOKEN, tab);
  await flush();
  assert.deepEqual(reads(), [aStatus]);
  assert.equal(connected(), "true");
  assert.equal(revision(), "auth-a");
  const draftValue = "10.7.7.7";
  type("field-server-host", draftValue, tab);
  await fireNext(time);
  assert.deepEqual(reads(), [aStatus, aPoll]);
  const signalA = seen[1].signal;
  assert.equal(signalA.aborted, false, "A is still live before replacement");
  assert.equal(typeof uiFixture.release, "function", "A is held in the response stream");

  confirmed = statusBody({ revision: "auth-b" });
  // Exercise the actual submit handler without a prior deny or hide (either
  // would invalidate A first). This synthetic submit is not visible UI access.
  assert.equal(byId("panel-token-form").hidden, true);
  connect(tokenB, tab);
  assert.equal(signalA.aborted, true, "token submit aborts A before B status renders");
  assert.equal(revision(), "auth-a");
  await flush();
  assert.deepEqual(reads(), [aStatus, aPoll, bStatus]);
  const view = () => [connected(), revision(), dirty(), draft(), byId("panel-alert").hidden];
  const confirmedWithDraft = ["true", "auth-b", "1", draftValue, true];
  assert.deepEqual(view(), confirmedWithDraft, "B status is rendered without dropping the draft");

  const delivered = releaseUi(uiFixture);
  assert.equal(new TextDecoder().decode(delivered), JSON.stringify({ ui_revision: hashA }),
               "the fake delivers A's valid changed hash despite abort");
  await flush();
  assert.deepEqual(reads(), [aStatus, aPoll, bStatus]);
  assert.equal(stale.hidden, true, "A is not a reload hint in B's epoch");
  assert.equal(stale.textContent, "");
  assert.deepEqual(departures, []);
  assert.deepEqual(view(), confirmedWithDraft, "late A leaves B's rendered state unchanged");

  uiFixture.revision = hashB;
  await fireNext(time);
  assert.deepEqual(reads(), [aStatus, aPoll, bStatus, bPoll]);
  assert.equal(stale.hidden, false, "B's fresh changed hash produces a hint");
  assert.deepEqual(view(), confirmedWithDraft);
  assert.deepEqual(departures, [], "the draft blocks navigation under B too");

  dispatch(byId("panel-discard"), "click");
  await flush();
  assert.equal(dirty(), "0");
  assert.deepEqual(departures, ["/panel/"], "a clean tab leaves exactly once");
  await advance(60000, time);
  assert.deepEqual(departures, ["/panel/"]);
  assert.deepEqual(reads(), [aStatus, aPoll, bStatus, bPoll], "no POST or extra read");
});

test("C-D held POST fences reload", async () => {
  const tab = parseSkeleton();
  tab.visibilityState = "visible";
  versionDocument(tab);
  const time = fakeClock();
  const seen = [];
  const headers = [];
  const bodies = [];
  const departures = [];
  const post = Promise.withResolvers();
  const confirmation = Promise.withResolvers();
  const base = "cd-base";
  const editedHost = "10.7.7.8";
  const status = statusBody({ revision: base });
  const receipt = {
    revision: base,
    outcomes: [{ path: "server.host", outcome: "skipped", reason: "fixture declined the change" }]
  };
  const uiFixture = { revision: NEXT, shape: "ok", hold: false };
  // The script supplies only transport responses; it cannot grant a receipt or
  // release a pending request by updating Panel state.
  const script = [
    ["GET", "/panel/api/status", "initial", status],
    ["POST", "/panel/api/apply", "apply", receipt, post.promise],
    ["GET", "/panel/api/ui-revision", "poll"],
    ["GET", "/panel/api/status", "manual", status],
    ["GET", "/panel/api/status", "confirmation", status, confirmation.promise]
  ];
  const byId = (id) => tab.getElementById(id);
  const click = (id) => dispatch(byId(id), "click");
  const outcome = () => byId("field-server-host-outcome").getAttribute("data-outcome");
  function assertRequests(count) {
    assert.deepEqual(seen.map(({ method, path }) => [method, path]),
                     script.slice(0, count).map(([method, path]) => [method, path]));
  }
  function assertCleanAndWaiting() {
    assert.equal(tab.visibilityState, "visible");
    assert.equal(byId("panel-connection").getAttribute("data-connected"), "true");
    assert.equal(byId("panel-write-state").getAttribute("data-state"), "ready");
    assert.equal(byId("panel-revision").textContent, base);
    assert.equal(byId("panel-dirty").textContent, "0");
    assert.equal(byId("field-server-host").value, "127.0.0.1");
    assert.equal(byId("field-server-host-effective").textContent, "127.0.0.1");
    assert.equal(byId("panel-alert").hidden, true);
    assert.equal(byId("panel-conflict").hidden, true);
    assert.equal(byId("panel-stale").hidden, false, "the reload hint is still live");
    assert.equal(byId("panel-save").disabled, true);
    assert.deepEqual(departures, [], "a save still owns this otherwise clean tab");
  }

  try {
    runInNewContext(readFileSync(path.join(here, "..", "panel.js"), "utf8"), {
      document: tab,
      AbortController, TextDecoder,
      setTimeout: time.setTimeout, clearTimeout: time.clearTimeout,
      location: { ...globalThis.location, assign(target) { departures.push(target); } },
      async fetch(requestPath, options) {
        const request = requestRecord(requestPath, options);
        const step = script[seen.push(request) - 1];
        if (!step || request.method !== step[0] || request.path !== step[1]) {
          // The recorded call will fail assertRequests, even if the client
          // handles this rejection as a normal network error.
          throw new Error("unexpected " + request.method + " " + request.path);
        }
        const [, , phase, body, gate] = step;
        if (gate) {
          await gate;
        }
        headers.push(phase);
        if (phase === "poll") {
          return revisionResponse(uiFixture);
        }
        const response = reply({ status: 200, body });
        return {
          status: response.status,
          async text() {
            const text = await response.text();
            bodies.push(phase);
            return text;
          }
        };
      }
    }, { filename: "web/panel/panel.js" });

    connect(TOKEN, tab);
    await flush();
    assertRequests(1);
    assert.deepEqual(bodies, ["initial"]);
    assert.equal(byId("panel-revision").textContent, base);
    type("field-server-host", editedHost, tab);
    assert.equal(byId("panel-dirty").textContent, "1");
    assert.equal(byId("panel-save").disabled, false);
    click("panel-save");
    await flush();
    assertRequests(2);
    const submission = seen[1];
    assert.equal(submission.headers.Authorization, "Bearer " + TOKEN);
    assert.equal(submission.headers["Content-Type"], "application/json");
    assert.equal(submission.headers["X-DaFlash-Panel"], "1");
    assert.equal(submission.headers["X-DaFlash-Panel-API"], DOCUMENT_API);
    assert.equal(submission.credentials, "omit");
    assert.equal(submission.cache, "no-store");
    assert.equal(submission.redirect, "error");
    assert.deepEqual(submission.body, {
      base_revision: base,
      edits: [{ path: "server.host", value: editedHost }]
    });
    assert.deepEqual(headers, ["initial"], "no POST headers have arrived");
    assert.equal(outcome(), "");
    assert.equal(byId("panel-notice").hidden, true);

    await fireNext(time);
    assertRequests(3);
    assert.equal(seen[2].headers.Authorization, "Bearer " + TOKEN);
    assert.deepEqual(headers, ["initial", "poll"], "poll completed while POST was held");
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, []);
    click("panel-discard");
    await flush();
    assertCleanAndWaiting();
    click("panel-refresh");
    await flush();
    assertRequests(4);
    assert.deepEqual(headers, ["initial", "poll", "manual"]);
    assert.deepEqual(bodies, ["initial", "manual"], "manual GET body was read, not a receipt");
    assertCleanAndWaiting();
    assert.equal(outcome(), "");
    assert.equal(byId("panel-notice").hidden, true);

    post.resolve();
    await flush();
    assertRequests(5);
    assert.deepEqual(headers, ["initial", "poll", "manual", "apply"],
                     "the save's own GET has not returned headers");
    assert.deepEqual(bodies, ["initial", "manual", "apply"]);
    assert.equal(outcome(), "skipped", "only the POST receipt supplies an outcome");
    assertCleanAndWaiting();

    confirmation.resolve();
    await flush();
    assert.deepEqual(bodies, ["initial", "manual", "apply", "confirmation"]);
    assert.equal(byId("field-server-host-effective").textContent, "127.0.0.1");
    assert.deepEqual(departures, ["/panel/"]);
    await advance(60000, time);
    assert.deepEqual(departures, ["/panel/"]);
    assertRequests(5);
  } finally {
    // Only drain test-owned work; these releases never count as evidence.
    post.resolve();
    confirmation.resolve();
    await flush();
    time.timers.clear();
  }
});

test("C-D failed save confirmation cannot be replaced by manual Refresh", async () => {
  const tab = parseSkeleton();
  tab.visibilityState = "visible";
  versionDocument(tab);
  const time = fakeClock();
  const seen = [];
  const bodies = [];
  const departures = [];
  const post = Promise.withResolvers();
  const confirmation = Promise.withResolvers();
  const base = "cd-failure-base";
  const manualRevision = "cd-manual-status";
  const editedHost = "10.7.8.9";
  const failureCode = "confirmation_status_unavailable";
  const statusPath = "/panel/api/status";
  const pollPath = "/panel/api/ui-revision";
  const uiFixture = { revision: NEXT, shape: "ok", hold: false };
  const script = [
    ["GET", statusPath, "initial", 200, statusBody({ revision: base })],
    ["POST", "/panel/api/apply", "apply", 200, {
      revision: base,
      outcomes: [{ path: "server.host", outcome: "skipped", reason: "fixture declined the change" }]
    }, post.promise],
    ["GET", pollPath, "poll"],
    ["GET", statusPath, "confirmation", 503, {
      error: { code: failureCode, message: "The status snapshot is temporarily unavailable." }
    }, confirmation.promise],
    ["GET", pollPath, "after failure poll"],
    ["GET", statusPath, "manual", 200, statusBody({ revision: manualRevision })],
    ["GET", pollPath, "after manual poll"]
  ];
  const laterPort = 8124;
  const laterReceiptRevision = "cd-later-receipt";
  const laterStatusRevision = "cd-later-status";
  const laterConfirmation = Promise.withResolvers();
  const laterStatus = statusBody({ revision: laterStatusRevision });
  laterStatus.fields.find((field) => field.path === "server.port").effective = laterPort;
  script.push(
    ["POST", "/panel/api/apply", "later apply", 200, {
      revision: laterReceiptRevision,
      outcomes: [{ path: "server.port", outcome: "applied" }]
    }],
    ["GET", statusPath, "later confirmation", 200, laterStatus, laterConfirmation.promise],
    ["GET", pollPath, "after later confirmation poll"]
  );
  const byId = (id) => tab.getElementById(id);
  const click = (id) => dispatch(byId(id), "click");
  const revision = () => byId("panel-revision").textContent;
  const alert = () => byId("panel-alert");
  const alertCode = () => alert().getAttribute("data-code");
  const outcome = () => byId("field-server-host-outcome").getAttribute("data-outcome");
  function assertRequests(count) {
    assert.deepEqual(seen.map(({ method, path, headers }) => [method, path, headers.Authorization]),
                     script.slice(0, count).map(([method, path]) => [method, path, "Bearer " + TOKEN]));
  }
  function assertVisibleClean() {
    assert.equal(tab.visibilityState, "visible");
    assert.equal(byId("panel-connection").getAttribute("data-connected"), "true");
    assert.equal(byId("panel-write-state").getAttribute("data-state"), "ready");
    assert.equal(byId("panel-dirty").textContent, "0");
    assert.equal(byId("panel-conflict").hidden, true);
    assert.equal(byId("field-server-host").value, "127.0.0.1");
    assert.equal(byId("field-server-host-effective").textContent, "127.0.0.1");
    assert.equal(tab.querySelectorAll('[aria-invalid="true"]').length, 0);
  }

  try {
    runInNewContext(readFileSync(path.join(here, "..", "panel.js"), "utf8"), {
      document: tab,
      AbortController, TextDecoder,
      setTimeout: time.setTimeout, clearTimeout: time.clearTimeout,
      location: { ...globalThis.location, assign(target) {
        departures.push({ target, revision: revision(), alert: alertCode() });
      } },
      async fetch(requestPath, options) {
        const request = requestRecord(requestPath, options);
        const step = script[seen.push(request) - 1];
        if (!step || request.method !== step[0] || request.path !== step[1]) {
          throw new Error("unexpected " + request.method + " " + request.path);
        }
        const [, , phase, status, body, gate] = step;
        if (phase.endsWith("poll")) {
          return revisionResponse(uiFixture);
        }
        if (gate) {
          await gate;
        }
        const response = reply({ status, body });
        return {
          status: response.status,
          async text() {
            const text = await response.text();
            bodies.push([phase, status]);
            return text;
          }
        };
      }
    }, { filename: "web/panel/panel.js" });

    connect(TOKEN, tab);
    await flush();
    assertRequests(1);
    assert.equal(revision(), base);
    type("field-server-host", editedHost, tab);
    assert.equal(byId("panel-dirty").textContent, "1");
    assert.equal(byId("panel-save").disabled, false);
    click("panel-save");
    await flush();
    assertRequests(2);
    assert.equal(seen[1].headers["X-DaFlash-Panel"], "1");
    assert.equal(seen[1].headers["X-DaFlash-Panel-API"], DOCUMENT_API);
    assert.deepEqual(seen[1].body, { base_revision: base, edits: [{ path: "server.host", value: editedHost }] });
    assert.deepEqual(bodies, [["initial", 200]]);
    click("panel-discard");
    await fireNext(time);
    assertRequests(3);
    assertVisibleClean();
    assert.equal(alert().hidden, true);
    assert.equal(byId("panel-stale").hidden, false);
    assert.equal(outcome(), "");
    assert.deepEqual(departures, []);

    post.resolve();
    await flush();
    assertRequests(4);
    assert.deepEqual(bodies, [["initial", 200], ["apply", 200]], "the save's own GET is still held");
    assert.equal(outcome(), "skipped", "the valid POST outcome has been rendered");
    assertVisibleClean();
    assert.equal(alert().hidden, true);
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, [], "no navigation while the save's own GET is held");

    confirmation.resolve();
    await flush();
    assertRequests(4);
    assert.deepEqual(bodies, [["initial", 200], ["apply", 200], ["confirmation", 503]]);
    assert.equal(alert().hidden, false);
    assert.equal(alertCode(), failureCode);
    assert.equal(outcome(), "skipped", "a status failure is not a new POST outcome");
    assertVisibleClean();
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, [], "no reload on the failed confirming GET");
    await fireNext(time);
    assertRequests(5);
    assert.equal(alertCode(), failureCode);
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, [], "the watch does not retry the save or reload after the failure");

    click("panel-refresh");
    await flush();
    assertRequests(6);
    assert.deepEqual(bodies, [["initial", 200], ["apply", 200], ["confirmation", 503], ["manual", 200]]);
    assert.equal(revision(), manualRevision, "the separately requested status was read and rendered");
    assertVisibleClean();
    assert.ok(alert().hidden || alertCode() === failureCode,
              "no unrelated alert can serve as a reload fence after manual Refresh");
    assert.deepEqual(departures, [], "successful manual status must not stand in for failed save confirmation");
    assert.equal(byId("panel-stale").hidden, false, "the hint is still outstanding");
    await fireNext(time);
    assertRequests(7);
    assert.deepEqual(departures, [], "a later poll cannot release the unresolved save either");

    type("field-server-port", String(laterPort), tab);
    assert.equal(byId("panel-dirty").textContent, "1");
    assert.equal(byId("panel-save").disabled, false, "the old confirmation does not keep Save busy");
    click("panel-save");
    await flush();
    assertRequests(9);
    assert.deepEqual(seen[7].body, {
      base_revision: manualRevision,
      edits: [{ path: "server.port", value: laterPort }]
    }, "only the new explicit edit was submitted");
    assert.deepEqual(bodies.slice(4), [["later apply", 200]]);
    assert.equal(byId("field-server-port-outcome").getAttribute("data-outcome"), "applied");
    assert.equal(revision(), laterReceiptRevision);
    assert.equal(byId("panel-save").disabled, true, "the new save owns its held GET");
    assert.deepEqual(departures, []);

    laterConfirmation.resolve();
    await flush();
    assertRequests(9);
    assert.deepEqual(bodies.slice(4), [["later apply", 200], ["later confirmation", 200]]);
    assert.equal(revision(), laterStatusRevision, "the new save's own status rendered");
    assert.equal(byId("field-server-port-effective").textContent, String(laterPort));
    assertVisibleClean();
    assert.equal(alert().hidden, true);
    assert.match(byId("panel-actions-note").textContent, /there are no changes to save/);
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, [], "the new save cannot lift the earlier document reload fence");
    await fireNext(time);
    assertRequests(10);
    assertVisibleClean();
    assert.equal(alert().hidden, true);
    assert.equal(byId("panel-stale").hidden, false);
    assert.deepEqual(departures, [], "polling remains live without releasing that fence");
  } finally {
    post.resolve();
    confirmation.resolve();
    laterConfirmation.resolve();
    await flush();
    time.timers.clear();
  }
});
