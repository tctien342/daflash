// Offline fixture for the packaged Panel read model. It loads the model block
// out of panel.html, so the page and this check cannot drift apart: no browser,
// no listener, no model, no device.
//
//   node --test web/panel/model.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const html = readFileSync(new URL("./panel.html", import.meta.url), "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((match) => match[1]);
const modelScript = scripts.find((script) => script.includes("daflashPanelModel"));
assert.ok(modelScript, "panel.html carries the read model");
const page = { AbortController, JSON, isFinite, String, Array, Object, Promise };
vm.createContext(page);
vm.runInContext(modelScript, page);
const model = page.daflashPanelModel;

/// The exact body the listener answers for a producer envelope it cannot
/// interpret: the same bytes `src/wire/panel_tests.rs` pins.
const UNSUPPORTED_STATS_ERROR =
  '{"error":{"code":"unsupported_stats_version","message":"the engine statistics envelope is not a supported v1 snapshot","type":"server_error"}}';

const STATUS = {
  api: "1.2",
  base_revision: "9007199254740993",
  edit_epoch: "panel_test_boot",
  apply_enabled: true,
  source: "builtin",
  ui_sha256: "ab".repeat(32),
  revision: 3,
  effective: {
    "profiles.context_limit": 9,
    "slots.limit": 2,
    "scheduler.state_budget_mib": 512,
    "wire.default_max_tokens": 256
  }
};

function window(name, overrides) {
  return Object.assign(
    {
      name,
      window_ms: name === "10s" ? 10000 : 60000,
      elapsed_ms: name === "10s" ? 4000 : 40000,
      truncated: name === "10s",
      fresh_prefill_tokens_per_s: 1.5,
      reused_prefill_tokens_per_s: 0,
      output_tokens_per_s: 0,
      ttft_ms: { p50: 120.5, p95: 480.25, samples: 3 },
      itl_ms: { p50: 12.5, p95: 44.75, samples: 7 }
    },
    overrides
  );
}

const IMAGE = {
  sequence: 7,
  generation: 2,
  uptime_ms: 12000,
  age_ms: 0,
  startup: {
    live: true,
    count_ready: true,
    text_ready: false,
    queue_depth: 1,
    warmup: { state: "skipped", advised_bytes: 0 }
  },
  scheduler: { active_slots: 0, queued_slots: 0 },
  requests: { begun: 4, ended: 4, live: [] },
  devices: {
    cpu: {
      state_budget_bytes: 268435456,
      memory_used_bytes: null,
      execution: { policy: "spread", threads: 3, pools: [{ node: 0, cpus: [1, 2] }] }
    }
  },
  windows: [window("10s"), window("60s")],
  totals: { fresh_prefill_tokens: 0, reused_prefill_tokens: 0, output_tokens: 0, samples_dropped: 0 }
};

function envelope(overrides) {
  return Object.assign(
    { version: 1, status: "ok", snapshot: IMAGE, dropped_events: 0 },
    overrides
  );
}

function rows(view) {
  const flat = new Map();
  for (const group of view.groups) {
    for (const [label, value] of group.rows) flat.set(group.title + " / " + label, value);
  }
  return flat;
}

/// A scripted clock: timers stay pending until the test fires the one with an
/// exact delay, so a poll, a stall bound and a hidden tab are all deterministic.
function clock() {
  let next = 0;
  const timers = new Map();
  return {
    schedule(callback, delay) {
      next += 1;
      timers.set(next, { callback, delay });
      return next;
    },
    cancel(handle) {
      timers.delete(handle);
    },
    count() {
      return timers.size;
    },
    delays() {
      return [...timers.values()].map((timer) => timer.delay);
    },
    fire(delay) {
      const entry = [...timers.entries()].find(([, timer]) => timer.delay === delay);
      assert.ok(entry, `a pending timer of ${delay} ms`);
      timers.delete(entry[0]);
      entry[1].callback();
    }
  };
}

/// Every request the lifetime issued, in order, with the signal it was given.
function transport() {
  const open = [];
  return {
    open,
    request(path, signal) {
      return new Promise((resolve, reject) => {
        const entry = { path, signal, resolve };
        open.push(entry);
        signal.addEventListener("abort", () => {
          entry.aborted = true;
          reject(new Error("aborted"));
        });
      });
    }
  };
}

async function flush() {
  for (let index = 0; index < 4; index += 1) await Promise.resolve();
}

function reply(entry, status, body) {
  entry.resolve({ status, body });
}

test("a v1 snapshot keeps a measured zero apart from an unknown null", () => {
  const view = model.view(envelope());
  assert.equal(view.state, "ok");
  assert.equal(view.cause, "");
  const values = rows(view);
  for (const name of ["10s", "60s"]) {
    const window = name === "10s" ? { elapsed: "4000 ms of 10000 ms · partial" } : { elapsed: "40000 ms of 60000 ms" };
    assert.equal(values.get(`Throughput · ${name} / Output tok/s`), "0.00");
    assert.equal(values.get(`Throughput · ${name} / TTFT`), "p50 120.5 ms · p95 480.3 ms · 3 samples");
    assert.equal(values.get(`Throughput · ${name} / ITL`), "p50 12.5 ms · p95 44.8 ms · 7 samples");
    assert.equal(values.get(`Throughput · ${name} / Coverage`), window.elapsed);
  }
  assert.equal(values.get("Readiness / Text ready"), "no");
  assert.equal(values.get("Readiness / Startup queue"), "1");
  assert.equal(values.get("Readiness / Warmup"), "skipped · advised 0.0 MiB");
  assert.equal(values.get("Scheduler / Active slots"), "0");
  assert.equal(values.get("CPU / Policy"), "spread");
  assert.equal(values.get("CPU / Pinned pools"), "node 0: cpu 1, 2");
  assert.equal(values.get("CPU / Resident memory"), "unknown (not measured)");
  assert.equal(values.get("CPU / Configured budget"), "256.0 MiB");
  assert.equal(values.get("Snapshot / Sample age"), "0 ms");
  assert.equal(values.get("Snapshot / Producer generation"), "2");

  // A malformed execution report reads unknown: it never throws and never
  // prints JavaScript's own "undefined".
  const broken = JSON.parse(JSON.stringify(IMAGE));
  broken.devices.cpu.execution = { threads: 2, pools: [null, { node: 1 }] };
  const guarded = rows(model.view(envelope({ snapshot: broken })));
  assert.equal(guarded.get("CPU / Policy"), "unknown");
  assert.equal(guarded.get("CPU / Threads"), "2");
  assert.equal(guarded.get("CPU / Pinned pools"), "unknown · node 1: cpu unknown");
  const missing = JSON.parse(JSON.stringify(IMAGE));
  missing.devices.cpu.execution = null;
  const unbuilt = rows(model.view(envelope({ snapshot: missing })));
  assert.equal(unbuilt.get("CPU / Policy"), "unknown");
  assert.equal(unbuilt.get("CPU / Threads"), "unknown");
  assert.equal(unbuilt.get("CPU / Pinned pools"), "unknown");
});

test("stale, unavailable and mismatched envelopes never render a payload", () => {
  for (const [payload, state] of [
    [envelope({ status: "stale" }), "stale"],
    [envelope({ status: "unavailable", snapshot: null, dropped_events: 0 }), "unavailable"],
    [envelope({ version: 2 }), "mismatch"],
    [envelope({ status: "running" }), "mismatch"],
    [envelope({ snapshot: null }), "mismatch"],
    [envelope({ snapshot: "text" }), "mismatch"],
    [null, "mismatch"],
    ["ok", "mismatch"]
  ]) {
    const view = model.view(payload);
    assert.equal(view.state, state, JSON.stringify(payload));
    assert.equal(view.groups.length, 0, "a non-measurement carries no rows");
    assert.ok(view.cause.length > 0, "a non-measurement names its cause");
  }
});

test("the listener's static unsupported-version error is incompatibility", () => {
  const view = model.interpret({ status: 500, body: UNSUPPORTED_STATS_ERROR });
  assert.equal(view.state, "mismatch");
  assert.match(view.cause, /unsupported version/);
  assert.equal(view.groups.length, 0);

  // Only that one static code means a version disagreement: a malformed or
  // different error body stays "no measurement" and never throws.
  for (const body of [
    "",
    "Internal Server Error",
    "{",
    "null",
    '{"error":null}',
    '{"error":{"code":7}}',
    '{"error":{"code":"unsupported_origin"}}',
    '{"code":"unsupported_stats_version"}'
  ]) {
    const result = model.interpret({ status: 500, body });
    assert.equal(result.state, "unavailable", body);
    assert.equal(result.groups.length, 0);
    assert.ok(result.cause.length > 0);
  }
});

test("a transport answer outside 200 clears the rows and names the cause", () => {
  for (const [response, state] of [
    [{ status: 401, body: "" }, "unauthorized"],
    [{ status: 403, body: "" }, "unauthorized"],
    [{ status: 503, body: '{"error":{"code":"unavailable"}}' }, "unavailable"],
    [{ status: 200, body: "not json" }, "mismatch"],
    [undefined, "network"]
  ]) {
    const view = model.interpret(response);
    assert.equal(view.state, state);
    assert.equal(view.groups.length, 0);
    assert.ok(view.cause.length > 0);
  }
});

test("the status line names the redacted effective configuration", () => {
  assert.equal(
    model.describe(STATUS),
    `API 1.2 · builtin · revision 9007199254740993 · context 9 · slots 2 · state budget 512 MiB · ui sha256 ${"ab".repeat(32)}`
  );
  assert.equal(model.describe(null), "");
  assert.equal(model.describe({}), "");
});

test("the operator view distinguishes configured passes from loaded models", () => {
  assert.match(model.describe({ looped_adapters: [] }), /none configured/);
  assert.equal(model.describe({ looped_adapters: [{
    model: "local-test", configured: true, loaded: false,
    qualified_passes: [1, 3], aliases: ["local-test:looped:t1", "local-test:looped:t3"],
    path: "/private/overlay", sha256: "not-shown", base_revision: "not-shown"
  }] }), "local-test looped: configured, not loaded; qualified passes: 1, 3; aliases: local-test:looped:t1, local-test:looped:t3");
});

test("one lifetime: the handshake, then one statistics poll in flight", async () => {
  const timers = clock();
  const network = transport();
  const views = [];
  const details = [];
  const session = model.connect({
    request: network.request,
    onView: (view) => views.push(view),
    onDetails: (text) => details.push(text),
    schedule: timers.schedule,
    cancel: timers.cancel
  });

  assert.equal(network.open.length, 1, "the lifetime starts with the handshake");
  assert.equal(network.open[0].path, "/panel/api/status");
  assert.equal(timers.count(), 1, "the handshake is bounded too");
  assert.deepEqual(timers.delays(), [model.STALL_MS]);

  reply(network.open[0], 200, JSON.stringify(STATUS));
  await flush();
  assert.equal(details.length, 1);
  assert.match(details[0], /revision 9007199254740993/);
  assert.equal(network.open.length, 2, "the first statistics poll follows at once");
  assert.equal(network.open[1].path, "/panel/api/stats");
  assert.equal(timers.count(), 1, "still one bound, never a second request");

  reply(network.open[1], 200, JSON.stringify(envelope()));
  await flush();
  assert.equal(views.length, 1);
  assert.equal(views[0].state, "ok");
  assert.equal(timers.delays().includes(model.POLL_MS), true, "the next poll is about a second away");

  timers.fire(model.POLL_MS);
  assert.equal(network.open.length, 3);
  assert.equal(network.open[2].path, "/panel/api/stats");
  session.stop();
  assert.equal(timers.count(), 0, "a stopped lifetime holds no timer");
});

test("a failed handshake ends the lifetime before any polling", async () => {
  for (const [status, state] of [[401, "unauthorized"], [403, "unauthorized"], [503, "unavailable"]]) {
    const timers = clock();
    const network = transport();
    const views = [];
    const session = model.connect({
      request: network.request,
      onView: (view) => views.push(view),
      onDetails: () => assert.fail("a refused handshake reports no configuration"),
      schedule: timers.schedule,
      cancel: timers.cancel
    });
    reply(network.open[0], status, "");
    await flush();
    assert.equal(views.length, 1);
    assert.equal(views[0].state, state);
    assert.equal(views[0].groups.length, 0);
    assert.equal(session.stopped(), true, "the caller must drop the credential");
    assert.equal(network.open.length, 1, "no statistics request was issued");
    assert.equal(timers.count(), 0);
  }
});

test("an unanswered handshake ends the lifetime instead of retrying unseen", async () => {
  const timers = clock();
  const network = transport();
  const views = [];
  const session = model.connect({
    request: network.request,
    onView: (view) => views.push(view),
    onDetails: () => assert.fail("a stalled handshake reports no configuration"),
    schedule: timers.schedule,
    cancel: timers.cancel
  });
  assert.equal(network.open.length, 1);
  timers.fire(model.STALL_MS);
  assert.equal(network.open[0].aborted, true, "the unanswered handshake is aborted");
  assert.equal(views.length, 1);
  assert.equal(views[0].state, "network");
  assert.equal(views[0].groups.length, 0);
  assert.equal(session.stopped(), true, "the caller must drop the unconfirmed credential");
  assert.equal(network.open.length, 1, "no retry and no statistics request follow");
  assert.equal(timers.count(), 0, "no timer survives the ended lifetime");
});

test("a hidden document is not polled, and a stalled request cannot stay live", async () => {
  const timers = clock();
  const network = transport();
  const views = [];
  const session = model.connect({
    visible: false,
    request: network.request,
    onView: (view) => views.push(view),
    onDetails: () => {},
    schedule: timers.schedule,
    cancel: timers.cancel
  });
  assert.equal(network.open.length, 0, "a document that starts hidden sends nothing");
  session.visible(true);
  assert.equal(network.open.length, 1);
  assert.equal(network.open[0].path, "/panel/api/status");

  // The handshake answers while the tab is hidden: the published configuration
  // is kept, but no measurement poll starts until the tab is shown.
  session.visible(false);
  assert.equal(network.open[0].aborted, true, "hiding aborts the request in flight");
  reply(network.open[0], 200, JSON.stringify(STATUS));
  await flush();
  assert.equal(views.length, 0, "a reply from a hidden tab is not rendered");
  assert.equal(network.open.length, 1);

  session.visible(true);
  assert.equal(network.open.length, 2, "showing the tab asks again");
  assert.equal(network.open[1].path, "/panel/api/status");
  reply(network.open[1], 200, JSON.stringify(STATUS));
  await flush();
  assert.equal(network.open.length, 3, "the handshake is followed by a statistics poll");
  reply(network.open[2], 200, JSON.stringify(envelope()));
  await flush();
  assert.equal(views[0].state, "ok");

  // A request that never answers is bounded: the previous rows are dropped and
  // the cause is shown, and polling continues.
  timers.fire(model.POLL_MS);
  assert.equal(network.open.length, 4);
  assert.equal(views.length, 1, "nothing is rendered while the request is open");
  timers.fire(model.STALL_MS);
  assert.equal(network.open[3].aborted, true);
  assert.equal(views.length, 2);
  assert.equal(views[1].state, "network");
  assert.equal(views[1].groups.length, 0, "the stalled measurement is gone");
  assert.match(views[1].cause, /stopped answering/);
  assert.equal(timers.delays().includes(model.POLL_MS), true, "polling resumes after the bound");
  session.stop();
});

test("the packaged apply form sends the exact revision and stops on conflict", async () => {
  const dom = new Map();
  const lookup = (id) => {
    if (!dom.has(id)) dom.set(id, {
      value: "", valueAsNumber: NaN, disabled: true, textContent: "", events: {},
      addEventListener(name, handler) { this.events[name] = handler; }
    });
    return dom.get(id);
  };
  const replies = [];
  const events = [];
  const timers = clock();
  const context = vm.createContext({
    AbortController,
    document: { getElementById: lookup, visibilityState: "visible", addEventListener() {} },
    window: { addEventListener() {}, setTimeout: timers.schedule, clearTimeout: timers.cancel },
    fetch(path, options) {
      const record = { path, options };
      events.push(record);
      return new Promise((resolve) => replies.push((status, body) => resolve({ status, text: async () => JSON.stringify(body) })));
    }
  });
  for (const script of scripts) vm.runInContext(script, context);
  const fire = (id) => lookup(id).events.submit({ preventDefault() {} });
  const cap = lookup("default-max-tokens");
  lookup("token").value = "operator-test";
  fire("connect");
  replies[0](200, STATUS);
  // Allow the fetch and response-body microtasks to deliver the handshake.
  await flush();
  await flush();
  assert.equal(cap.disabled, false);
  assert.equal(cap.value, 256);
  cap.valueAsNumber = 128;
  const apply = fire("apply-default");
  const last = events.at(-1);
  assert.equal(last.path, "/panel/api/apply");
  assert.equal(last.options.method, "POST");
  assert.equal(last.options.headers.Authorization, "Bearer operator-test");
  assert.deepEqual(JSON.parse(last.options.body), {
    api: "1.2", edit_epoch: "panel_test_boot", base_revision: "9007199254740993", default_max_tokens: 128
  });
  replies.at(-1)(200, { outcome: "applied", base_revision: "9007199254740994", default_max_tokens: 128, durable: true });
  await apply;
  assert.equal(cap.disabled, false);
  assert.match(lookup("config").textContent, /revision 9007199254740994/);

  cap.valueAsNumber = 129;
  const rejected = fire("apply-default");
  assert.equal(JSON.parse(events.at(-1).options.body).base_revision, "9007199254740994");
  replies.at(-1)(409, { error: { code: "config_conflict" } });
  await rejected;
  assert.equal(cap.disabled, true);
  assert.match(lookup("apply-result").textContent, /Conflict/);
  const sent = events.length;
  await fire("apply-default");
  assert.equal(events.length, sent, "the stale draft is never retried");
});

test("a reply that settles after a stop is ignored", async () => {
  const timers = clock();
  const network = transport();
  const views = [];
  const session = model.connect({
    request: network.request,
    onView: (view) => views.push(view),
    onDetails: () => {},
    schedule: timers.schedule,
    cancel: timers.cancel
  });
  session.stop();
  reply(network.open[0], 200, JSON.stringify(STATUS));
  await flush();
  assert.equal(views.length, 0);
  assert.equal(network.open.length, 1);
  assert.equal(timers.count(), 0);
});
