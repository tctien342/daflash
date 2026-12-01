import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const dir = path.join(here, "..");
const html = readFileSync(path.join(dir, "index.html"), "utf8");
const js = readFileSync(path.join(dir, "panel.js"), "utf8");
const css = readFileSync(path.join(dir, "panel.css"), "utf8");

function ids(source) {
  return [...source.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
}

test("the page loads exactly the three built-in assets", () => {
  const references = [...html.matchAll(/(?:href|src)="([^"]+)"/g)].map((match) => match[1])
    .filter((value) => !value.startsWith("#"));
  assert.deepEqual(references.sort(), ["/panel/panel.css", "/panel/panel.js"]);
  assert.equal(/<script(?![^>]*\bsrc=)/i.test(html), false, "no inline script");
  assert.equal(/<style/i.test(html), false, "no inline style block");
  assert.equal(/\sstyle=/i.test(html), false, "no style attributes");
  assert.equal(/javascript:/i.test(html + js), false);
});

test("no remote assets, downloads or third-party origins", () => {
  for (const source of [html, js, css]) {
    assert.doesNotMatch(source, /https?:\/\//, "no absolute URL");
    assert.doesNotMatch(source, /\/\/(cdn|unpkg|fonts|ajax)\./, "no CDN");
    assert.doesNotMatch(source, /@import|url\(\s*['"]?(?:https?:|\/\/)/, "no remote font or image");
  }
  assert.doesNotMatch(js, /\bimport\s*\(/, "no dynamic import of remote code");
});

test("no browser storage, cookies or secret persistence", () => {
  assert.doesNotMatch(js, /localStorage|sessionStorage|indexedDB|document\.cookie/);
  assert.doesNotMatch(js, /window\.name\s*=/);
  assert.doesNotMatch(js, /document\.title\s*=/);
  assert.doesNotMatch(js, /history\.(pushState|replaceState)/);
});

test("no HTML injection, eval or unbounded retry", () => {
  assert.doesNotMatch(js, /innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
  assert.doesNotMatch(js, /\beval\s*\(|new\s+Function\s*\(/);
  assert.doesNotMatch(js, /setInterval/, "no interval timer");
  assert.equal([...js.matchAll(/global\.setTimeout\(/g)].length, 2,
               "one cadence timer and one poll deadline share the timer slot");
  assert.equal([...js.matchAll(/global\.clearTimeout\(/g)].length, 1, "one cancel site");
});

test("requests are same-origin, credential-free and never auto-retried", () => {
  assert.match(js, /credentials: "omit"/);
  assert.match(js, /cache: "no-store"/);
  assert.match(js, /redirect: "error"/);
  assert.match(js, /mode: "same-origin"/);
  assert.match(js, /Authorization: "Bearer " \+ auth\.token/);
  assert.match(js, /X-DaFlash-Panel/);
  const fetchCalls = [...js.matchAll(/\bfetch\(/g)].length;
  assert.equal(fetchCalls, 1, "one request helper, no hidden extra calls");
});

test("the revision poll is fixed, bounded and read-only", () => {
  assert.match(js, /UI_REVISION_PATH = "\/panel\/api\/ui-revision"/);
  assert.match(js, /PANEL_PAGE_PATH = "\/panel\/"/);
  assert.match(js, /UI_REVISION_BYTES = 256/);
  assert.match(js, /POLL_DEADLINE_MS = 1000/);
  assert.match(js, /POLL_CADENCE_MS = 2000/);
  assert.match(js, /POLL_RETRY_MS = 10000/);
  assert.equal([...js.matchAll(/request\("POST"/g)].length, 1, "one mutation call site");
  assert.equal([...js.matchAll(/request\("GET"/g)].length, 2, "status and revision reads only");
  assert.match(js, /X-DaFlash-Panel-API/);
  assert.match(js, /location\.assign\(PANEL_PAGE_PATH\)/);
  assert.doesNotMatch(js, /location\.(?:href|replace|reload)|window\.open/);
  assert.doesNotMatch(js, /response\.(?:url|redirected)/, "no navigation target from a response");
  assert.match(html, /id="panel-stale"[^>]*role="status"[^>]*hidden/);
});

test("the token is memory-only and the input is a password field", () => {
  assert.match(html, /id="panel-token"[^>]*type="password"/);
  assert.match(html, /autocomplete="off"/);
  assert.match(js, /var auth = \{ token: "" \}/);
  assert.doesNotMatch(js, /token\s*[:=][^;]*\.value\s*=\s*auth\.token/);
});

test("stable ids are unique and every static label targets an element", () => {
  const declared = ids(html);
  assert.deepEqual([...new Set(declared)].sort(), [...declared].sort(), "duplicate id in HTML");
  const generated = ids(js);
  for (const id of generated) {
    assert.match(id, /^(field|adapter|panel)-/, "generated id prefix");
  }
  for (const match of html.matchAll(/<label[^>]*\bfor="([^"]+)"/g)) {
    assert.ok(declared.includes(match[1]) || generated.includes(match[1]) || /field-/.test(match[1]),
              "label for " + match[1] + " resolves");
  }
  for (const match of html.matchAll(/\baria-describedby="([^"]+)"/g)) {
    for (const id of match[1].split(/\s+/)) {
      assert.ok(declared.includes(id), "aria-describedby " + id + " exists");
    }
  }
});

test("accessibility scaffolding is present", () => {
  assert.match(html, /<html lang="en">/);
  assert.match(html, /role="alert"/);
  assert.match(html, /role="status"/);
  assert.match(html, /<label for="panel-token">/);
  assert.match(html, /class="skip"/);
  assert.match(css, /:focus-visible/);
  assert.match(css, /prefers-reduced-motion: reduce/);
  assert.match(css, /prefers-color-scheme: dark/);
  assert.match(css, /min-height|line-height/);
});

test("the page declares no baked-in success or fixture data", () => {
  assert.doesNotMatch(html, /\bapplied\b|\bskipped\b|\bunchanged\b/i);
  assert.doesNotMatch(html, /examples?\.|127\.0\.0\.1:8|swift|uncen/i);
  assert.doesNotMatch(html, /data-field=|data-adapter-row=|data-outcome=/);
  assert.match(html, /Connect to read the engine configuration/);
});

test("external style is a single built-in file with no imports", () => {
  assert.doesNotMatch(css, /@import/);
  assert.match(css, /--bg:/);
  assert.match(css, /box-sizing: border-box/);
});

test("status and apply paths match wire v1 exactly", () => {
  assert.match(js, /STATUS_PATH = "\/panel\/api\/status"/);
  assert.match(js, /APPLY_PATH = "\/panel\/api\/apply"/);
  assert.match(js, /base_revision/);
  assert.match(js, /edits/);
  assert.equal([...js.matchAll(/STATUS_PATH = /g)].length, 1);
});
