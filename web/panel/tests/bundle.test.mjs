import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { assemblePanel, parseApiVersion } from "../bundle.mjs";

const read = (name) => readFileSync(new URL("../" + name, import.meta.url));
const initial = {
  html: read("index.html"),
  css: read("panel.css"),
  js: read("panel.js"),
  apiVersion: read("api-version.txt"),
};
const text = initial.html.toString("utf8");
const modify = (oldText, newText) => Buffer.from(text.replace(oldText, newText));
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

test("assembles the release document byte for byte, preserving split preview", () => {
  const out = assemblePanel(initial);
  const match = /^(.*?<\/title>\n)<!-- daflash-bundle:api -->\n<!-- daflash-bundle:style -->\n<link rel="stylesheet" href="\/panel\/panel.css">\n<!-- daflash-bundle:script -->\n<script src="\/panel\/panel.js" defer><\/script>\n(<\/head>\n<body>\n[\s\S]*?)<\/body>\n<\/html>\n$/s.exec(text);
  assert.ok(match, "split preview keeps both real external includes");
  const version = initial.apiVersion.toString("ascii").trimEnd();
  const expected = Buffer.concat([
    Buffer.from(match[1] + '<meta name="daflash-panel-api" content="' + version + '">\n<style>'),
    initial.css,
    Buffer.from("</style>\n" + match[2] + "<script>"),
    initial.js,
    Buffer.from("</script>\n</body>\n</html>\n"),
  ]);
  assert.deepEqual(out, expected);
  const html = out.toString("utf8");
  assert.equal((html.match(/<meta name="daflash-panel-api"/g) || []).length, 1);
  assert.doesNotMatch(html, /<(?:script\s+src|link\s+rel="stylesheet")/i);
  assert.doesNotMatch(html, /daflash-bundle:/);
  assert.deepEqual(assemblePanel(initial), out);
  assert.equal(sha256(assemblePanel(initial)), sha256(out));
});

test("keeps exact UTF-8 assets without padding, escaping, or replacement expansion", () => {
  const js = Buffer.from("/* café $& $` $' */\nvoid 0;");
  const css = Buffer.from('/* Việt $& */\nx { color: red; }');
  const out = assemblePanel({ ...initial, js, css, apiVersion: Buffer.from("2.7\n") });
  assert.ok(out.includes(Buffer.concat([Buffer.from("<style>"), css, Buffer.from("</style>")])));
  assert.ok(out.includes(Buffer.concat([Buffer.from("<script>"), js, Buffer.from("</script>")])));
  assert.ok(out.includes(Buffer.from('<meta name="daflash-panel-api" content="2.7">')));
});

test("accepts only one canonical ASCII major.minor line", () => {
  assert.equal(parseApiVersion(Buffer.from("65535.65535\n")), "65535.65535");
  for (const bad of ["", "1.0", "1.0\n\n", "1.0\r\n", " 1.0\n", "1.0 \n",
    "01.0\n", "1.01\n", "0.0\n", "65536.0\n", "1.65536\n", "1.0.0\n", "１.0\n",
    "1.0\n2.0\n", "\ufeff1.0\n", "1.0\x00\n"]) {
    assert.throws(() => parseApiVersion(Buffer.from(bad)), /api-version\.txt/);
  }
});

test("rejects missing, repeated or displaced wrapper, title and template slots", () => {
  for (const html of [
    modify("<!doctype html>\n", ""),
    modify("</html>\n", ""),
    modify("<head>\n", "<head>\n<head>\n"),
    modify("</title>\n", "</title>\n<title>Another title</title>\n"),
    modify("<body>\n", "<body>\n<body>\n"),
    modify("<!-- daflash-bundle:api -->\n", ""),
    modify("<!-- daflash-bundle:api -->\n", "<!-- daflash-bundle:api -->\n<!-- daflash-bundle:api -->\n"),
    modify("<!-- daflash-bundle:style -->\n", "<!-- daflash-bundle:script -->\n"),
    modify('href="/panel/panel.css"', 'href="/panel/wrong.css"'),
    modify(' defer></script>', ' type="module"></script>'),
    modify("<title>", '<meta name="DaFlash-Panel-API" content="2.0">\n<title>'),
    modify("</body>", "<textarea>unfinished</body>"),
    modify("</body>", '<div id="ambiguous></body>'),
  ]) {
    assert.notDeepEqual(html, initial.html, "negative fixture actually changes input");
    assert.throws(() => assemblePanel({ ...initial, html }), /template/);
  }
});

test("rejects ambiguous HTML raw-text transitions rather than rewriting JS or CSS", () => {
  for (const raw of ['"</ScRiPt >"', '"<script>"', '"<!--"', '"-->"']) {
    assert.throws(() => assemblePanel({ ...initial, js: Buffer.from(raw) }), /script delimiter/);
  }
  for (const raw of ['/* </StYlE\t> */', '/* <style> */']) {
    assert.throws(() => assemblePanel({ ...initial, css: Buffer.from(raw) }), /raw-text delimiter/);
  }
});

test("rejects bytes that would be replaced or normalized by HTML preprocessing", () => {
  for (const bad of [Buffer.from([0xff]), Buffer.from("\ufeffvoid 0;"),
    Buffer.from("void\x00 0;"), Buffer.from("void 0;\r\n")]) {
    for (const key of ["html", "js", "css"]) {
      assert.throws(() => assemblePanel({ ...initial, [key]: bad }), /UTF-8/);
    }
  }
});

test("CLI emits only complete document bytes and no stdout for invalid input", () => {
  const dir = mkdtempSync(join(tmpdir(), "daflash-panel-bundle-"));
  try {
    const program = join(dir, "bundle.mjs");
    writeFileSync(program, read("bundle.mjs"));
    for (const [name, bytes] of Object.entries({
      "index.html": initial.html,
      "panel.css": initial.css,
      "panel.js": initial.js,
      "api-version.txt": initial.apiVersion,
    })) {
      writeFileSync(join(dir, name), bytes);
    }
    const valid = spawnSync(process.execPath, [program], { timeout: 5000 });
    assert.ifError(valid.error);
    assert.equal(valid.status, 0, valid.stderr.toString());
    assert.deepEqual(valid.stdout, assemblePanel(initial));
    assert.equal(valid.stderr.length, 0);

    writeFileSync(join(dir, "api-version.txt"), "1.0\n2.0\n");
    const invalid = spawnSync(process.execPath, [program], { timeout: 5000 });
    assert.ifError(invalid.error);
    assert.equal(invalid.status, 1);
    assert.equal(invalid.stdout.length, 0);
    assert.match(invalid.stderr.toString(), /api-version\.txt/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
