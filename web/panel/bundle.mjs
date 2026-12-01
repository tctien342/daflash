// Offline-only assembler for the checked-in split Panel template (API-07).
import { readFileSync, realpathSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { TextDecoder } from "node:util";

const API_MARKER = "<!-- daflash-bundle:api -->";
const STYLE_SLOT = '<!-- daflash-bundle:style -->\n<link rel="stylesheet" href="/panel/panel.css">';
const SCRIPT_SLOT = '<!-- daflash-bundle:script -->\n<script src="/panel/panel.js" defer></script>';

// Reject code points whose HTML preprocessing would change the inline bytes.
// Return validated text only for inspection; use the original asset buffers.
function utf8(bytes, name) {
  if (!Buffer.isBuffer(bytes) || bytes.length === 0
      || bytes.includes(0) || bytes.includes(13)
      || bytes.indexOf(Buffer.from([0xef, 0xbb, 0xbf])) !== -1) {
    throw new Error(name + " must be nonempty UTF-8 with LF, no NUL or BOM");
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new Error(name + " is not UTF-8");
  }
}

export function parseApiVersion(bytes) {
  const source = utf8(bytes, "api-version.txt");
  const match = /^([1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})\n$/.exec(source);
  if (!match || match[0] !== source || Number(match[1]) > 65535 || Number(match[2]) > 65535) {
    throw new Error("api-version.txt must be one canonical ASCII major.minor line (u16, major > 0)");
  }
  return match[1] + "." + match[2];
}

function splitTemplate(html) {
  // This is a deliberately narrow recipe for our source template, not an
  // override validator. Match exact wrapper and slot lines before splicing.
  const start = '<!doctype html>\n<html lang="en">\n<head>\n';
  const boundary = "</head>\n<body>\n";
  const end = "</body>\n</html>\n";
  const slots = API_MARKER + "\n" + STYLE_SLOT + "\n" + SCRIPT_SLOT + "\n";
  const open = html.indexOf(boundary);
  if (!html.startsWith(start) || !html.endsWith(end) || open < start.length) {
    throw new Error("missing or invalid template document wrapper");
  }
  const head = html.slice(start.length, open);
  const body = html.slice(open + boundary.length, -end.length);
  const tags = Array.from(html.matchAll(/<\/?(?:html|head|title|body)(?=[\s/>])/gi), ([tag]) => tag);
  if (tags.join(",") !== "<html,<head,<title,</title,</head,<body,</body,</html"
      || (html.match(/daflash-bundle:/gi) || []).length !== 3 || !head.endsWith(slots)) {
    throw new Error("ambiguous template wrapper, title or bundle slots");
  }
  const header = head.slice(0, -slots.length);
  // The controlled head has three passive metadata tags and a single text
  // title. Everything else is supplied by the assembler.
  const passive = '<meta charset="utf-8">\n'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    + '<meta name="color-scheme" content="light dark">\n';
  if (!header.startsWith(passive) || !/^<title>[^<>\n]+<\/title>\n$/.test(header.slice(passive.length))
      || !header.endsWith("</title>\n")) {
    throw new Error("ambiguous title or non-template metadata");
  }
  checkBody(body);
  return { head: start + header, body: boundary + body, end };
}

function checkBody(body) {
  // This small input language excludes comments, raw-text elements, foreign
  // content, unquoted attributes and resource loads. It is not an HTML parser
  // for operator documents. Extend it deliberately if the split template changes.
  const elements = new Set("a div header p h1 dl dt dd span section h2 form label input button main nav ul footer".split(" "));
  const stack = [];
  for (const chunk of body.split("<").slice(1)) {
    const tag = /^(\/?)([a-z][a-z0-9]*)([^<>]*)>/.exec(chunk);
    if (!tag || !elements.has(tag[2])) {
      throw new Error("non-template markup in template body");
    }
    const [, closing, name, tail] = tag;
    if (closing) {
      if (tail !== "" || stack.pop() !== name) {
        throw new Error("unbalanced template body");
      }
      continue;
    }
    const attrs = new Set();
    let rest = tail;
    while (rest.trim() !== "") {
      const attr = /^\s+([a-z][a-z0-9-]*)(?:="([^"<>]*)")?/.exec(rest);
      if (!attr || attrs.has(attr[1])) {
        throw new Error("ambiguous attribute in template body");
      }
      const [, key, value] = attr;
      const allowed = value === undefined ? /^(?:required|disabled|hidden)$/.test(key)
        : key === "href" ? /^#[a-z][a-z0-9-]*$/.test(value)
          : /^(?:id|class|role|for|type|autocomplete|spellcheck|aria-[a-z-]+|data-[a-z-]+)$/.test(key);
      if (!allowed) {
        throw new Error("non-template attribute in template body");
      }
      attrs.add(key);
      rest = rest.slice(attr[0].length);
    }
    if (name !== "input") {
      stack.push(name);
    }
  }
  if (body.trim() === "" || stack.length !== 0) {
    throw new Error("unbalanced template body");
  }
}

export function assemblePanel({ html, css, js, apiVersion }) {
  const version = parseApiVersion(apiVersion);
  const template = splitTemplate(utf8(html, "index.html"));
  if (/<\/?style\b/i.test(utf8(css, "panel.css"))) {
    throw new Error("ambiguous HTML raw-text delimiter in panel.css");
  }
  if (/<\/?script\b|<!--|-->/i.test(utf8(js, "panel.js"))) {
    throw new Error("ambiguous HTML script delimiter in panel.js");
  }
  return Buffer.concat([
    Buffer.from(template.head + '<meta name="daflash-panel-api" content="' + version + '">\n<style>'),
    css,
    Buffer.from("</style>\n" + template.body + "<script>"),
    js,
    Buffer.from("</script>\n" + template.end),
  ]);
}

function cli() {
  try {
    if (process.argv.length !== 2) {
      throw new Error("usage: node web/panel/bundle.mjs > panel.html");
    }
    const read = (name) => readFileSync(new URL(name, import.meta.url));
    const output = assemblePanel({
      html: read("index.html"),
      css: read("panel.css"),
      js: read("panel.js"),
      apiVersion: read("api-version.txt"),
    });
    writeFileSync(1, output);
  } catch (error) {
    process.stderr.write("panel bundle: " + error.message + "\n");
    process.exitCode = 1;
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli();
}
