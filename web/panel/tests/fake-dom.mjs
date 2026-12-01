/* Minimal DOM used only by panel tests: elements, attributes, simple selectors,
 * delegated events and focus. It implements the surface panel.js uses, nothing
 * more, so a test failure here is a panel failure rather than a stub nicety. */

export class FakeNode {
  constructor(document, tagName) {
    this.ownerDocument = document;
    this.tagName = tagName.toUpperCase();
    this.attributes = Object.create(null);
    this.children = [];
    this.parent = null;
    this.handlers = Object.create(null);
    this.text = "";
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.selected = false;
    this.value = "";
    this.placeholder = "";
    this.focused = false;
  }

  get id() {
    return this.attributes.id || "";
  }

  set id(value) {
    this.attributes.id = value;
  }

  get firstChild() {
    return this.children[0] || null;
  }

  get isConnected() {
    let node = this;
    while (node.parent) {
      node = node.parent;
    }
    return node === this.ownerDocument.root;
  }

  get textContent() {
    return this.text + this.children.map((child) => child.textContent).join("");
  }

  set textContent(value) {
    this.text = value === undefined || value === null ? "" : String(value);
    this.children.forEach((child) => { child.parent = null; });
    this.children = [];
  }

  appendChild(child) {
    child.parent = this;
    this.children.push(child);
    if (child.tagName === "OPTION" && child.selected && this.tagName === "SELECT") {
      this.value = child.value;
    }
    return child;
  }

  removeChild(child) {
    const index = this.children.indexOf(child);
    if (index >= 0) {
      this.children.splice(index, 1);
      child.parent = null;
    }
    return child;
  }

  remove() {
    if (this.parent) {
      this.parent.removeChild(this);
    }
  }

  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === "id") {
      this.id = String(value);
    }
    if (name === "value") {
      this.value = String(value);
    }
  }

  getAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, name)
      ? this.attributes[name] : null;
  }

  hasAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, name);
  }

  removeAttribute(name) {
    delete this.attributes[name];
  }

  addEventListener(type, handler) {
    (this.handlers[type] || (this.handlers[type] = [])).push(handler);
  }

  focus() {
    this.focused = true;
    this.ownerDocument.activeElement = this;
  }

  matches(selector) {
    return selector.split(",").some((part) => matchesSimple(this, part.trim()));
  }

  closest(selector) {
    let node = this;
    while (node && node !== this.ownerDocument) {
      if (node.matches(selector)) {
        return node;
      }
      node = node.parent;
    }
    return null;
  }

  querySelector(selector) {
    return querySelectorAll(this, selector)[0] || null;
  }

  querySelectorAll(selector) {
    return querySelectorAll(this, selector);
  }

  descendants() {
    const out = [];
    const walk = (node) => {
      node.children.forEach((child) => {
        out.push(child);
        walk(child);
      });
    };
    walk(this);
    return out;
  }
}

function matchesSimple(node, selector) {
  if (!selector) {
    return false;
  }
  if (selector.startsWith("#")) {
    return node.id === selector.slice(1);
  }
  if (selector.startsWith(".")) {
    return node.className.split(/\s+/).includes(selector.slice(1));
  }
  const attribute = selector.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (attribute) {
    if (!node.hasAttribute(attribute[1])) {
      return false;
    }
    return attribute[2] === undefined || node.getAttribute(attribute[1]) === attribute[2];
  }
  const compound = selector.match(/^([a-zA-Z][a-zA-Z0-9-]*)(\[[^\]]+\])$/);
  if (compound) {
    return node.tagName === compound[1].toUpperCase() && matchesSimple(node, compound[2]);
  }
  const descendant = selector.match(/^([^ ]+)\s+([^ ]+)$/);
  if (descendant) {
    const parent = node.parent;
    return parent !== null && matchesSimple(node, descendant[2]) && parent.closest(descendant[1]) !== null;
  }
  return node.tagName === selector.toUpperCase();
}

function querySelectorAll(root, selector) {
  return root.descendants().filter((node) => node.matches(selector));
}

export class FakeDocument {
  constructor() {
    this.readyState = "complete";
    this.handlers = Object.create(null);
    this.activeElement = null;
    this.root = new FakeNode(this, "html");
    this.body = new FakeNode(this, "body");
    this.root.appendChild(this.body);
  }

  createElement(tagName) {
    return new FakeNode(this, tagName);
  }

  getElementById(id) {
    const all = [this.root, this.body, ...this.root.descendants()];
    return all.find((node) => node.id === id) || null;
  }

  querySelector(selector) {
    const all = [this.root, ...this.root.descendants()];
    return all.find((node) => node.matches(selector)) || null;
  }

  querySelectorAll(selector) {
    const all = [this.root, ...this.root.descendants()];
    return all.filter((node) => node.matches(selector));
  }

  addEventListener(type, handler) {
    (this.handlers[type] || (this.handlers[type] = [])).push(handler);
  }
}

export function dispatch(node, type, extra) {
  let current = node;
  const event = Object.assign({
    type,
    target: node,
    preventDefault() {},
    stopPropagation() {}
  }, extra || {});
  while (current) {
    const handlers = current.handlers[type] || [];
    handlers.slice().forEach((handler) => handler(event));
    current = current.parent;
  }
  return event;
}

export function findByText(doc, text) {
  const all = [doc.root, ...doc.root.descendants()];
  return all.filter((node) => node.textContent === text);
}
