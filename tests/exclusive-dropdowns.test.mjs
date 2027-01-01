import assert from "node:assert/strict";
import test from "node:test";
import { bindExclusiveDropdowns } from "../static/js/utils/exclusive-dropdowns.mjs";

function setup() {
  const documentListeners = new Map();
  const rootListeners = new Map();
  const groups = [];
  const documentRef = {
    addEventListener: (name, handler) => documentListeners.set(name, [...(documentListeners.get(name) || []), handler]),
  };
  const root = {
    addEventListener: (name, handler) => rootListeners.set(name, [...(rootListeners.get(name) || []), handler]),
    querySelectorAll: () => groups,
    contains: (target) => groups.some((group) => group.contains(target)),
  };
  function group() {
    const trigger = { focused: false, focus() { this.focused = true; } };
    const item = {};
    const value = {
      open: false,
      trigger,
      contains: (target) => target === trigger || target === item,
      querySelector: () => trigger,
    };
    trigger.closest = (selector) => selector === ".group" ? value
      : selector === "[data-exclusive-dropdown-trigger]" ? trigger : null;
    groups.push(value);
    return { value, trigger, item };
  }
  const click = (target) => {
    const event = { target, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    for (const handler of rootListeners.get("click") || []) handler(event);
    for (const handler of documentListeners.get("click") || []) handler(event);
    return event;
  };
  const keydown = (key) => {
    const event = { key, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    for (const handler of documentListeners.get("keydown") || []) handler(event);
    return event;
  };
  return { root, documentRef, group, click, keydown, documentListeners, rootListeners };
}

test("exclusive dropdowns open one group, toggle the active group closed, and bind listeners once", () => {
  const ui = setup();
  const first = ui.group();
  const second = ui.group();
  bindExclusiveDropdowns(ui.root, ui.documentRef, ".group");
  bindExclusiveDropdowns(ui.root, ui.documentRef, ".group");
  assert.equal(ui.rootListeners.get("click").length, 1);
  assert.equal(ui.documentListeners.get("click").length, 1);
  assert.equal(ui.documentListeners.get("keydown").length, 1);
  assert.equal(ui.click(first.trigger).defaultPrevented, true);
  assert.equal(first.value.open, true);
  ui.click(second.trigger);
  assert.equal(first.value.open, false);
  assert.equal(second.value.open, true);
  ui.click(second.trigger);
  assert.equal(second.value.open, false);
});

test("outside click and Escape close dropdowns; Escape restores trigger focus", () => {
  const ui = setup();
  const { value, trigger, item } = ui.group();
  bindExclusiveDropdowns(ui.root, ui.documentRef, ".group");
  ui.click(trigger);
  ui.click(item);
  assert.equal(value.open, true, "clicks within the active menu stay open");
  const escape = ui.keydown("Escape");
  assert.equal(escape.defaultPrevented, true);
  assert.equal(value.open, false);
  assert.equal(trigger.focused, true);
  ui.click(trigger);
  ui.click({});
  assert.equal(value.open, false);
});
