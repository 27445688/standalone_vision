import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import test from "node:test";

// The real inline application runs with only the DOM, socket, and timer boundaries replaced.
function consolePage() {
  class Element {
    value = ""; dataset = {}; textContent = ""; listeners = {};
    addEventListener(type, callback) { this.listeners[type] = callback; }
    setAttribute() {} focus() {} append() {} appendChild() {} replaceChildren() {}
    querySelectorAll() { return []; }
  }
  const elements = new Map();
  const element = selector => {
    if (!elements.has(selector)) elements.set(selector, new Element());
    return elements.get(selector);
  };
  const intervals = new Map();
  let timer = 0;
  class Socket {
    static OPEN = 1; static CLOSING = 2;
    static instances = [];
    readyState = 0; listeners = {}; sent = [];
    constructor(url) { this.url = url; Socket.instances.push(this); }
    addEventListener(type, callback) { this.listeners[type] = callback; }
    emit(type, data = {}) {
      if (type === "open") this.readyState = 1;
      if (type === "close") this.readyState = 3;
      this.listeners[type]?.(data);
    }
    send(text) { this.sent.push(JSON.parse(text)); }
    close() { this.readyState = 2; }
  }
  const html = fs.readFileSync(new URL("../web/vision_room_console.html", import.meta.url), "utf8");
  const context = {
    document: { querySelector: element, createElement: () => new Element(), createDocumentFragment: () => new Element() },
    window: { addEventListener() {} }, localStorage: { getItem() { return null; }, setItem() {} },
    WebSocket: Socket, Blob, ArrayBuffer,
    setTimeout: () => ++timer, clearTimeout() {},
    setInterval: callback => { intervals.set(++timer, callback); return timer; },
    clearInterval: id => intervals.delete(id), requestAnimationFrame() {},
  };
  vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  const connect = () => element("#connect-button").listeners.click();
  connect();
  const old = Socket.instances[0];
  old.emit("open");
  connect();
  const current = Socket.instances[2];
  current.emit("open");
  return { old, current, intervals, element };
}

test("late close from replaced socket preserves current heartbeat", () => {
  const { old, current, intervals } = consolePage();
  old.emit("close", { code: 1000 });
  for (const callback of intervals.values()) callback();
  assert.equal(current.sent.filter(message => message.type === "PING").length, 1);
});

test("late welcome from replaced socket cannot subscribe current connection", () => {
  const { old, current } = consolePage();
  old.emit("message", { data: JSON.stringify({ type: "WELCOME" }) });
  assert.equal(current.sent.length, 0);
  current.emit("message", { data: JSON.stringify({ type: "WELCOME" }) });
  assert.equal(current.sent.filter(message => message.type === "SUBSCRIBE").length, 1);
});

test("late error and open cannot change current status or heartbeat", () => {
  const { old, intervals, element } = consolePage();
  const heartbeat = [...intervals.keys()];
  old.emit("error");
  assert.equal(element("#main-status").dataset.state, "connected");
  old.emit("open");
  assert.deepEqual([...intervals.keys()], heartbeat);
});
