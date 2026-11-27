// Runs app.js against a minimal fake page.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const elements = {};
function element() {
  return {
    hidden: false, disabled: false, textContent: "", value: "", children: [], options: [],
    replaceChildren(...c) { this.children = c; }, append(...c) { this.children.push(...c); },
    prepend() {}, lastElementChild: null, dataset: {},
  };
}
const $ = (id) => (elements[id] ||= element());
const selectable = (id, values) => { $(id).options = values.map((value) => ({ value, disabled: false })); };
selectable("other-source", ["tab", "system", "off"]);
selectable("self-source", ["browser", "server", "off"]);

const sent = [];
let socket;
class WebSocket {
  static OPEN = 1;
  constructor() { this.readyState = 1; socket = this; }
  send(data) { sent.push(JSON.parse(data)); }
}
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../src/minutes/web/app.js"), "utf8"), {
  document: { getElementById: $, createElement: element }, location: { host: "x" },
  WebSocket, setTimeout() {}, Uint8Array, navigator: {},
});
const receive = (message) => socket.onmessage({ data: JSON.stringify(message) });
const devices = (supported, mine, theirs) => ({
  type: "devices", supported, reason: supported ? null : "使えません",
  default_self: mine, default_other: theirs,
  self: supported ? [{ id: "m", name: "Mic", default: true }] : [],
  other: supported ? [{ id: "a", name: "A", default: false }, { id: "b", name: "B", default: true }] : [],
});
const idle = { type: "status", state: "idle", queue_length: 0, queued_sec: 0 };

// default combination: system audio + browser microphone
receive(devices(true, "browser", "system"));
receive(idle);
assert.strictEqual($("other-source").value, "system");
assert.strictEqual($("self-source").value, "browser");
assert.strictEqual($("tab").hidden, true, "no tab picking with system audio");
assert.strictEqual($("mic").hidden, false);
assert.strictEqual($("other-device").hidden, false);
assert.strictEqual($("self-device").hidden, true);
assert.strictEqual($("system-note").hidden, false);
assert.strictEqual($("other-device").value, "", "empty value means the default device");
assert.strictEqual($("other-device").children.length, 3);
assert.strictEqual($("start").disabled, false, "system audio alone is enough to start");

$("start").onclick();
assert.deepStrictEqual(sent.map((m) => m.type), ["select_source", "start"]);
assert.deepStrictEqual(sent[0], {
  type: "select_source", self: "browser", other: "system", self_device_id: null, other_device_id: null });

// the user's choice survives a reconnect
$("other-source").value = "tab";
$("other-source").onchange();
assert.strictEqual($("tab").hidden, false);
assert.strictEqual($("system-note").hidden, true);
assert.strictEqual($("start").disabled, true, "nothing captured yet");
receive(devices(true, "browser", "system"));
assert.strictEqual($("other-source").value, "tab");
