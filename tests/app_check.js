// Runs app.js against a minimal fake page.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const elements = {};
function element() {
  return {
    hidden: false, disabled: false, textContent: "", value: "", children: [], options: [],
    replaceChildren(...c) { this.children.length = 0; this.append(...c); },
    append(...c) { for (const child of c) { child.parent = this; this.children.push(child); } },
    remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); },
    dataset: {},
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

// one paragraph per speaker; results arrive in completion order, not in speaking order
receive({ ...devices(true, "browser", "system"), merge_gap_sec: 3 });
const result = (channel, start, end, text) =>
  receive({ type: "result", channel, started_at: start, ended_at: end, text });
const shown = () => $("log").children.map((line) => [line.children[1].textContent, line.children[2].textContent]);
result("self", 10, 12, "まず。");
result("self", 14, 15, "次に");
result("self", 30, 31, "別の話");
assert.deepStrictEqual(shown(), [["自分", "まず。次に"], ["自分", "別の話"]]);
const first = $("log").children[0];
result("self", 32, 33, "です");
assert.deepStrictEqual(shown(), [["自分", "まず。次に"], ["自分", "別の話 です"]]);
assert.strictEqual($("log").children[0], first, "unchanged paragraphs are not rebuilt");
result("other", 12.5, 13, "質問");  // finished late, spoken between the two: splits the paragraph
assert.deepStrictEqual(shown(), [["自分", "まず。"], ["相手", "質問"], ["自分", "次に"], ["自分", "別の話 です"]]);

// a new meeting starts with an empty log
receive({ ...idle, state: "running" });
assert.strictEqual($("log").children.length, 0);
result("other", 100, 101, "新しい会議");
assert.deepStrictEqual(shown(), [["相手", "新しい会議"]]);

// 0 turns merging off
receive(idle);
receive({ ...devices(true, "browser", "system"), merge_gap_sec: 0 });
receive({ ...idle, state: "running" });
result("self", 1, 2, "a");
result("self", 2, 3, "b");
assert.strictEqual($("log").children.length, 2);

// refining after a meeting, also while the next one is already open
receive({ type: "refine", state: "running", message: "清書しています" });
assert.strictEqual($("refine").textContent, "清書しています");
assert.strictEqual($("refine").hidden, false);
