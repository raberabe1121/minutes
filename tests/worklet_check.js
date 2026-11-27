// Runs the AudioWorklet processor outside the browser.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const posted = [];
let Processor;
const context = {
  AudioWorkletProcessor: class { constructor() { this.port = { postMessage: (b) => posted.push(b) }; } },
  registerProcessor: (name, cls) => { assert.strictEqual(name, "pcm"); Processor = cls; },
  Int16Array,
};
const source = fs.readFileSync(path.join(__dirname, "../src/minutes/web/worklet.js"), "utf8");
vm.runInNewContext(source, context);

const processor = new Processor();
const input = new Float32Array(128);
input[0] = 1.5; input[1] = -1.5; input[2] = 0.5;
for (let i = 0; i < 125; i++) {           // 125 * 128 = 16000 samples = 1 s
  assert.strictEqual(processor.process([[i === 0 ? input : new Float32Array(128)]]), true);
}
assert.strictEqual(posted.length, 10);
const chunks = posted.map((b) => new Int16Array(b));
assert.ok(chunks.every((c) => c.length === 1600));
assert.deepStrictEqual(Array.from(chunks[0].slice(0, 4)), [32767, -32768, 16383, 0]);
assert.strictEqual(processor.process([[]]), true);   // no input connected
