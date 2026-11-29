// Turns the (already 16 kHz mono) audio into 100 ms int16 chunks.
class Pcm extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Int16Array(1600);
    this.used = 0;
  }

  process(inputs) {
    for (const value of inputs[0][0] || []) {
      const v = Math.max(-1, Math.min(1, value));
      this.chunk[this.used++] = v < 0 ? v * 32768 : v * 32767;
      if (this.used === this.chunk.length) {
        this.port.postMessage(this.chunk.slice().buffer);
        this.used = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm", Pcm);
