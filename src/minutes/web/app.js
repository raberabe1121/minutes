"use strict";

const $ = (id) => document.getElementById(id);
const CHANNEL = { self: 0, other: 1 };
const NAME = { self: "自分", other: "相手" };
const BUTTON = { self: "mic", other: "tab" };
const STATES = { idle: "停止中", running: "文字起こし中", paused: "一時停止中", draining: "残りを処理中" };

const captures = {};   // channel -> { stream, context }
let socket = null;
let state = "idle";

function show(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}

function update() {
  const open = socket !== null && socket.readyState === WebSocket.OPEN;
  const anySource = Object.keys(captures).length > 0;
  $("start").disabled = !(open && state === "idle" && anySource);
  $("pause").disabled = !(open && (state === "running" || state === "paused"));
  $("pause").textContent = state === "paused" ? "再開" : "一時停止";
  $("end").disabled = $("pause").disabled;
  for (const channel of Object.keys(CHANNEL)) {
    $(BUTTON[channel] + "-state").textContent = `${NAME[channel]}:${captures[channel] ? "取り込み中" : "未使用"}`;
  }
}

function send(message) {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

function connect() {
  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.onopen = update;
  socket.onmessage = (event) => receive(JSON.parse(event.data));
  socket.onclose = () => {
    state = "idle";
    $("status").textContent = "サーバーに接続できません。再接続しています…";
    update();
    setTimeout(connect, 2000);
  };
}

function receive(message) {
  if (message.type === "result") {
    addLine(message);
  } else if (message.type === "status") {
    if (state === "idle" && message.state === "running") {
      $("log").replaceChildren();
      show("error", "");
    }
    state = message.state;
    const waiting = `順番待ち ${message.queue_length} 件(${Math.round(message.queued_sec)} 秒分)`;
    $("status").textContent = `${STATES[state]} / ${waiting}`;
    update();
  } else if (message.type === "warning" && message.code === "lagging") {
    show("lagging", message.active ? message.message : "");
  } else if (message.type === "devices") {
    show("reason", message.reason);
  } else if (message.type === "error") {
    show("error", message.message);
  }
}

// Lines are kept in the order the speech started, which is not the order results arrive.
function addLine(result) {
  const log = $("log");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
  const line = document.createElement("div");
  line.className = `line ${result.channel}`;
  line.dataset.start = result.started_at;
  const time = new Date(result.started_at * 1000).toLocaleTimeString("ja-JP", { hour12: false });
  for (const [cls, text] of [["time", time], ["who", NAME[result.channel]], ["text", result.text]]) {
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = text;
    line.append(span);
  }
  let after = log.lastElementChild;
  while (after && Number(after.dataset.start) > result.started_at) after = after.previousElementSibling;
  if (after) after.after(line);
  else log.prepend(line);
  if (atBottom) log.scrollTop = log.scrollHeight;
}

function stopCapture(channel) {
  const capture = captures[channel];
  if (!capture) return;
  delete captures[channel];
  capture.stream.getTracks().forEach((track) => track.stop());
  capture.context.close();
  update();
}

async function startCapture(channel, stream) {
  stopCapture(channel);
  // 16 kHz context: the browser does the resampling.
  const context = new AudioContext({ sampleRate: 16000 });
  try {
    await context.audioWorklet.addModule("/static/worklet.js");
    const node = new AudioWorkletNode(context, "pcm", {
      numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit",
    });
    node.port.onmessage = (event) => {
      if (state !== "running" || socket.readyState !== WebSocket.OPEN) return;
      const data = new Uint8Array(1 + event.data.byteLength);
      data[0] = CHANNEL[channel];
      data.set(new Uint8Array(event.data), 1);
      socket.send(data);
    };
    // Not connected to the speakers: the meeting tab keeps playing by itself.
    context.createMediaStreamSource(new MediaStream(stream.getAudioTracks())).connect(node);
    await context.resume();
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    context.close();
    throw error;
  }
  captures[channel] = { stream, context };
  // "stop sharing" or an unplugged device; the other channel keeps going
  for (const track of stream.getTracks()) {
    track.addEventListener("ended", () => {
      if (captures[channel] && captures[channel].stream === stream) {
        stopCapture(channel);
        show("lost", `${NAME[channel]}の音声の取り込みが止まりました。もう一度ボタンを押してください。`);
      }
    });
  }
  show("lost", "");
  show("error", "");
  update();
}

async function useTab() {
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {
        suppressLocalAudioPlayback: false,
        echoCancellation: false, noiseSuppression: false, autoGainControl: false,
      },
    });
    if (stream.getAudioTracks().length === 0) {
      stream.getTracks().forEach((track) => track.stop());
      show("error", "音声が共有されていません。タブを選び直して「タブの音声も共有する」を入れてください。");
      return;
    }
    await startCapture("other", stream);
  } catch (error) {
    show("error", `タブの音声を取り込めません: ${error.message}`);
  }
}

async function useMic() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    await startCapture("self", stream);
  } catch (error) {
    show("error", `マイクを使えません: ${error.message}`);
  }
}

$("tab").onclick = useTab;
$("mic").onclick = useMic;
$("start").onclick = () => send({ type: "start" });
$("pause").onclick = () => send({ type: state === "paused" ? "resume" : "pause" });
$("end").onclick = () => send({ type: "end" });
connect();
update();
