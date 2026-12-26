"use strict";

const $ = (id) => document.getElementById(id);
const CHANNEL = { self: 0, other: 1 };
const NAME = { self: "自分", other: "相手" };
const BUTTON = { self: "mic", other: "tab" };
const STATES = { idle: "停止中", running: "文字起こし中", paused: "一時停止中", draining: "残りを処理中" };

const captures = {};   // channel -> { stream, context }
const SELECT = { self: "self-source", other: "other-source" };
const DEVICE = { self: "self-device", other: "other-device" };
const FROM_BROWSER = { self: "browser", other: "tab" };
const FROM_SERVER = { self: "server", other: "system" };
const SOURCE_NAME = { server: "サーバー側のマイク", system: "システムの音声" };
let chosen = false;    // the sources have been preselected once
let socket = null;
let state = "idle";
const results = [];    // this meeting's utterances, in the order the speech started
let mergeGap = 0;      // seconds, from the server

function show(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}

function update() {
  const open = socket !== null && socket.readyState === WebSocket.OPEN;
  const source = (channel) => $(SELECT[channel]).value;
  const anySource = Object.keys(CHANNEL).some((c) =>
    source(c) === FROM_SERVER[c] || (source(c) === FROM_BROWSER[c] && captures[c]));
  $("start").disabled = !(open && state === "idle" && anySource);
  $("pause").disabled = !(open && (state === "running" || state === "paused"));
  $("pause").textContent = state === "paused" ? "再開" : "一時停止";
  $("end").disabled = $("pause").disabled;
  for (const channel of Object.keys(CHANNEL)) {
    const server = source(channel) === FROM_SERVER[channel];
    $(BUTTON[channel]).hidden = source(channel) !== FROM_BROWSER[channel];
    $(DEVICE[channel]).hidden = !server;
    const use = server ? `${SOURCE_NAME[source(channel)]}(開始すると取り込みます)`
      : captures[channel] ? "取り込み中" : "未使用";
    $(BUTTON[channel] + "-state").textContent = `${NAME[channel]}:${use}`;
  }
  $("tab-note").hidden = source("other") !== "tab";
  $("system-note").hidden = source("other") !== "system";
}

function send(message) {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

function selectSources() {
  send({
    type: "select_source", self: $("self-source").value, other: $("other-source").value,
    self_device_id: $("self-device").value || null, other_device_id: $("other-device").value || null,
  });
}

function showDevices(message) {
  show("reason", message.reason);
  for (const channel of Object.keys(CHANNEL)) {
    const select = $(SELECT[channel]);
    for (const option of select.options) {
      if (option.value === FROM_SERVER[channel]) option.disabled = !message.supported;
    }
    if (!chosen) select.value = message["default_" + channel];
    const list = $(DEVICE[channel]);
    const previous = list.value;
    const usual = message[channel].find((d) => d.default);
    const options = [["", usual ? `既定(${usual.name})` : "既定の装置"],
      ...message[channel].map((d) => [d.id, d.name])];
    list.replaceChildren(...options.map(([value, text]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      return option;
    }));
    list.value = message[channel].some((d) => d.id === previous) ? previous : "";
  }
  chosen = true;
  mergeGap = message.merge_gap_sec || 0;
  update();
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
    addResult(message);
  } else if (message.type === "status") {
    if (state === "idle" && message.state === "running") {
      $("log").replaceChildren();
      results.length = 0;
      show("error", "");
    }
    state = message.state;
    const waiting = `順番待ち ${message.queue_length} 件(${Math.round(message.queued_sec)} 秒分)`;
    $("status").textContent = `${STATES[state]} / ${waiting}`;
    update();
  } else if (message.type === "warning" && message.code === "lagging") {
    show("lagging", message.active ? message.message : "");
  } else if (message.type === "devices") {
    showDevices(message);
  } else if (message.type === "warning" && message.code === "source_lost") {
    show("lost", message.message);
  } else if (message.type === "refine") {
    show("refine", message.message);
  } else if (message.type === "error") {
    show("error", message.message);
  }
}

// The same rule as transcript.md (textrules.py), except that fillers are shown here.
function paragraphs(list, gap) {
  const found = [];
  for (const r of list) {
    const last = found[found.length - 1];
    if (last && gap > 0 && last.channel === r.channel && r.started_at - last.ended_at <= gap) {
      const glue = /[。、？！]$/.test(last.text) && !/^[\x00-\x7f]/.test(r.text) ? "" : " ";
      last.text += glue + r.text;
      last.ended_at = Math.max(last.ended_at, r.ended_at);
    } else {
      found.push({ channel: r.channel, started_at: r.started_at, ended_at: r.ended_at, text: r.text });
    }
  }
  return found;
}

const keyOf = (p) => JSON.stringify([p.channel, p.started_at, p.text]);

function paragraphLine(p) {
  const line = document.createElement("div");
  line.className = `line ${p.channel}`;
  line.dataset.key = keyOf(p);
  const time = new Date(p.started_at * 1000).toLocaleTimeString("ja-JP", { hour12: false });
  for (const [cls, text] of [["time", time], ["who", NAME[p.channel]], ["text", p.text]]) {
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = text;
    line.append(span);
  }
  return line;
}

// Results arrive in the order they are finished, so a late one can split a paragraph.
// Lines before the first change are left alone, so that a selection in them survives.
function addResult(result) {
  let at = results.length;
  while (at > 0 && results[at - 1].started_at > result.started_at) at -= 1;
  results.splice(at, 0, result);
  const log = $("log");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
  const wanted = paragraphs(results, mergeGap);
  const shown = log.children;
  let same = 0;
  while (same < shown.length && same < wanted.length && shown[same].dataset.key === keyOf(wanted[same])) same += 1;
  while (shown.length > same) shown[shown.length - 1].remove();
  for (const p of wanted.slice(same)) log.append(paragraphLine(p));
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
$("start").onclick = () => {
  show("lost", "");
  selectSources();
  send({ type: "start" });
};
for (const channel of Object.keys(CHANNEL)) {
  $(SELECT[channel]).onchange = () => {
    if ($(SELECT[channel]).value !== FROM_BROWSER[channel]) stopCapture(channel);
    selectSources();
    update();
  };
  $(DEVICE[channel]).onchange = selectSources;
}
$("pause").onclick = () => send({ type: state === "paused" ? "resume" : "pause" });
$("end").onclick = () => send({ type: "end" });
connect();
update();
