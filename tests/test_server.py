import asyncio
import json
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

import aiohttp
import numpy as np
import pytest

from audio import silence, tone
from minutes import server
from minutes.config import Config
from minutes.pipeline import Transcript
from serve_for_test import Fake, loud, no_capture


class Gated:
    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()

    def transcribe(self, pcm):
        assert self.gate.wait(5)
        return Transcript(f"{len(pcm) // 16000}s")


@pytest.fixture
def transcriber():
    t = Gated()
    yield t
    t.gate.set()


@pytest.fixture
async def client(aiohttp_client, tmp_path, transcriber):
    return await aiohttp_client(server.create_app(
        Config(save_dir=tmp_path, save_audio=False, refine_after_meeting=False), transcriber, loud, no_capture))


def origin(client):
    return {"Origin": f"http://127.0.0.1:{client.port}"}


async def connect(client):
    return await client.ws_connect("/ws", headers=origin(client))


async def until(ws, kind, **match):
    async with asyncio.timeout(5):
        while True:
            message = await ws.receive_json()
            if message["type"] == kind and all(message[k] == v for k, v in match.items()):
                return message


def frame(channel, pcm):
    return bytes([channel]) + pcm.astype("<i2").tobytes()


def speech(sec):
    return np.concatenate([tone(sec), silence(1)])


def transcript(root):
    [folder] = root.iterdir()
    return [json.loads(l) for l in (folder / "transcript.jsonl").read_text("utf-8").splitlines()]


async def closed(root):
    """Wait until the server has finished writing the meeting."""
    async with asyncio.timeout(5):
        while not root.glob("*/transcript.md") or list(root.glob("*/transcript.md.tmp")):
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Origin": "http://127.0.0.1:1"},
    {"Origin": "null"},
    {},
])
async def test_websocket_from_another_page_is_refused(client, headers):
    with pytest.raises(aiohttp.WSServerHandshakeError) as error:
        await client.ws_connect("/ws", headers=headers)
    assert error.value.status == 403


async def test_other_host_name_is_refused(client):
    # a DNS name that resolves to 127.0.0.1 (rebinding)
    response = await client.get("/ws", headers={"Host": f"evil.example:{client.port}"})
    assert response.status == 403


async def test_localhost_is_accepted(client):
    ws = await client.ws_connect("/ws", headers={"Origin": f"http://localhost:{client.port}",
                                                 "Host": f"localhost:{client.port}"})
    await ws.close()


async def test_first_messages_give_defaults_and_state(client):
    ws = await connect(client)
    devices = await until(ws, "devices")
    # system audio is not implemented yet, so "other" falls back to the tab with a reason
    assert (devices["supported"], devices["default_self"], devices["default_other"]) == (False, "browser", "tab")
    assert devices["reason"]
    assert devices["merge_gap_sec"] == 3.0
    assert (await until(ws, "status"))["state"] == "idle"


def test_effective_sources():
    config = Config()
    assert server.effective_sources(config, True) == ("browser", "system", None)
    mine, theirs, reason = server.effective_sources(config, False)
    assert (mine, theirs) == ("browser", "tab") and reason
    off = Config(source_self="off", source_other="tab")
    assert server.effective_sources(off, False) == ("off", "tab", None)


async def test_audio_reaches_the_right_channel(client, tmp_path):
    ws = await connect(client)
    await ws.send_json({"type": "start"})
    await ws.send_bytes(frame(0, speech(1)))
    assert (await until(ws, "result"))["channel"] == "self"
    await ws.send_bytes(frame(1, speech(2)))
    assert (await until(ws, "result"))["channel"] == "other"
    await ws.send_json({"type": "end"})
    await until(ws, "status", state="idle")
    assert [r["speaker"] for r in transcript(tmp_path)] == ["self", "other"]


@pytest.mark.parametrize("send, code", [
    (lambda ws: ws.send_str("not json"), "bad_message"),
    (lambda ws: ws.send_str("[1]"), "bad_message"),
    (lambda ws: ws.send_json({"type": "dance"}), "bad_message"),
    (lambda ws: ws.send_bytes(b"\x07\x00\x00"), "bad_audio"),
    (lambda ws: ws.send_bytes(b"\x00\x00"), "bad_audio"),
    (lambda ws: ws.send_json({"type": "select_source", "self": "browser", "other": "system"}), "unsupported"),
])
async def test_bad_input_is_answered_and_the_connection_stays(client, send, code):
    ws = await connect(client)
    await send(ws)
    assert (await until(ws, "error"))["code"] == code
    await ws.send_json({"type": "list_devices"})
    await until(ws, "devices")


async def test_only_one_meeting_at_a_time(client, tmp_path):
    first, second = await connect(client), await connect(client)
    await first.send_json({"type": "start"})
    await until(first, "status", state="running")
    await second.send_json({"type": "start"})
    assert (await until(second, "error"))["code"] == "busy"
    await second.send_bytes(frame(0, speech(3)))     # ignored
    await second.send_json({"type": "end"})          # ignored
    await first.send_bytes(frame(1, speech(1)))
    assert (await until(first, "result"))["text"].startswith("1")
    await second.close()
    await first.send_json({"type": "pause"})
    await until(first, "status", state="paused")
    assert [r["speaker"] for r in transcript(tmp_path)] == ["other"]


async def test_disconnect_finishes_queued_audio_and_closes(client, tmp_path, transcriber):
    transcriber.gate.clear()
    ws = await connect(client)
    await ws.send_json({"type": "start"})
    await ws.send_bytes(frame(0, tone(2)))           # still speaking when the tab closes
    await ws.close()
    again = await connect(client)
    await until(again, "status", state="draining")
    await again.send_json({"type": "start"})
    assert (await until(again, "error"))["code"] == "busy"
    transcriber.gate.set()
    async with asyncio.timeout(5):
        while not list(tmp_path.glob("*/transcript.jsonl")) or not transcript(tmp_path):
            await asyncio.sleep(0.01)
    await again.send_json({"type": "start"})
    await until(again, "status", state="running")


async def test_lag_is_shown_as_a_warning(client, transcriber):
    transcriber.gate.clear()
    ws = await connect(client)
    await ws.send_json({"type": "start"})
    for _ in range(3):
        await ws.send_bytes(frame(0, speech(14)))
    warning = await until(ws, "warning")
    assert (warning["code"], warning["active"], warning["channel"]) == ("lagging", True, None)
    assert warning["message"]
    transcriber.gate.set()
    await until(ws, "warning", active=False)


def test_listens_on_loopback_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(server.web, "run_app", lambda app, **kwargs: seen.update(kwargs))
    server.run(object(), Config(port=1234))
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 1234)
    assert not hasattr(Config(), "host")


@pytest.mark.skipif(sys.platform != "linux", reason="uses POSIX signals and /proc")
async def test_ctrl_c_keeps_the_transcript(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = Path(__file__).with_name("serve_for_test.py")
    process = subprocess.Popen([sys.executable, str(script), str(tmp_path), str(port)])
    try:
        async with aiohttp.ClientSession() as session, asyncio.timeout(20):
            while True:
                try:
                    ws = await session.ws_connect(f"http://127.0.0.1:{port}/ws",
                                                  headers={"Origin": f"http://127.0.0.1:{port}"})
                    break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.1)
            listening = [line.split()[1] for table in ("/proc/net/tcp", "/proc/net/tcp6")
                         for line in Path(table).read_text().splitlines()[1:]
                         if line.split()[3] == "0A" and line.split()[1].endswith(f":{port:04X}")]
            assert listening == [f"0100007F:{port:04X}"]
            await ws.send_json({"type": "start"})
            await ws.send_bytes(frame(1, speech(1)))
            await until(ws, "result")
            process.send_signal(signal.SIGINT)
            while process.poll() is None:
                await ws.receive(timeout=5)
                await asyncio.sleep(0.05)
        assert process.returncode == 0
        assert [r["text"] for r in transcript(tmp_path)] == ["テスト"]
        [md] = tmp_path.glob("*/transcript.md")
        assert "相手: テスト" in md.read_text("utf-8")
    finally:
        process.kill()
