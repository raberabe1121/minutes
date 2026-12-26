"""Server-side sources: WebSocket -> capture -> transcript."""
import asyncio
import json
import threading
import time

import pytest

from audio import tone
from minutes import server
from minutes.capture.base import Device
from minutes.config import Config
from minutes.pipeline import Transcript
from serve_for_test import loud
from test_server import connect, until


class Fake:
    def transcribe(self, pcm):
        return Transcript(f"{len(pcm) / 16000:.0f}s")


class FakeCapture:
    def __init__(self, log):
        self.log = log

    def supported(self):
        return True, None

    def list_devices(self, kind):
        return [Device(f"{kind}-1", f"{kind} one", True)]

    def start(self, kind, device_id, on_pcm, on_lost):
        if device_id == "broken":
            raise OSError("cannot open")
        self.kind, self.on_pcm, self.on_lost = kind, on_pcm, on_lost
        self.log.append(("start", kind, device_id))
        self.log.sources[kind] = self

    def stop(self):
        if hasattr(self, "kind"):
            self.log.append(("stop", self.kind))

    def play(self, sec):
        """Deliver audio from another thread, as a real device does."""
        thread = threading.Thread(target=self.on_pcm, args=(tone(sec), time.time() - sec))
        thread.start()
        thread.join()


class Log(list):
    def __init__(self):
        super().__init__()
        self.sources = {}


@pytest.fixture
def log():
    return Log()


@pytest.fixture
async def client(aiohttp_client, tmp_path, log):
    app = server.create_app(Config(save_dir=tmp_path, save_audio=False, refine_after_meeting=False),
                            Fake(), loud, lambda: FakeCapture(log))
    return await aiohttp_client(app)


def select(ws, mine, theirs, **ids):
    return ws.send_json({"type": "select_source", "self": mine, "other": theirs,
                         "self_device_id": ids.get("self_id"), "other_device_id": ids.get("other_id")})


async def test_defaults_are_system_and_browser_and_devices_are_listed(client):
    ws = await connect(client)
    devices = await until(ws, "devices")
    assert (devices["default_self"], devices["default_other"], devices["reason"]) == ("browser", "system", None)
    assert devices["other"] == [{"id": "loopback-1", "name": "loopback one", "default": True}]
    assert devices["self"] == [{"id": "mic-1", "name": "mic one", "default": True}]


async def test_capture_runs_only_during_a_meeting(client, log, tmp_path):
    ws = await connect(client)
    assert log == []
    await ws.send_json({"type": "start"})           # default combination
    await until(ws, "status", state="running")
    assert log == [("start", "loopback", None)]
    log.sources["loopback"].play(2)
    result = await until(ws, "result")               # closed by the timer, no more data comes
    assert (result["channel"], result["text"]) == ("other", "2s")
    await ws.send_json({"type": "end"})
    await until(ws, "status", state="idle")
    assert log[-1] == ("stop", "loopback")


async def test_server_microphone_is_self_and_browser_audio_for_server_channel_is_ignored(client, log, tmp_path):
    ws = await connect(client)
    await select(ws, "server", "system", self_id="mic-1")
    await ws.send_json({"type": "start"})
    await until(ws, "status", state="running")
    assert ("start", "mic", "mic-1") in log
    await ws.send_bytes(b"\x01" + tone(5).astype("<i2").tobytes())  # "other" comes from the system
    log.sources["mic"].play(1)
    log.sources["loopback"].play(3)
    await ws.send_json({"type": "end"})
    await until(ws, "status", state="idle")
    [folder] = tmp_path.iterdir()
    rows = [json.loads(l) for l in (folder / "transcript.jsonl").read_text("utf-8").splitlines()]
    assert {(r["speaker"], r["text"]) for r in rows} == {("self", "1s"), ("other", "3s")}


async def test_lost_device_warns_and_the_other_channel_continues(client, log):
    ws = await connect(client)
    await select(ws, "server", "system")
    await ws.send_json({"type": "start"})
    await until(ws, "status", state="running")
    threading.Thread(target=log.sources["loopback"].on_lost).start()
    warning = await until(ws, "warning")
    assert (warning["code"], warning["channel"], warning["active"]) == ("source_lost", "other", True)
    log.sources["mic"].play(1)
    assert (await until(ws, "result"))["channel"] == "self"


async def test_device_that_cannot_open_does_not_start_a_meeting(client, log):
    ws = await connect(client)
    await select(ws, "server", "system", other_id="broken")
    await ws.send_json({"type": "start"})
    assert (await until(ws, "error"))["code"] == "capture"
    await until(ws, "status", state="idle")
    assert log.count(("stop", "mic")) >= log.count(("start", "mic", None))


async def test_changing_source_during_a_meeting_restarts_capture(client, log):
    ws = await connect(client)
    await ws.send_json({"type": "start"})
    await until(ws, "status", state="running")
    await select(ws, "browser", "system", other_id="loopback-1")
    await ws.send_json({"type": "list_devices"})
    await until(ws, "devices")
    assert log[-2:] == [("stop", "loopback"), ("start", "loopback", "loopback-1")]


async def test_disconnect_stops_capture(client, log):
    ws = await connect(client)
    await ws.send_json({"type": "start"})
    await until(ws, "status", state="running")
    await ws.close()
    async with asyncio.timeout(2):
        while ("stop", "loopback") not in log:
            await asyncio.sleep(0.01)
