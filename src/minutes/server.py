"""HTTP and WebSocket on 127.0.0.1. Owns the event loop, the pipeline and the session."""
import asyncio
import json
import logging
import time
from pathlib import Path

import numpy as np
from aiohttp import WSCloseCode, WSMsgType, web

from minutes.pipeline import Pipeline
from minutes.session import CHANNELS, Session
from minutes.vad import SileroSpeechProb

log = logging.getLogger(__name__)

HOST = "127.0.0.1"  # not configurable: audio and text never leave this PC
_NAMES = (HOST, "localhost")
WEB = Path(__file__).with_name("web")
_HEADERS = {"Content-Security-Policy": "default-src 'self'; img-src data:", "Cache-Control": "no-cache"}


def effective_sources(config, capture_supported: bool) -> tuple[str, str, str | None]:
    """The sources to preselect: (self, other, why they differ from the configuration)."""
    mine, theirs = config.source_self, config.source_other
    if capture_supported or (mine != "server" and theirs != "system"):
        return mine, theirs, None
    return ("browser" if mine == "server" else mine, "tab" if theirs == "system" else theirs,
            "システムの音声はこの環境では使えないため、ブラウザから取り込みます。")


class _Client:
    """One WebSocket. Messages are queued so that callbacks can send them in order."""

    def __init__(self, ws):
        self.ws = ws
        self._queue = asyncio.Queue()
        self.sender = asyncio.create_task(self._send())

    def send(self, message: dict) -> None:
        self._queue.put_nowait(message)

    def error(self, code: str, message: str) -> None:
        self.send({"type": "error", "code": code, "message": message})

    async def _send(self):
        while True:
            message = await self._queue.get()
            try:
                await self.ws.send_json(message)
            except ConnectionError:
                return


class _Meetings:
    """The single session and the client that owns the open meeting."""

    def __init__(self, config, transcriber, speech_prob_factory):
        self.config = config
        self.owner = None
        self.clients = set()
        self.tasks = set()
        self.pipeline = Pipeline(
            transcriber, config,
            on_result=lambda result: self.session.handle_result(result),
            on_status=lambda length, sec: self.session.handle_status(),
            on_warning=self._lagging,
            on_error=lambda message: self._to_owner(
                {"type": "error", "code": "transcribe", "message": message}))
        self.session = Session(config, self.pipeline, self._to_owner, speech_prob_factory)

    def _to_owner(self, message):
        if self.owner is not None:
            self.owner.send(message)

    def _lagging(self, active):
        self._to_owner({"type": "warning", "code": "lagging", "active": active, "channel": None,
                        "message": "文字起こしが音声に追いついていません。音声は順番待ちになっています。"})

    def devices(self):
        mine, theirs, reason = effective_sources(self.config, False)
        return {"type": "devices", "supported": False, "reason": reason,
                "default_self": mine, "default_other": theirs, "self": [], "other": []}

    def end(self):
        task = asyncio.create_task(self.session.end())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def command(self, client, text):
        try:
            message = json.loads(text)
            kind = message["type"]
        except (ValueError, TypeError, KeyError):
            return client.error("bad_message", "メッセージを解釈できません。")
        if kind == "list_devices":
            client.send(self.devices())
        elif kind == "select_source":
            if message.get("self") == "server" or message.get("other") == "system":
                client.error("unsupported", "サーバー側の音声の取り込みは、この環境では使えません。")
        elif kind == "start":
            self._start(client)
        elif kind in ("pause", "resume", "end"):
            if client is self.owner:
                self.end() if kind == "end" else getattr(self.session, kind)()
        else:
            client.error("bad_message", f"不明な操作です: {kind}")

    def _start(self, client):
        if self.session.state != "idle":
            return client.error("busy", "別の会議が開いています(終了の処理中を含みます)。")
        self.owner = client
        try:
            self.session.start()
        except OSError as error:
            log.exception("could not start")
            client.error("save", f"保存先を作れません: {error}")

    def audio(self, client, data):
        if len(data) < 1 or data[0] >= len(CHANNELS) or len(data) % 2 != 1:
            return client.error("bad_audio", "音声のデータの形式が違います。")
        if client is self.owner:
            pcm = np.frombuffer(data, dtype="<i2", offset=1)
            self.session.feed(CHANNELS[data[0]], pcm, time.time() - len(pcm) / 16000)


MEETINGS = web.AppKey("meetings", _Meetings)


@web.middleware
async def _local_only(request, handler):
    """Any web page can reach 127.0.0.1, so accept only our own page."""
    port = request.transport.get_extra_info("sockname")[1]
    hosts = {f"{name}:{port}" for name in _NAMES}
    origin = request.headers.get("Origin")
    allowed = request.host in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})
    if request.path == "/ws" and origin is None:
        allowed = False
    if not allowed:
        raise web.HTTPForbidden()
    return await handler(request)


async def _websocket(request):
    meetings = request.app[MEETINGS]
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    client = _Client(ws)
    meetings.clients.add(client)
    client.send(meetings.devices())
    client.send(meetings.session.status())
    try:
        async for message in ws:
            if message.type == WSMsgType.TEXT:
                meetings.command(client, message.data)
            elif message.type == WSMsgType.BINARY:
                meetings.audio(client, message.data)
    finally:
        meetings.clients.discard(client)
        client.sender.cancel()
        if meetings.owner is client:
            meetings.owner = None
            meetings.end()
    return ws


async def _index(request):
    return web.FileResponse(WEB / "index.html")


async def _headers(request, response):
    response.headers.update(_HEADERS)


async def _shutdown(app):
    meetings = app[MEETINGS]
    meetings.session.abort()  # close the files with what has been written so far
    for client in list(meetings.clients):
        await client.ws.close(code=WSCloseCode.GOING_AWAY)


async def _cleanup(app):
    app[MEETINGS].pipeline.close()


def create_app(config, transcriber, speech_prob_factory=SileroSpeechProb) -> web.Application:
    app = web.Application(middlewares=[_local_only])
    app[MEETINGS] = _Meetings(config, transcriber, speech_prob_factory)
    app.router.add_get("/ws", _websocket)
    app.router.add_get("/", _index)
    app.router.add_static("/static/", WEB)
    app.on_response_prepare.append(_headers)
    app.on_shutdown.append(_shutdown)
    app.on_cleanup.append(_cleanup)
    return app


def run(app, config) -> None:
    web.run_app(app, host=HOST, port=config.port, print=None)


def serve(config, has_cuda: bool) -> None:
    from minutes.transcribe import Transcriber

    transcriber = Transcriber(config, has_cuda)
    log.info("%s / %s / %s", transcriber.device, transcriber.model, transcriber.compute_type)
    app = create_app(config, transcriber)
    log.info("ブラウザで http://%s:%d を開いてください(終了は Ctrl+C)", HOST, config.port)
    run(app, config)
