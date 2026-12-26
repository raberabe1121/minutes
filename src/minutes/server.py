"""HTTP and WebSocket on 127.0.0.1. Owns the event loop, the pipeline and the session."""
import asyncio
import json
import logging
import time
from pathlib import Path

import numpy as np
from aiohttp import WSCloseCode, WSMsgType, web

from minutes import capture
from minutes.autorefine import AutoRefine, refine_command
from minutes.pipeline import Pipeline
from minutes.session import CHANNELS, Session
from minutes.vad import SileroSpeechProb

log = logging.getLogger(__name__)

HOST = "127.0.0.1"  # not configurable: audio and text never leave this PC
_NAMES = (HOST, "localhost")
_TICK_SEC = 0.2
_BROWSER = {"self": "browser", "other": "tab"}   # the source that sends over the WebSocket
_SERVER = {"self": ("server", "mic"), "other": ("system", "loopback")}
WEB = Path(__file__).with_name("web")
# frame-ancestors: another site must not lay this page under a click of its own
_HEADERS = {"Content-Security-Policy": "default-src 'self'; img-src data:; frame-ancestors 'none'",
            "Cache-Control": "no-cache"}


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
        self.sources = {}      # channel -> "browser" | "server" | "tab" | "system" | "off"
        self.device_ids = {}   # channel -> device id or None (default)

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

    def __init__(self, config, transcriber, speech_prob_factory, capture_factory, command):
        self.config = config
        self.capture_factory = capture_factory
        self.captures = []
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
        self.refiner = AutoRefine(command, self._to_all) if config.refine_after_meeting else None

    def _to_owner(self, message):
        if self.owner is not None:
            self.owner.send(message)

    def _to_all(self, message):
        for client in self.clients:  # the page that held the meeting may be closed
            client.send(message)

    def _lagging(self, active):
        self._to_owner({"type": "warning", "code": "lagging", "active": active, "channel": None,
                        "message": "文字起こしが音声に追いついていません。音声は順番待ちになっています。"})

    def devices(self):
        source = self.capture_factory()
        supported, why = source.supported()
        mine, theirs, reason = effective_sources(self.config, supported)
        listed = {}
        for channel, kind in (("self", "mic"), ("other", "loopback")):
            try:
                listed[channel] = [vars(d) for d in source.list_devices(kind)] if supported else []
            except (OSError, LookupError):
                log.exception("could not list devices")
                listed[channel] = []
        return {"type": "devices", "supported": supported,
                "reason": f"{reason}({why})" if reason else None,
                "default_self": mine, "default_other": theirs,
                "merge_gap_sec": self.config.merge_gap_sec, **listed}

    def new_client(self, ws):
        client = _Client(ws)
        supported = self.capture_factory().supported()[0]
        mine, theirs, _ = effective_sources(self.config, supported)
        client.sources = {"self": mine, "other": theirs}
        return client

    def start_captures(self) -> bool:
        """Record on the server only while a meeting is open."""
        loop = asyncio.get_running_loop()

        def from_thread(callback, *args):
            if not loop.is_closed():
                loop.call_soon_threadsafe(callback, *args)

        for channel, (wanted, kind) in _SERVER.items():
            if self.owner.sources[channel] != wanted:
                continue
            source = self.capture_factory()
            try:
                source.start(
                    kind, self.owner.device_ids.get(channel),
                    lambda pcm, at, c=channel: from_thread(self.session.feed, c, pcm, at),
                    lambda c=channel, s=source: from_thread(self._lost, c, s))
            except (OSError, LookupError) as error:
                log.exception("could not start capture")
                self.owner.error("capture", f"音声を取り込めません: {error}")
                self.stop_captures()
                return False
            self.captures.append(source)
        return True

    def stop_captures(self):
        captures, self.captures = self.captures, []
        for source in captures:
            source.stop()

    def _lost(self, channel, source):
        if source in self.captures:
            name = "自分" if channel == "self" else "相手"
            self._to_owner({"type": "warning", "code": "source_lost", "active": True, "channel": channel,
                            "message": f"{name}の装置から音声を取れなくなりました。装置を選び直してください。"})

    async def tick(self):
        while True:
            await asyncio.sleep(_TICK_SEC)
            try:
                self.session.tick(time.time())
            except Exception:
                log.exception("tick failed")

    def end(self):
        self.stop_captures()
        task = asyncio.create_task(self._end())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _end(self):
        folder = await self.session.end()
        if self.refiner is not None and self.session.state == "idle":
            self.refiner.release()
            if folder is not None:
                self.refiner.add(folder)

    def command(self, client, text):
        try:
            message = json.loads(text)
            kind = message["type"]
        except (ValueError, TypeError, KeyError):
            return client.error("bad_message", "メッセージを解釈できません。")
        if kind == "list_devices":
            client.send(self.devices())
        elif kind == "select_source":
            self._select(client, message)
        elif kind == "start":
            self._start(client)
        elif kind in ("pause", "resume", "end"):
            if client is self.owner:
                self.end() if kind == "end" else getattr(self.session, kind)()
        else:
            client.error("bad_message", f"不明な操作です: {kind}")

    def _select(self, client, message):
        mine, theirs = message.get("self"), message.get("other")
        if mine not in ("browser", "server", "off") or theirs not in ("tab", "system", "off"):
            return client.error("bad_message", "取り込み方の指定が違います。")
        if (mine == "server" or theirs == "system") and not self.capture_factory().supported()[0]:
            return client.error("unsupported", "サーバー側の音声の取り込みは、この環境では使えません。")
        client.sources = {"self": mine, "other": theirs}
        client.device_ids = {"self": message.get("self_device_id"), "other": message.get("other_device_id")}
        if client is self.owner and self.session.state in ("running", "paused"):
            self.stop_captures()
            self.start_captures()

    def _start(self, client):
        if self.session.state != "idle":
            return client.error("busy", "別の会議が開いています(終了の処理中を含みます)。")
        self.owner = client
        try:
            self.session.start()
        except OSError as error:
            log.exception("could not start")
            return client.error("save", f"保存先を作れません: {error}")
        if self.refiner is not None:
            self.refiner.hold()
        if not self.start_captures():
            self.end()

    def audio(self, client, data):
        if len(data) < 1 or data[0] >= len(CHANNELS) or len(data) % 2 != 1:
            return client.error("bad_audio", "音声のデータの形式が違います。")
        channel = CHANNELS[data[0]]
        if client is self.owner and client.sources[channel] == _BROWSER[channel]:
            pcm = np.frombuffer(data, dtype="<i2", offset=1)
            self.session.feed(channel, pcm, time.time() - len(pcm) / 16000)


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
    client = meetings.new_client(ws)
    meetings.clients.add(client)
    client.send(meetings.devices())
    client.send(meetings.session.status())
    if meetings.refiner is not None and meetings.refiner.last is not None:
        client.send(meetings.refiner.last)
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


async def _ticker(app):
    task = asyncio.create_task(app[MEETINGS].tick())
    yield
    task.cancel()


async def _shutdown(app):
    meetings = app[MEETINGS]
    meetings.stop_captures()
    meetings.session.abort()  # close the files with what has been written so far
    for client in list(meetings.clients):
        await client.ws.close(code=WSCloseCode.GOING_AWAY)


async def _cleanup(app):
    if app[MEETINGS].refiner is not None:
        await app[MEETINGS].refiner.close()
    app[MEETINGS].pipeline.close()


def create_app(config, transcriber, speech_prob_factory=SileroSpeechProb,
               capture_factory=capture.create, command=refine_command(None)) -> web.Application:
    app = web.Application(middlewares=[_local_only])
    app[MEETINGS] = _Meetings(config, transcriber, speech_prob_factory, capture_factory, command)
    app.router.add_get("/ws", _websocket)
    app.router.add_get("/", _index)
    app.router.add_static("/static/", WEB)
    app.on_response_prepare.append(_headers)
    app.cleanup_ctx.append(_ticker)
    app.on_shutdown.append(_shutdown)
    app.on_cleanup.append(_cleanup)
    return app


def run(app, config) -> None:
    web.run_app(app, host=HOST, port=config.port, print=None)


def serve(config, has_cuda: bool, config_path=None) -> None:
    from minutes.transcribe import Transcriber

    transcriber = Transcriber(config, has_cuda)
    log.info("%s / %s / %s / CPU スレッド %d", transcriber.device, transcriber.model,
             transcriber.compute_type, config.cpu_threads)
    if config.save_audio:
        log.info("会議の音声を保存します: %s(%s)", config.save_dir,
                 "清書が成功すると消します" if config.refine_after_meeting and config.delete_audio_after_refine
                 else "自動では消しません")
    app = create_app(config, transcriber, command=refine_command(config_path))
    log.info("ブラウザで http://%s:%d を開いてください(終了は Ctrl+C)", HOST, config.port)
    run(app, config)
