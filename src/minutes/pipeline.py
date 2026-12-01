"""One unbounded queue and one inference thread, shared by both channels."""
import asyncio
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import NamedTuple

log = logging.getLogger(__name__)


class Transcript(NamedTuple):
    """What the transcriber returns for one utterance."""
    text: str
    dropped: list = []  # (reason, text) of segments left out; never changed in place


@dataclass
class Result:
    channel: str
    started_at: float
    ended_at: float
    text: str
    processing_sec: float
    dropped: list = field(default_factory=list)


class Pipeline:
    """Use from the event loop only; the callbacks are called on it."""

    def __init__(self, transcriber, config, on_result, on_status, on_warning, on_error):
        self._transcriber = transcriber
        self._warn_on, self._warn_off = config.warn_on_sec, config.warn_off_sec
        self._on_result, self._on_status = on_result, on_status
        self._on_warning, self._on_error = on_warning, on_error
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcribe")
        self._queue = deque()  # the first item is the one being processed
        self._worker = None
        self._lagging = False

    @property
    def queue_length(self) -> int:
        return len(self._queue)

    @property
    def queued_sec(self) -> float:
        return float(sum(len(u.pcm) for u in self._queue)) / 16000

    def submit(self, utterance) -> None:
        self._queue.append(utterance)
        self._changed()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(self._run())

    async def drain(self) -> None:
        while self._worker is not None and not self._worker.done():
            await asyncio.wait([self._worker])

    def discard(self) -> None:
        """Drop everything not yet written (the program is stopping)."""
        if self._worker is not None:
            self._worker.cancel()
        self._queue.clear()
        self._changed()

    def close(self) -> None:
        self.discard()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _changed(self) -> None:
        self._on_status(self.queue_length, self.queued_sec)
        lagging = (self.queued_sec >= self._warn_off if self._lagging
                   else self.queued_sec > self._warn_on)
        if lagging != self._lagging:
            self._lagging = lagging
            self._on_warning(lagging)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while self._queue:
            utterance = self._queue[0]
            started = time.monotonic()
            try:
                text, dropped = await loop.run_in_executor(
                    self._executor, self._transcriber.transcribe, utterance.pcm)
                if text or dropped:
                    self._on_result(Result(utterance.channel, utterance.started_at, utterance.ended_at,
                                           text, time.monotonic() - started, dropped))
            except Exception as error:
                log.exception("transcription failed")
                self._on_error(f"文字起こしに失敗しました: {error}")
            self._queue.popleft()
            self._changed()
