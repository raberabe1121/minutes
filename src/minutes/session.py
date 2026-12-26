"""The state of one meeting: idle, running, paused, draining. Use from the event loop only."""
import time
from pathlib import Path

from minutes.store import Store
from minutes.vad import Segmenter, SileroSpeechProb

CHANNELS = ("self", "other")
_QUIET_SEC = 1.0  # shorter delivery gaps are treated as hiccups


class Session:
    def __init__(self, config, pipeline, on_event, speech_prob_factory=SileroSpeechProb):
        self.state = "idle"
        self._config = config
        self._pipeline = pipeline
        self._on_event = on_event
        self._factory = speech_prob_factory
        self._store = None
        self._segmenters = {}

    def start(self) -> None:
        if self.state != "idle":
            raise RuntimeError("a meeting is already open")
        self._segmenters = {c: Segmenter(c, self._config, self._factory()) for c in CHANNELS}
        self._store = Store(self._config.save_dir, time.time(), self._config.save_audio, self._config)
        self._set("running")

    def feed(self, channel: str, pcm, captured_at: float) -> None:
        if self.state != "running":
            return
        self._store.append_audio(channel, pcm, captured_at)
        self._submit(self._segmenters[channel].feed(pcm, captured_at))

    def tick(self, now: float) -> None:
        """Close utterances of sources that stopped delivering (silent loopback, ended share)."""
        if self.state != "running":
            return
        quiet = max(self._config.close_silence_sec, _QUIET_SEC)
        for segmenter in self._segmenters.values():
            end = segmenter.data_end
            if end is not None and now - end >= quiet:
                self._submit(segmenter.flush())

    def pause(self) -> None:
        if self.state == "running":
            self._flush()
            self._set("paused")

    def resume(self) -> None:
        if self.state == "paused":
            self._set("running")

    async def end(self) -> Path | None:
        """Returns the folder of the meeting, or None if it was not closed here (see abort)."""
        if self.state not in ("running", "paused"):
            return None
        folder = self._store.folder
        self._flush()
        self._set("draining")
        await self._pipeline.drain()
        if self._store is None:
            return None
        self._close()
        return folder

    def abort(self) -> None:
        """Close the files now; queued audio is not transcribed."""
        if self.state != "idle":
            self._pipeline.discard()
            self._close()

    def handle_result(self, result) -> None:
        if self._store is None:
            return
        self._store.append(result)
        if not result.text:
            return  # everything was dropped: nothing to show
        self._on_event({"type": "result", "channel": result.channel, "started_at": result.started_at,
                        "ended_at": result.ended_at, "text": result.text,
                        "processing_sec": result.processing_sec})

    def handle_status(self) -> None:
        self._on_event(self.status())

    def status(self) -> dict:
        return {"type": "status", "state": self.state, "queue_length": self._pipeline.queue_length,
                "queued_sec": self._pipeline.queued_sec}

    def _flush(self):
        for segmenter in self._segmenters.values():
            self._submit(segmenter.flush())

    def _submit(self, utterances):
        for utterance in utterances:
            self._pipeline.submit(utterance)

    def _close(self):
        if self._store is not None:
            self._store.close()
            self._store = None
            self._set("idle")

    def _set(self, state):
        self.state = state
        self.handle_status()
