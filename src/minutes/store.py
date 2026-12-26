"""One folder per meeting: transcript.jsonl, transcript.md and, if asked, the audio.

The wav files hold only what was captured: nothing marks a pause or a source that stopped
delivering. audio.jsonl tells when each stretch was captured, so that `minutes refine` can
give the time of every utterance. Its last line says that the meeting was closed.
"""
import json
import logging
import os
import wave
from datetime import datetime

from minutes import textrules
from minutes.config import Config
from minutes.vad import GAP_SEC, RATE

log = logging.getLogger(__name__)

_SPEAKER = {"self": "自分", "other": "相手"}


def _iso(timestamp):
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="milliseconds")


def _line(started_at, speaker, text):
    clock = datetime.fromtimestamp(started_at).strftime("%H:%M:%S")
    return f"- [{clock}] {_SPEAKER[speaker]}: {' '.join(text.split())}\n"


def jsonl_rows(result) -> str:
    """One line for the text and one for each dropped piece."""
    row = {"started_at": _iso(result.started_at), "ended_at": _iso(result.ended_at),
           "speaker": result.channel, "text": result.text,
           "processing_sec": round(result.processing_sec, 3)}
    rows = [row] if result.text else []
    # dropped text is kept here only, to check later that no real speech was lost
    rows += [{**row, "text": text, "dropped": reason} for reason, text in result.dropped]
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def markdown(rows, config: Config) -> str:
    """rows are (started_at, ended_at, speaker, text)."""
    if config.drop_fillers:  # before merging, so that a filler does not split a paragraph
        rows = [r for r in rows if not textrules.is_filler(r[3], config.fillers)]
    return "".join(_line(*p) for p in textrules.paragraphs(rows, config.merge_gap_sec))


class Store:
    def __init__(self, root, started_at: float, save_audio: bool, config: Config | None = None):
        name = datetime.fromtimestamp(started_at).strftime("%Y%m%d-%H%M%S")
        number = 1
        while True:
            folder = root / (name if number == 1 else f"{name}-{number}")
            try:
                folder.mkdir(parents=True)
                break
            except FileExistsError:
                number += 1
        self.folder = folder
        self._save_audio = save_audio
        self._audio = {}
        self._stretches = {}  # channel -> (capture time, offset) of the latest stretch
        self._config = config or Config()
        self._rows = []  # (started_at, ended_at, speaker, text)
        self._closed = False
        (folder / "transcript.jsonl").touch()
        (folder / "transcript.md").touch()

    def append(self, result) -> None:
        if self._closed:
            return
        # opened per result so that everything so far survives a crash
        self._write("transcript.jsonl", jsonl_rows(result), "a")
        if result.text:
            self._rows.append((result.started_at, result.ended_at, result.channel, result.text))
            self._write("transcript.md", _line(result.started_at, result.channel, result.text), "a")

    def append_audio(self, channel: str, pcm, captured_at: float) -> None:
        """captured_at is the time of the first sample of pcm."""
        if self._closed or not self._save_audio:
            return
        if channel not in self._audio:
            writer = wave.open(str(self.folder / f"{channel}.wav"), "wb")
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(RATE)
            self._audio[channel] = writer
        offset = self._audio[channel].tell()
        since = self._stretches.get(channel)
        # the same limit as the segmenter, so that the times agree with those of the meeting
        if since is None or captured_at - (since[0] + (offset - since[1]) / RATE) > GAP_SEC:
            self._stretches[channel] = (captured_at, offset)
            self._write("audio.jsonl", json.dumps(
                {"channel": channel, "offset": offset, "captured_at": captured_at}) + "\n", "a")
        self._audio[channel].writeframes(pcm.astype("<i2").tobytes())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for writer in self._audio.values():
            writer.close()
        if self._audio:
            self._write("audio.jsonl", json.dumps({"closed": True}) + "\n", "a")
        try:
            self._write("transcript.md.tmp", markdown(self._rows, self._config), "w")
            os.replace(self.folder / "transcript.md.tmp", self.folder / "transcript.md")
        except OSError:
            log.exception("could not rewrite transcript.md; it stays one line per utterance")

    def _write(self, name, text, mode):
        with open(self.folder / name, mode, encoding="utf-8", newline="\n") as f:
            f.write(text)
