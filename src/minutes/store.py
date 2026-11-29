"""One folder per meeting: transcript.jsonl, transcript.md and, if asked, the audio."""
import json
import logging
import os
import wave
from datetime import datetime

log = logging.getLogger(__name__)

_SPEAKER = {"self": "自分", "other": "相手"}


def _iso(timestamp):
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="milliseconds")


class Store:
    def __init__(self, root, started_at: float, save_audio: bool):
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
        self._lines = []  # (started_at, markdown line)
        self._closed = False
        (folder / "transcript.jsonl").touch()
        (folder / "transcript.md").touch()

    def append(self, result) -> None:
        if self._closed:
            return
        row = {"started_at": _iso(result.started_at), "ended_at": _iso(result.ended_at),
               "speaker": result.channel, "text": result.text,
               "processing_sec": round(result.processing_sec, 3)}
        clock = datetime.fromtimestamp(result.started_at).strftime("%H:%M:%S")
        line = f"- [{clock}] {_SPEAKER[result.channel]}: {' '.join(result.text.split())}\n"
        self._lines.append((result.started_at, line))
        # opened per result so that everything so far survives a crash
        self._write("transcript.jsonl", json.dumps(row, ensure_ascii=False) + "\n", "a")
        self._write("transcript.md", line, "a")

    def append_audio(self, channel: str, pcm) -> None:
        if self._closed or not self._save_audio:
            return
        if channel not in self._audio:
            writer = wave.open(str(self.folder / f"{channel}.wav"), "wb")
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            self._audio[channel] = writer
        self._audio[channel].writeframes(pcm.astype("<i2").tobytes())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for writer in self._audio.values():
            writer.close()
        try:
            self._write("transcript.md.tmp", "".join(line for _, line in sorted(self._lines)), "w")
            os.replace(self.folder / "transcript.md.tmp", self.folder / "transcript.md")
        except OSError:
            log.exception("could not sort transcript.md; it stays in completion order")

    def _write(self, name, text, mode):
        with open(self.folder / name, mode, encoding="utf-8", newline="\n") as f:
            f.write(text)
