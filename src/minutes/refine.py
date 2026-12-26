"""Transcribe a finished meeting again from its saved audio, with a larger model.

Whisper spends as much time on two seconds as on thirty, so the utterances of a channel are
packed into windows of up to 30 seconds. The meeting's own transcript is never changed.
"""
import json
import logging
import os
import time
import wave
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from minutes import config as cfg
from minutes.pipeline import Result
from minutes.store import jsonl_rows, markdown
from minutes.textrules import letters
from minutes.vad import RATE, Segmenter, SileroSpeechProb

log = logging.getLogger(__name__)

WINDOW_SEC = 30      # what the model takes at once
_JOIN_SEC = 0.5      # silence put between two utterances in a window
_CHANNELS = ("self", "other")
# these scores belong to the whole window, not to the utterance they are found on
_WINDOW_REASONS = ("no_speech_prob", "avg_logprob")


class RefineError(Exception):
    """The message is for the user."""


@dataclass
class Outcome:
    path: Path
    audio_deleted: bool
    kept_because: str | None = None  # why the audio was kept although it should be deleted


def model_config(config: cfg.Config) -> cfg.Config:
    """The meeting's model settings do not apply to the larger model."""
    return replace(config, model=config.refine_model, model_path=None, compute_type=None)


def segmenter_config(config: cfg.Config) -> cfg.Config:
    """Nobody waits for the text here, so speech is cut only where a window ends."""
    return replace(config, max_utterance_sec=WINDOW_SEC)


def _gap(before, after) -> int:
    """Samples of silence between two utterances: none where one long utterance was cut."""
    return round(min(max(after.started_at - before.ended_at, 0), _JOIN_SEC) * RATE)


def windows(utterances):
    """Pack one channel's utterances, in order, into lists that fit one window."""
    window, size = [], 0
    for utterance in utterances:
        added = len(utterance.pcm) + (_gap(window[-1], utterance) if window else 0)
        if window and size + added > WINDOW_SEC * RATE:
            yield window
            window, size, added = [], 0, len(utterance.pcm)
        window.append(utterance)
        size += added
    if window:
        yield window


def join(window) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The audio of a window, and where each utterance is in it (seconds)."""
    pieces, bounds, at = [], [], 0
    for i, utterance in enumerate(window):
        if i:
            gap = _gap(window[i - 1], utterance)
            pieces.append(np.zeros(gap, dtype=np.int16))
            at += gap
        pieces.append(utterance.pcm)
        bounds.append((at / RATE, (at + len(utterance.pcm)) / RATE))
        at += len(utterance.pcm)
    return np.concatenate(pieces), bounds


def transcribe(utterances, transcriber):
    """Yield a Result for each utterance of one channel."""
    for window in windows(utterances):
        started = time.monotonic()
        found = transcriber.transcribe_parts(*join(window))
        spent = time.monotonic() - started
        for utterance, transcript in zip(window, found, strict=True):
            lost = not transcript.text and (
                not transcript.dropped or any(r in _WINDOW_REASONS for r, _ in transcript.dropped))
            if lost and len(window) > 1:
                # judge it by itself, as during a meeting: the audio may be deleted afterwards
                started = time.monotonic()
                transcript = transcriber.transcribe(utterance.pcm)
                spent = time.monotonic() - started
            yield Result(utterance.channel, utterance.started_at, utterance.ended_at,
                         transcript.text, spent, transcript.dropped)


def check(folder: Path) -> tuple[dict, bool]:
    """The stretches of each channel, (offset, capture time), and whether the meeting was closed."""
    try:
        lines = (folder / "audio.jsonl").read_text("utf-8").splitlines()
    except FileNotFoundError:
        raise RefineError(f"保存した音声がありません: {folder}\n"
                          "清書するには、会議の前に設定で save_audio = true にしてください。") from None
    stretches, closed = {}, False
    for row in map(json.loads, lines):
        if "closed" in row:
            closed = True
        else:
            stretches.setdefault(row["channel"], []).append((row["offset"], row["captured_at"]))
    for channel in stretches:
        if not (folder / f"{channel}.wav").is_file():
            raise RefineError(f"音声のファイルがありません: {folder / channel}.wav")
    return stretches, closed


def _utterances(path, channel, stretches, config, speech_prob):
    """Cut the audio of one channel again, reading it little by little."""
    segmenter = Segmenter(channel, config, speech_prob())
    ends = [offset for offset, _ in stretches[1:]] + [None]
    with wave.open(str(path)) as audio:
        reported = time.monotonic()
        for (offset, captured_at), end in zip(stretches, ends):
            end = audio.getnframes() if end is None else end
            for at in range(offset, end, RATE):
                pcm = np.frombuffer(audio.readframes(min(RATE, end - at)), dtype="<i2")
                yield from segmenter.feed(pcm, captured_at + (at - offset) / RATE)
                if time.monotonic() - reported > 30:
                    reported = time.monotonic()
                    log.info("%s: %d / %d 分", path.name, at // RATE // 60,
                             audio.getnframes() // RATE // 60)
    yield from segmenter.flush()


def _length_during_meeting(folder) -> int:
    lines = (folder / "transcript.jsonl").read_text("utf-8").splitlines()
    return sum(len(letters(r["text"])) for r in map(json.loads, lines) if "dropped" not in r)


def refine(folder: Path, config: cfg.Config, transcriber, speech_prob=SileroSpeechProb) -> Outcome:
    """Write transcript.refined.md and .jsonl, then delete the audio if so set.

    Any error leaves the folder as it was: files are replaced only when all text is ready.
    """
    stretches, closed = check(folder)
    results = []
    for channel in _CHANNELS:
        if channel in stretches:
            results += transcribe(
                _utterances(folder / f"{channel}.wav", channel, stretches[channel],
                            segmenter_config(config), speech_prob), transcriber)
    results.sort(key=lambda r: r.started_at)
    rows = [(r.started_at, r.ended_at, r.channel, r.text) for r in results if r.text]
    texts = {"transcript.refined.jsonl": "".join(map(jsonl_rows, results)),
             "transcript.refined.md": markdown(rows, config)}
    try:
        for name, text in texts.items():
            with open(folder / f"{name}.tmp", "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())  # the audio is deleted next: this must be on disk
        for name in texts:
            os.replace(folder / f"{name}.tmp", folder / name)
    finally:
        for name in texts:
            if (folder / f"{name}.tmp").exists():
                (folder / f"{name}.tmp").unlink()
    path = folder / "transcript.refined.md"
    if not config.delete_audio_after_refine:
        return Outcome(path, False)
    if not closed:
        return Outcome(path, False, "会議が「終了」で閉じられていません(まだ続いているか、途中で止まった記録です)。")
    if sum(len(letters(r[3])) for r in rows) * 2 < _length_during_meeting(folder):
        return Outcome(path, False, "清書の文字が、会議中の記録の半分より少ないためです。内容を確かめてください。")
    try:
        # the list of stretches last: without it, a file left behind would go unnoticed
        for name in [f"{channel}.wav" for channel in stretches] + ["audio.jsonl"]:
            (folder / name).unlink()
    except OSError as error:
        return Outcome(path, False, f"消せませんでした({error})。手で消してください。")
    return Outcome(path, True)
