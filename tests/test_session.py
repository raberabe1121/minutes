import asyncio
import json

import numpy as np
import pytest

from audio import silence, tone
from minutes.config import Config
from minutes.pipeline import Pipeline, Result, Transcript
from minutes.session import Session

T0 = 1_000_000.0


class LengthTranscriber:
    def transcribe(self, pcm):
        return Transcript(f"{len(pcm) / 16000:.0f}s")


def loud():
    return lambda frame: 1.0 if np.abs(frame).max() > 0.01 else 0.0


@pytest.fixture
def parts(tmp_path):
    config = Config(save_dir=tmp_path / "chosen")
    events, holder = [], {}
    pipeline = Pipeline(LengthTranscriber(), config,
                        on_result=lambda r: holder["s"].handle_result(r),
                        on_status=lambda n, sec: holder["s"].handle_status(),
                        on_warning=lambda active: None, on_error=lambda message: None)
    holder["s"] = Session(config, pipeline, events.append, speech_prob_factory=loud)
    yield holder["s"], events, config
    pipeline.close()


def rows(config):
    [folder] = config.save_dir.iterdir()
    lines = (folder / "transcript.jsonl").read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines]


def states(events):
    found = [e["state"] for e in events if e["type"] == "status"]
    return [s for i, s in enumerate(found) if i == 0 or s != found[i - 1]]


async def test_one_channel_only_is_saved_under_configured_folder(parts):
    session, events, config = parts
    session.start()
    session.feed("other", np.concatenate([tone(1), silence(1)]), T0)
    await session.end()
    assert [r["speaker"] for r in rows(config)] == ["other"]
    [result] = [e for e in events if e["type"] == "result"]
    assert result["channel"] == "other" and result["started_at"] == T0
    assert set(result) == {"type", "channel", "started_at", "ended_at", "text", "processing_sec"}
    assert states(events) == ["running", "draining", "idle"]


async def test_dropped_text_is_saved_but_never_sent_to_the_page(parts):
    session, events, config = parts
    session.start()
    session.handle_result(Result("other", T0, T0 + 1, "", 0.1, [("english", "Thank you.")]))
    session.handle_result(Result("other", T0 + 2, T0 + 3, "本文", 0.1, [("stock_phrase", "定型文")]))
    await session.end()
    assert [e["text"] for e in events if e["type"] == "result"] == ["本文"]
    assert [(r["text"], r.get("dropped")) for r in rows(config)] == [
        ("Thank you.", "english"), ("本文", None), ("定型文", "stock_phrase")]


async def test_two_channels_keep_their_speaker(parts):
    session, _, config = parts
    session.start()
    session.feed("self", tone(1), T0)
    session.feed("other", tone(3), T0)
    await session.end()
    assert {(r["speaker"], r["text"]) for r in rows(config)} == {("self", "1s"), ("other", "3s")}


async def test_pause_keeps_earlier_speech_and_ignores_audio_while_paused(parts):
    session, events, config = parts
    session.start()
    session.feed("self", tone(1), T0)
    session.pause()
    session.feed("self", tone(5), T0 + 2)
    session.resume()
    session.feed("self", tone(2), T0 + 10)
    await session.end()
    assert [r["text"] for r in rows(config)] == ["1s", "2s"]
    assert states(events) == ["running", "paused", "running", "draining", "idle"]


async def test_audio_outside_a_meeting_is_ignored(parts):
    session, events, config = parts
    session.feed("self", tone(1), T0)
    await session.end()
    assert events == [] and not config.save_dir.exists()


async def test_second_start_is_refused_and_a_new_meeting_works_after_end(parts):
    session, _, config = parts
    session.start()
    with pytest.raises(RuntimeError):
        session.start()
    await session.end()
    session.start()
    await session.end()
    assert len(list(config.save_dir.iterdir())) == 2


async def test_abort_closes_files_without_waiting(parts):
    session, _, config = parts
    session.start()
    session.feed("self", np.concatenate([tone(1), silence(1)]), T0)
    session.abort()
    assert session.state == "idle"
    assert rows(config) == []


async def test_silent_source_closes_the_utterance_on_time(parts):
    # WASAPI loopback delivers nothing during silence; an ended browser source too
    session, events, config = parts
    session.start()
    session.feed("other", tone(1), T0)
    session.tick(T0 + 1.5)                       # too soon: may only be a hiccup
    assert session._pipeline.queue_length == 0
    session.tick(T0 + 2.1)
    assert session._pipeline.queue_length == 1
    session.tick(T0 + 5)
    session.feed("other", tone(2), T0 + 30)
    await session.end()
    assert [r["text"] for r in rows(config)] == ["1s", "2s"]
    assert [e["started_at"] for e in events if e["type"] == "result"] == [T0, T0 + 30]


async def test_tick_does_nothing_unless_running(parts):
    session, events, _ = parts
    session.tick(T0)
    session.start()
    session.pause()
    session.tick(T0 + 100)
    await session.end()


async def test_end_gives_the_folder_unless_the_program_is_stopping(parts):
    session, events, config = parts
    session.start()
    assert await session.end() == next(config.save_dir.iterdir())
    session.start()
    session.feed("self", tone(1), T0)
    ending = asyncio.create_task(session.end())
    await asyncio.sleep(0)
    session.abort()
    assert await ending is None  # some audio was never transcribed; nothing must start now
