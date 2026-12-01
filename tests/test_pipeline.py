import asyncio
import threading

import numpy as np
import pytest

from minutes.config import Config
from minutes.pipeline import Pipeline, Transcript
from minutes.vad import Utterance


class GatedTranscriber:
    """Slow on demand: each call waits until the test opens the gate."""

    def __init__(self):
        self.gate = threading.Event()
        self.threads = set()

    def transcribe(self, pcm):
        assert self.gate.wait(5)
        self.threads.add(threading.get_ident())
        if pcm[0] == -1:
            raise RuntimeError("boom")
        if pcm[0] == -2:
            return Transcript("", [("avg_logprob", "捨てた文")])
        return Transcript("" if pcm[0] == 0 else f"text{pcm[0]}")


def utterance(channel, number, sec=12.0):
    return Utterance(channel, float(number), number + sec, np.full(int(sec * 16000), number, dtype=np.int16))


@pytest.fixture
def events():
    return {"result": [], "status": [], "warning": [], "error": []}


@pytest.fixture
def transcriber():
    return GatedTranscriber()


@pytest.fixture
def pipeline(transcriber, events):
    p = Pipeline(transcriber, Config(),
                 on_result=events["result"].append,
                 on_status=lambda length, sec: events["status"].append((length, sec)),
                 on_warning=events["warning"].append,
                 on_error=events["error"].append)
    yield p
    transcriber.gate.set()
    p.close()


async def test_backlog_queues_everything_and_warns_once(pipeline, transcriber, events):
    for n in range(1, 6):
        pipeline.submit(utterance("self" if n % 2 else "other", n))
    assert (pipeline.queue_length, pipeline.queued_sec) == (5, 60.0)
    assert events["warning"] == [True]          # once, when it passed 30 s
    assert events["status"][-1] == (5, 60.0)

    transcriber.gate.set()
    await pipeline.drain()
    assert (pipeline.queue_length, pipeline.queued_sec) == (0, 0.0)
    assert events["warning"] == [True, False]   # cleared after catching up
    assert [(r.channel, r.text) for r in events["result"]] == [
        ("self", "text1"), ("other", "text2"), ("self", "text3"), ("other", "text4"), ("self", "text5")]
    assert events["status"][-1] == (0, 0.0)
    assert all(r.processing_sec >= 0 and r.ended_at == r.started_at + 12 for r in events["result"])


async def test_one_thread_that_is_not_the_loop(pipeline, transcriber):
    transcriber.gate.set()
    for n in range(1, 4):
        pipeline.submit(utterance("self", n, 1))
    await pipeline.drain()
    assert len(transcriber.threads) == 1 and threading.get_ident() not in transcriber.threads


async def test_failure_is_reported_and_later_items_continue(pipeline, transcriber, events):
    transcriber.gate.set()
    pipeline.submit(utterance("self", -1, 1))
    pipeline.submit(utterance("other", 7, 1))
    await pipeline.drain()
    assert [r.text for r in events["result"]] == ["text7"]
    assert len(events["error"]) == 1 and "boom" in events["error"][0]


async def test_empty_text_is_not_reported(pipeline, transcriber, events):
    transcriber.gate.set()
    pipeline.submit(utterance("self", 0, 1))
    await pipeline.drain()
    assert events["result"] == [] and pipeline.queue_length == 0


async def test_a_result_with_only_dropped_text_is_reported_for_the_record(pipeline, transcriber, events):
    transcriber.gate.set()
    pipeline.submit(utterance("self", -2, 1))
    await pipeline.drain()
    [result] = events["result"]
    assert (result.text, result.dropped) == ("", [("avg_logprob", "捨てた文")])


async def test_discard_drops_pending_items(pipeline, transcriber, events):
    for n in range(1, 4):
        pipeline.submit(utterance("self", n))
    await asyncio.sleep(0.05)
    pipeline.discard()
    assert (pipeline.queue_length, pipeline.queued_sec) == (0, 0.0)
    transcriber.gate.set()
    await pipeline.drain()
    assert events["result"] == []
