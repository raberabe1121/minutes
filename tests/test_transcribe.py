import socket
from types import SimpleNamespace as Segment

import numpy as np
import pytest

from audio import RATE, fixture_wav
from minutes import config as cfg
from minutes.offline import apply_offline_env
from minutes.transcribe import Transcriber, join_segments


def test_segments_judged_as_silence_are_dropped():
    segments = [Segment(text=" こんにちは。", no_speech_prob=0.1),
                Segment(text="ご視聴ありがとうございました", no_speech_prob=0.9),
                Segment(text=" またね。 ", no_speech_prob=0.5),
                Segment(text="  ", no_speech_prob=0.0)]
    assert join_segments(segments) == "こんにちは。またね。"


@pytest.fixture(scope="module")
def real():
    apply_offline_env()
    config = cfg.Config()
    has_cuda = cfg.probe_cuda()
    _, model, _ = cfg.resolve_model(config, has_cuda)
    if cfg.find_model(config, model) is None:
        pytest.skip(f"モデルがありません: {model}")
    patch = pytest.MonkeyPatch()
    def no_network(*args, **kwargs):
        raise AssertionError("network access")
    patch.setattr(socket.socket, "connect", no_network)  # loading must not need it
    yield Transcriber(config, has_cuda)
    patch.undo()


@pytest.mark.model
@pytest.mark.parametrize("level", [0, 50, 500, 5000])
def test_noise_gives_no_text(real, level):
    noise = (level * np.random.default_rng(0).standard_normal(RATE * 3)).astype(np.int16)
    assert real.transcribe(noise) == ""


@pytest.mark.model
def test_synthetic_speech_is_recognized(real):
    assert "天気" in real.transcribe(fixture_wav("short.wav"))


def test_cpu_threads_reach_the_model(tmp_path, monkeypatch):
    import faster_whisper

    seen = {}
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda path, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(cfg, "find_model", lambda config, model: tmp_path)
    Transcriber(cfg.Config(cpu_threads=3), False)
    assert seen["cpu_threads"] == 3


def test_beam_size_and_chunk_length_reach_transcribe(tmp_path, monkeypatch):
    import faster_whisper

    seen = []

    class Model:
        def __init__(self, path, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            seen.append(kwargs)
            return [], None

    monkeypatch.setattr(faster_whisper, "WhisperModel", Model)
    monkeypatch.setattr(cfg, "find_model", lambda config, model: tmp_path)
    for config in (cfg.Config(), cfg.Config(beam_size=1, chunk_length=15)):
        Transcriber(config, False).transcribe(np.zeros(RATE, dtype=np.int16))
    assert [(k["beam_size"], k["chunk_length"]) for k in seen] == [(5, None), (1, 15)]
