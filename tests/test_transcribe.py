import socket
from types import SimpleNamespace as Segment

import numpy as np
import pytest

from audio import RATE, fixture_wav
from minutes import config as cfg
from minutes.offline import apply_offline_env
from minutes.transcribe import Transcriber, split_segments


def test_segments_are_split_into_kept_text_and_dropped_ones():
    segments = [Segment(text=" こんにちは。", no_speech_prob=0.1, avg_logprob=-0.2),
                Segment(text="雑音から作った文", no_speech_prob=0.9, avg_logprob=-0.2),
                Segment(text="自信のない文", no_speech_prob=0.0, avg_logprob=-1.5),
                Segment(text=" またね。 ", no_speech_prob=0.5, avg_logprob=-0.9),
                Segment(text="  ", no_speech_prob=0.0, avg_logprob=-0.2)]
    assert split_segments(segments, cfg.Config()) == (
        "こんにちは。またね。",
        [("no_speech_prob", "雑音から作った文"), ("avg_logprob", "自信のない文")])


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
    assert real.transcribe(noise).text == ""


@pytest.mark.model
def test_synthetic_speech_is_recognized(real):
    assert "天気" in real.transcribe(fixture_wav("short.wav")).text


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


def test_glossary_and_silence_threshold_reach_transcribe(tmp_path, monkeypatch):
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
    for config in (cfg.Config(),
                   cfg.Config(terms=["脆弱性", "OpenSSL"], hallucination_silence_threshold=2.0)):
        Transcriber(config, False).transcribe(np.zeros(RATE, dtype=np.int16))
    assert [(k["hotwords"], k["word_timestamps"], k["hallucination_silence_threshold"],
             k["condition_on_previous_text"]) for k in seen] == [
        (None, False, None, False), ("脆弱性, OpenSSL", True, 2.0, False)]
