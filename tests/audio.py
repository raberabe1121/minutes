"""Helpers shared by the tests."""
import wave
from pathlib import Path

import numpy as np
import pytest

RATE = 16000
FIXTURES = Path(__file__).parent / "fixtures"


def silence(sec):
    return np.zeros(int(sec * RATE), dtype=np.int16)


def tone(sec):
    """A loud signal that the fake speech detector treats as speech. Every sample is non-zero."""
    n = int(sec * RATE)
    return (1000 + np.arange(n) % 20000).astype(np.int16)


def fixture_wav(name):
    path = FIXTURES / name
    if not path.is_file():
        pytest.skip(f"テスト音声がありません: {name}(scripts/make_test_audio.ps1)")
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
