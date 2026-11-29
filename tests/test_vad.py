import numpy as np
import pytest

from audio import RATE, fixture_wav, silence, tone
from minutes.config import Config
from minutes.vad import SileroSpeechProb, Segmenter

T0 = 1_000_000.0


def loud(frame):
    return 1.0 if np.abs(frame).max() > 0.01 else 0.0


def run(audio, chunk=1600, speech_prob=loud, flush=True, **settings):
    segmenter = Segmenter("other", Config(**settings), speech_prob)
    found = []
    for i in range(0, len(audio), chunk):
        found += segmenter.feed(audio[i:i + chunk], T0 + i / RATE)
    return found + (segmenter.flush() if flush else [])


def test_silence_only():
    assert run(silence(5)) == []


@pytest.mark.parametrize("chunk", [160, 1600, 4096])
def test_short_utterance_keeps_head_and_tail(chunk):
    audio = np.concatenate([silence(1), tone(1), silence(2)])
    [u] = run(audio, chunk=chunk, flush=False)  # closed by silence alone
    assert u.channel == "other"
    first = round((u.started_at - T0) * RATE)
    np.testing.assert_array_equal(u.pcm, audio[first:first + len(u.pcm)])
    assert RATE * 0.7 < first <= RATE * 0.8          # about 0.2 s before the speech
    assert RATE * 2.2 <= first + len(u.pcm) < RATE * 2.3  # about 0.2 s after it
    assert u.ended_at == pytest.approx(u.started_at + len(u.pcm) / RATE)


def test_short_noise_is_dropped():
    assert run(np.concatenate([silence(1), tone(0.1), silence(2)])) == []


def test_short_pause_keeps_one_utterance_long_pause_splits():
    assert len(run(np.concatenate([tone(1), silence(0.3), tone(1), silence(1)]))) == 1
    two = run(np.concatenate([tone(1), silence(1), tone(1), silence(1)]))
    assert len(two) == 2
    assert two[0].ended_at <= two[1].started_at  # no sample is used twice


def test_long_speech_is_split_without_loss_or_overlap():
    audio = tone(40)
    found = run(audio)
    assert len(found) == 3
    assert all(len(u.pcm) <= 15 * RATE for u in found)
    joined = np.concatenate([u.pcm for u in found])
    np.testing.assert_array_equal(joined, audio[:len(joined)])
    assert len(audio) - len(joined) < 512  # only the incomplete last frame
    assert found[1].started_at == pytest.approx(found[0].ended_at)


def test_flush_returns_speech_in_progress():
    audio = np.concatenate([silence(0.5), tone(1)])
    assert run(audio, flush=False) == []
    [u] = run(audio)
    assert len(u.pcm) >= RATE


def test_time_gap_closes_utterance_and_keeps_clock():
    # a source that delivers nothing for a while (pause, WASAPI loopback during silence)
    segmenter = Segmenter("other", Config(), loud)
    assert segmenter.feed(tone(1), T0) == []
    [before] = segmenter.feed(tone(1), T0 + 60)
    assert before.started_at == pytest.approx(T0)
    [after] = segmenter.flush()
    assert after.started_at == pytest.approx(T0 + 60)


def test_silero_stream_matches_bundled_batch_model():
    from faster_whisper.vad import get_vad_model

    audio = (0.1 * np.random.default_rng(0).standard_normal(512 * 40)).astype(np.float32)
    stream = SileroSpeechProb()
    got = [stream(audio[i:i + 512]) for i in range(0, len(audio), 512)]
    batch = np.ravel(get_vad_model()(audio.copy()))
    # the batch helper zeroes the tail of its last frame (it writes through a view), so skip that one
    np.testing.assert_allclose(got[:-1], batch[:-1], atol=1e-4)


def test_silero_ignores_noise_only():
    noise = (500 * np.random.default_rng(0).standard_normal(RATE * 5)).astype(np.int16)
    assert run(noise, speech_prob=SileroSpeechProb()) == []


def test_silero_splits_two_synthetic_sentences():
    audio = np.concatenate([fixture_wav("two_sentences.wav"), silence(1)])
    assert len(run(audio, speech_prob=SileroSpeechProb())) == 2
