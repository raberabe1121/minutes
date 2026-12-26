import json
import wave
from datetime import datetime

import numpy as np
import pytest

from audio import RATE, fixture_wav, silence, tone
from minutes import __main__, refine
from minutes import config as cfg
from minutes.pipeline import Result, Transcript
from minutes.store import Store
from minutes.vad import Utterance
from serve_for_test import loud

T0 = datetime(2026, 11, 27, 9, 0, 0).timestamp()


def piece(start, sec, channel="other"):
    return Utterance(channel, T0 + start, T0 + start + sec, tone(sec))


class Fake:
    """Says how long each piece is. The answers for windows can be scripted."""

    def __init__(self, windows=()):
        self.windows, self.window_sizes, self.alone = list(windows), [], []

    def transcribe(self, pcm):
        self.alone.append(len(pcm) / RATE)
        return Transcript(f"単独{len(pcm) / RATE:.0f}秒。")

    def transcribe_parts(self, pcm, bounds):
        self.window_sizes.append(len(pcm) / RATE)
        if self.windows:
            return self.windows.pop(0)
        return [Transcript(f"{end - start:.0f}秒。") for start, end in bounds]


def meeting(root, parts, save_audio=True, close=True, config=None):
    """parts are (channel, seconds after T0, pcm), as the server would have recorded them."""
    store = Store(root, T0, save_audio, config)
    for channel, at, pcm in parts:
        for i in range(0, len(pcm), 1600):
            store.append_audio(channel, pcm[i:i + 1600], T0 + at + i / RATE)
    store.append(Result("other", T0, T0 + 1, "会議", 0.1))
    if close:
        store.close()
    return store.folder


def rows(folder, name="transcript.refined.jsonl"):
    return [json.loads(line) for line in (folder / name).read_text("utf-8").splitlines()]


def test_windows_hold_several_pieces_and_never_exceed_30_seconds():
    pieces = [piece(0, 10), piece(20, 10), piece(40, 9.5), piece(60, 1), piece(70, 29.9)]
    windows = list(refine.windows(pieces))
    assert [[u.started_at - T0 for u in w] for w in windows] == [[0, 20], [40, 60], [70]]
    for window in windows:
        assert len(refine.join(window)[0]) <= 30 * RATE


def test_a_short_silence_stands_between_pieces_and_none_inside_cut_speech():
    pcm, bounds = refine.join([piece(0, 1), piece(1, 1), piece(1 + 60, 1)])
    assert bounds == [(0.0, 1.0), (1.0, 2.0), (2.5, 3.5)]
    assert len(pcm) == 3.5 * RATE and not pcm[2 * RATE:int(2.5 * RATE)].any()


def test_each_piece_keeps_its_own_time_and_speaker():
    fake = Fake()
    results = list(refine.transcribe([piece(0, 1), piece(100, 2)], fake))
    assert [(r.channel, r.started_at - T0, r.ended_at - T0, r.text) for r in results] == [
        ("other", 0, 1, "1秒。"), ("other", 100, 102, "2秒。")]
    assert len(fake.window_sizes) == 1 and not fake.alone


@pytest.mark.parametrize("lost", [Transcript(""), Transcript("", [("avg_logprob", "自信のない文")]),
                                  Transcript("", [("no_speech_prob", "文")])])
def test_a_piece_the_window_lost_is_transcribed_alone(lost):
    """The scores are for the whole window: one bad piece must not take the others with it."""
    fake = Fake([[Transcript("残る。"), lost]])
    results = list(refine.transcribe([piece(0, 1), piece(5, 2)], fake))
    assert [r.text for r in results] == ["残る。", "単独2秒。"] and fake.alone == [2.0]


def test_a_stock_phrase_or_a_window_of_one_piece_is_not_tried_again():
    stock = Transcript("", [("stock_phrase", "ご視聴ありがとうございました")])
    fake = Fake([[Transcript("残る。"), stock], [Transcript("")]])
    results = list(refine.transcribe([piece(0, 1), piece(5, 28), piece(50, 5)], fake))
    assert not fake.alone
    assert [(r.text, r.dropped) for r in results] == [("残る。", []), ("", stock.dropped), ("", [])]


def test_refined_files_are_written_and_the_original_stays(tmp_path):
    folder = meeting(tmp_path, [("self", 0, np.concatenate([tone(1), silence(2)])),
                                ("other", 2, np.concatenate([tone(2), silence(2)])),
                                ("self", 600, np.concatenate([tone(3), silence(2)]))])  # after a pause
    before = {n: (folder / n).read_bytes() for n in ("transcript.md", "transcript.jsonl")}
    outcome = refine.refine(folder, cfg.Config(), Fake(), loud)
    assert {n: (folder / n).read_bytes() for n in before} == before
    assert outcome.path == folder / "transcript.refined.md"
    assert outcome.path.read_text("utf-8") == (
        "- [09:00:00] 自分: 1秒。\n- [09:00:02] 相手: 2秒。\n- [09:10:00] 自分: 3秒。\n")
    assert [r["speaker"] for r in rows(folder)] == ["self", "other", "self"]
    assert set(rows(folder)[0]) == {"started_at", "ended_at", "speaker", "text", "processing_sec"}


def test_dropped_text_is_recorded_as_in_a_meeting(tmp_path):
    folder = meeting(tmp_path, [("other", 0, np.concatenate([tone(1), silence(2), tone(1), silence(1)]))])
    stock = Transcript("", [("stock_phrase", "ご視聴ありがとうございました")])
    refine.refine(folder, cfg.Config(), Fake([[Transcript("会議の話。"), stock]]), loud)
    assert [(r["text"], r.get("dropped")) for r in rows(folder)] == [
        ("会議の話。", None), ("ご視聴ありがとうございました", "stock_phrase")]
    assert "視聴" not in (folder / "transcript.refined.md").read_text("utf-8")


def test_fillers_and_paragraphs_follow_the_settings(tmp_path):
    parts = [("other", 0, np.concatenate([tone(1), silence(1.5), tone(1), silence(1.5), tone(1), silence(1)]))]
    folder = meeting(tmp_path, parts)
    answer = [Transcript("予算の話。"), Transcript("えー。"), Transcript("続けます。")]
    refine.refine(folder, cfg.Config(merge_gap_sec=5), Fake([answer]), loud)
    assert (folder / "transcript.refined.md").read_text("utf-8") == (
        "- [09:00:00] 相手: 予算の話。続けます。\n")


SPEECH = [("self", 0, np.concatenate([tone(1), silence(1)])),
          ("other", 0, np.concatenate([tone(6), silence(1)]))]
AUDIO = {"self.wav", "other.wav", "audio.jsonl"}


def names(folder):
    return {p.name for p in folder.iterdir()}


@pytest.mark.parametrize("delete", [True, False])
def test_the_audio_is_deleted_after_success_if_so_set(tmp_path, delete):
    folder = meeting(tmp_path, SPEECH)
    outcome = refine.refine(folder, cfg.Config(delete_audio_after_refine=delete), Fake(), loud)
    assert names(folder) & AUDIO == (set() if delete else AUDIO)
    assert outcome.audio_deleted is delete and outcome.kept_because is None


def test_a_failure_leaves_the_audio_and_no_refined_files(tmp_path):
    folder = meeting(tmp_path, SPEECH)
    before = names(folder)

    class Broken(Fake):
        def transcribe_parts(self, pcm, bounds):
            if self.window_sizes:
                raise RuntimeError("out of memory")
            return super().transcribe_parts(pcm, bounds)

    with pytest.raises(RuntimeError):
        refine.refine(folder, cfg.Config(), Broken(), loud)
    assert names(folder) == before


def test_a_failure_to_write_leaves_the_audio(tmp_path, monkeypatch):
    folder = meeting(tmp_path, SPEECH)

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(refine.os, "replace", full)
    with pytest.raises(OSError):
        refine.refine(folder, cfg.Config(), Fake(), loud)
    assert AUDIO <= names(folder)


def test_a_meeting_that_was_not_closed_keeps_its_audio(tmp_path):
    """It may still be going on."""
    folder = meeting(tmp_path, SPEECH, close=False)
    outcome = refine.refine(folder, cfg.Config(), Fake(), loud)
    assert outcome.path.read_text("utf-8") and AUDIO <= names(folder)
    assert not outcome.audio_deleted and "終了" in outcome.kept_because


def test_far_less_text_than_during_the_meeting_keeps_the_audio(tmp_path):
    folder = meeting(tmp_path, SPEECH)
    nothing = [Transcript("", [("stock_phrase", "ご視聴ありがとうございました")])]
    outcome = refine.refine(folder, cfg.Config(), Fake([nothing, nothing]), loud)
    assert not outcome.audio_deleted and AUDIO <= names(folder) and "少ない" in outcome.kept_because


def test_audio_that_cannot_be_deleted_is_reported(tmp_path, monkeypatch):
    folder = meeting(tmp_path, SPEECH)

    def locked(self):
        raise PermissionError("in use")

    monkeypatch.setattr(refine.Path, "unlink", locked)
    outcome = refine.refine(folder, cfg.Config(), Fake(), loud)
    assert not outcome.audio_deleted and "消せません" in outcome.kept_because


def test_without_saved_audio_there_is_nothing_to_refine(tmp_path):
    folder = meeting(tmp_path, SPEECH, save_audio=False)
    with pytest.raises(refine.RefineError, match="save_audio"):
        refine.refine(folder, cfg.Config(), Fake(), loud)


def test_a_missing_channel_is_not_silently_left_out(tmp_path):
    folder = meeting(tmp_path, SPEECH)
    (folder / "other.wav").unlink()
    with pytest.raises(refine.RefineError, match="other.wav"):
        refine.refine(folder, cfg.Config(), Fake(), loud)
    assert "self.wav" in names(folder)


@pytest.fixture
def command(monkeypatch):
    monkeypatch.setattr(__main__, "apply_offline_env", lambda offline=True: None)
    monkeypatch.setattr(cfg, "probe_cuda", lambda: False)
    monkeypatch.setattr(cfg, "find_model", lambda config, model: "folder")
    used = []

    def make(config, has_cuda):
        used.append(config)
        return Fake()

    monkeypatch.setattr("minutes.transcribe.Transcriber", make)
    return used


def write_config(tmp_path, text=""):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_command_uses_the_refine_model_whatever_the_meeting_used(tmp_path, command, capsys):
    folder = meeting(tmp_path, [("self", 0, fixture_wav("short.wav"))])
    config = write_config(tmp_path, f'model = "small"\nmodel_path = "{tmp_path.as_posix()}"\ncompute_type = "float32"\n')
    assert __main__.main(["refine", str(folder), "--config", config]) == 0
    [used] = command
    assert (used.model, used.model_path, used.compute_type) == ("large-v3-turbo", None, None)
    assert cfg.resolve_model(used, False) == ("cpu", "large-v3-turbo", "int8")
    out = capsys.readouterr().out
    assert "transcript.refined.md" in out and "音声を消しました" in out and "秒。" not in out


def test_command_reports_a_failure_and_that_the_audio_is_still_there(tmp_path, command, capsys):
    folder = meeting(tmp_path, SPEECH, save_audio=False)
    assert __main__.main(["refine", str(folder)]) == 1
    assert "save_audio" in capsys.readouterr().err and not command


def test_command_without_the_model_says_how_to_get_it(tmp_path, command, monkeypatch, capsys):
    folder = meeting(tmp_path, SPEECH)
    monkeypatch.setattr(cfg, "find_model", lambda config, model: None)
    assert __main__.main(["refine", str(folder)]) == 2
    assert "fetch-model --model large-v3-turbo" in capsys.readouterr().err and AUDIO <= names(folder)


@pytest.mark.model
def test_real_model_keeps_the_time_of_each_sentence(tmp_path):
    from minutes.transcribe import Transcriber

    config = cfg.Config(model="large-v3-turbo", device="cpu")
    if cfg.find_model(config, config.model) is None:
        pytest.skip("モデルがありません: large-v3-turbo")
    speech = fixture_wav("two_sentences.wav")
    folder = meeting(tmp_path, [("other", 0, speech), ("self", 300, speech)])
    refine.refine(folder, config, Transcriber(config, False))
    lines = (folder / "transcript.refined.md").read_text("utf-8").splitlines()
    assert "[09:00:00] 相手" in lines[0] and "天気" in lines[0]
    assert "自分" in lines[-1] and "図書館" in lines[-1] and "[09:05:0" in lines[-1]
    assert not list(folder.glob("*.wav"))
