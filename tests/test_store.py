import json
import wave
from datetime import datetime

import numpy as np
import pytest

from minutes.config import Config
from minutes.pipeline import Result
from minutes.store import Store

T0 = datetime(2026, 11, 27, 9, 5, 3).timestamp()


def result(channel, offset, text):
    return Result(channel, T0 + offset, T0 + offset + 2, text, 0.5)


def test_folder_is_named_by_start_time_and_never_reused(tmp_path):
    first, second, third = (Store(tmp_path / "data", T0, False) for _ in range(3))
    assert [s.folder.name for s in (first, second, third)] == [
        "20261127-090503", "20261127-090503-2", "20261127-090503-3"]


def test_each_result_is_on_disk_before_close(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append(result("other", 10, "こんにちは"))
    [line] = (store.folder / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(line)
    assert (row["speaker"], row["text"], row["processing_sec"]) == ("other", "こんにちは", 0.5)
    started = datetime.fromisoformat(row["started_at"])
    assert started.tzinfo is not None and started.timestamp() == T0 + 10
    assert datetime.fromisoformat(row["ended_at"]).timestamp() == T0 + 12
    assert (store.folder / "transcript.md").read_text(encoding="utf-8") == "- [09:05:13] 相手: こんにちは\n"


def test_markdown_is_sorted_by_start_time_on_close(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append(result("other", 10, "あと"))
    store.append(result("self", 2, "さき"))
    store.close()
    store.close()  # harmless
    assert (store.folder / "transcript.md").read_text(encoding="utf-8") == (
        "- [09:05:05] 自分: さき\n- [09:05:13] 相手: あと\n")
    texts = [json.loads(l)["text"] for l in (store.folder / "transcript.jsonl").read_text("utf-8").splitlines()]
    assert texts == ["あと", "さき"]  # JSONL keeps completion order


def markdown(store):
    return (store.folder / "transcript.md").read_text(encoding="utf-8")


def test_close_merges_one_speakers_utterances_and_leaves_jsonl_alone(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append(result("other", 0, "今日は。"))        # ends at +2
    store.append(result("other", 4, "晴れです。"))      # 2 s later: same paragraph
    store.append(result("other", 20, "次の話です"))     # much later: a new one
    assert len(markdown(store).splitlines()) == 3      # per utterance while the meeting runs
    store.close()
    assert markdown(store) == (
        "- [09:05:03] 相手: 今日は。晴れです。\n- [09:05:23] 相手: 次の話です\n")
    assert len((store.folder / "transcript.jsonl").read_text("utf-8").splitlines()) == 3


@pytest.mark.parametrize("drop", [True, False])
def test_fillers_are_left_out_of_markdown_only(tmp_path, drop):
    store = Store(tmp_path, T0, False, Config(drop_fillers=drop))
    store.append(result("other", 0, "予算の話です。"))
    store.append(result("self", 2, "はい。"))
    store.append(result("other", 3, "続けます。"))
    store.close()
    assert markdown(store) == ("- [09:05:03] 相手: 予算の話です。続けます。\n" if drop else
                               "- [09:05:03] 相手: 予算の話です。\n- [09:05:05] 自分: はい。\n"
                               "- [09:05:06] 相手: 続けます。\n")
    assert len((store.folder / "transcript.jsonl").read_text("utf-8").splitlines()) == 3


def test_dropped_text_goes_to_jsonl_only(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append(Result("other", T0, T0 + 2, "本文", 0.5, [("stock_phrase", "ご視聴ありがとうございました")]))
    store.append(Result("self", T0 + 10, T0 + 12, "", 0.5, [("avg_logprob", "自信のない文")]))
    assert markdown(store) == "- [09:05:03] 相手: 本文\n"
    store.close()
    assert markdown(store) == "- [09:05:03] 相手: 本文\n"
    rows = [json.loads(l) for l in (store.folder / "transcript.jsonl").read_text("utf-8").splitlines()]
    assert [(r["speaker"], r["text"], r.get("dropped")) for r in rows] == [
        ("other", "本文", None),
        ("other", "ご視聴ありがとうございました", "stock_phrase"),
        ("self", "自信のない文", "avg_logprob")]
    assert "dropped" not in rows[0]
    assert rows[2]["started_at"] != rows[0]["started_at"] and rows[2]["ended_at"]


def test_audio_is_not_saved_by_default(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append_audio("self", np.ones(160, dtype=np.int16), T0)
    store.close()
    assert {p.name for p in store.folder.iterdir()} == {"transcript.jsonl", "transcript.md"}


def test_audio_is_saved_when_asked(tmp_path):
    store = Store(tmp_path, T0, True)
    for i in range(2):
        store.append_audio("self", np.ones(160, dtype=np.int16), T0 + i * 0.01)
    store.append_audio("other", np.ones(80, dtype=np.int16), T0)
    store.close()
    for name, frames in (("self.wav", 320), ("other.wav", 80)):
        with wave.open(str(store.folder / name)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, frames)


def test_when_the_audio_was_captured_is_saved_with_it(tmp_path):
    """The wav files have no silence for a pause or a source that stopped delivering."""
    store = Store(tmp_path, T0, True)
    second = np.ones(16000, dtype=np.int16)
    store.append_audio("self", second, T0)
    store.append_audio("self", second, T0 + 1.3)   # a hiccup: still the same stretch
    store.append_audio("other", second, T0 + 5)
    store.append_audio("self", second, T0 + 60)    # after a pause
    rows = [json.loads(l) for l in (store.folder / "audio.jsonl").read_text("utf-8").splitlines()]
    assert rows == [{"channel": "self", "offset": 0, "captured_at": T0},
                    {"channel": "other", "offset": 0, "captured_at": T0 + 5},
                    {"channel": "self", "offset": 32000, "captured_at": T0 + 60}]
    store.close()
    last = (store.folder / "audio.jsonl").read_text("utf-8").splitlines()[-1]
    assert json.loads(last) == {"closed": True}    # absent after a crash or during the meeting
