import json
import wave
from datetime import datetime

import numpy as np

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


def test_audio_is_not_saved_by_default(tmp_path):
    store = Store(tmp_path, T0, False)
    store.append_audio("self", np.ones(160, dtype=np.int16))
    store.close()
    assert not list(store.folder.glob("*.wav"))


def test_audio_is_saved_when_asked(tmp_path):
    store = Store(tmp_path, T0, True)
    for _ in range(2):
        store.append_audio("self", np.ones(160, dtype=np.int16))
    store.append_audio("other", np.ones(80, dtype=np.int16))
    store.close()
    for name, frames in (("self.wav", 320), ("other.wav", 80)):
        with wave.open(str(store.folder / name)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, frames)
