import re
import wave
from pathlib import Path

import pytest

from audio import FIXTURES, RATE, fixture_wav, silence, tone
from minutes import __main__, bench
from minutes import config as cfg
from minutes.pipeline import Transcript
from serve_for_test import loud

KOTOBA = "kotoba-tech/kotoba-whisper-v2.0-faster"


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return path


def two_utterances(tmp_path):
    import numpy as np

    return write_wav(tmp_path / "a.wav", np.concatenate([tone(1), silence(2), tone(1), silence(2)]))


def test_cer_ignores_punctuation_spaces_and_width():
    assert bench.cer("今日は、いい天気ですね。ＡＢ", "今日は いい天気ですね AB") == 0


def test_cer_counts_character_edits():
    assert bench.cer("あいうえ", "あいおえ") == 0.25
    assert bench.cer("あいうえ", "あい") == 0.5
    assert bench.cer("あい", "あいうえ") == 1.0


def test_default_candidates_use_int8_on_cpu():
    combos = bench.make_combos([], "cpu", [], cfg.Config(cpu_threads=3))
    assert [c.model for c in combos] == ["small", "medium", "large-v3-turbo", KOTOBA]
    assert {(c.compute_type, c.device, c.threads) for c in combos} == {("int8", "cpu", 3)}


def test_every_model_runs_with_every_thread_count():
    combos = bench.make_combos(["small", "medium:float32"], "cpu", [2, 4], cfg.Config())
    assert [(c.model, c.compute_type, c.threads) for c in combos] == [
        ("small", "int8", 2), ("small", "int8", 4),
        ("medium", "float32", 2), ("medium", "float32", 4)]


def test_gpu_candidates_use_float16():
    [combo] = bench.make_combos(["small"], "cuda", [1], cfg.Config())
    assert (combo.device, combo.compute_type) == ("cuda", "float16")


class FakeTranscriber:
    configs = []

    def __init__(self, config, has_cuda):
        FakeTranscriber.configs.append(config)
        self.calls = 0

    def transcribe(self, pcm):
        self.calls += 1
        return Transcript("あい")


def test_measure_transcribes_utterance_by_utterance(tmp_path):
    FakeTranscriber.configs = []
    combo = bench.Combo("small", "int8", "cpu", 3)
    # a model_path would make every candidate load the same folder
    config = cfg.Config(model_path=tmp_path)
    row = bench.measure(two_utterances(tmp_path), combo, "あいあい", config, FakeTranscriber, loud)
    assert (row.utterances, row.cer, row.error) == (2, 0.0, None)
    assert row.audio_sec == 6.0 and row.process_sec >= 0 and row.ratio == row.process_sec / 6.0
    assert row.load_sec >= 0 and row.peak_mb > 10
    [used] = FakeTranscriber.configs
    assert (used.model, used.compute_type, used.device, used.cpu_threads, used.model_path) == (
        "small", "int8", "cpu", 3, None)
    assert "あい" not in repr(row)  # the transcript itself is never reported


def test_measure_without_reference_has_no_cer(tmp_path):
    row = bench.measure(two_utterances(tmp_path), bench.Combo("small", "int8", "cpu", 1), None,
                        cfg.Config(), FakeTranscriber, loud)
    assert row.cer is None


def test_a_failed_combination_does_not_stop_the_others(tmp_path):
    combos = [bench.Combo("small", "int8", "cpu", 1), bench.Combo("medium", "int8", "cpu", 2)]
    rows = bench.run_bench(two_utterances(tmp_path), combos, None,
                           cfg.Config(model_dir=tmp_path / "no-models"))
    assert [(r.model, r.threads) for r in rows] == [("small", 1), ("medium", 2)]
    for row in rows:
        assert "モデルがありません" in row.error and "fetch-model" in row.error


def test_table_shows_ratio_memory_and_errors():
    rows = [bench.BenchRow("small", "int8", "cpu", 8, load_sec=1.0, process_sec=15.0, audio_sec=60.0,
                           peak_mb=900.0, vram_mb=None, cer=0.123, utterances=10),
            bench.BenchRow(KOTOBA, "int8", "cpu", 8, error="読み込めません")]
    table = bench.format_table(rows)
    for expected in ("small", "int8", "0.25", "900", "12.3%", KOTOBA, "読み込めません"):
        assert expected in table


def test_bench_command(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake(audio, combos, reference, config):
        seen.update(audio=audio, combos=combos, reference=reference)
        return [bench.BenchRow(c.model, c.compute_type, c.device, c.threads, error="x") for c in combos]

    monkeypatch.setattr(bench, "run_bench", fake)
    monkeypatch.setattr(__main__, "apply_offline_env", lambda offline=True: None)
    ref = tmp_path / "ref.txt"
    ref.write_text("正解の文", encoding="utf-8-sig")
    wav = two_utterances(tmp_path)
    code = __main__.main(["bench", str(wav), "--model", "small", "--model", "medium", "--device", "cpu",
                          "--threads", "2", "--threads", "4", "--reference", str(ref)])
    assert code == 1  # nothing could be measured
    assert seen["audio"] == wav and seen["reference"] == "正解の文"
    assert len(seen["combos"]) == 4
    assert "medium" in capsys.readouterr().out


@pytest.mark.parametrize("name, start", [("bench60", "$bench = @("), ("terms", "$terms = @("),
                                         ("long", "Write-Speech 'long.wav' @(")])
def test_reference_text_matches_the_synthesized_sentences(name, start):
    script = (Path(__file__).parents[1] / "scripts" / "make_test_audio.ps1").read_text("utf-8-sig")
    block = script.split(start)[1].split(")", 1)[0]
    reference = (FIXTURES / f"{name}.txt").read_text("utf-8")
    assert reference.splitlines() == re.findall(r"'([^']+)'", block)


@pytest.mark.model
def test_real_small_model_on_the_bench_audio():
    fixture_wav("bench60.wav")
    config = cfg.Config()
    if cfg.find_model(config, "small") is None:
        pytest.skip("モデルがありません: small")
    reference = (FIXTURES / "bench60.txt").read_text("utf-8")
    [row] = bench.run_bench(FIXTURES / "bench60.wav",
                            [bench.Combo("small", "int8", "cpu", config.cpu_threads)], reference, config)
    assert row.error is None
    assert 0 < row.ratio < 1 and row.cer < 0.3 and row.peak_mb > 100


def test_other_rates_and_channels_are_converted(tmp_path):
    import numpy as np

    path = tmp_path / "stereo48k.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(np.full((48000 * 2, 2), 1000, dtype=np.int16).tobytes())
    pcm = bench._load_audio(path)
    assert pcm.dtype == np.int16 and abs(len(pcm) - 2 * RATE) < 200


def test_settings_reach_the_measuring_process(tmp_path, monkeypatch):
    import io
    import subprocess

    from minutes import offline

    config = cfg.Config(model_dir=tmp_path, max_utterance_sec=7.0, close_silence_sec=0.9, language="en")
    (tmp_path / "small").mkdir()
    for name in ("config.json", "model.bin", "tokenizer.json"):
        (tmp_path / "small" / name).write_bytes(b"")
    seen = []

    def in_process(command, input, **kwargs):
        out = io.StringIO()
        with monkeypatch.context() as patch:
            patch.setattr("sys.stdin", io.StringIO(input))
            patch.setattr("sys.stdout", out)
            bench._worker()
        return subprocess.CompletedProcess(command, 0, out.getvalue(), "")

    def fake_measure(audio, combo, reference, config):
        seen.append(config)
        return bench.BenchRow("small", "int8", "cpu", 1)

    monkeypatch.setattr(offline, "apply_offline_env", lambda: None)
    monkeypatch.setattr(bench, "measure", fake_measure)
    monkeypatch.setattr(bench.subprocess, "run", in_process)
    bench.run_bench("a.wav", [bench.Combo("small", "int8", "cpu", 1)], None, config)
    [got] = seen
    assert (got.max_utterance_sec, got.close_silence_sec, got.language, got.model_dir) == (
        7.0, 0.9, "en", tmp_path)


def test_every_beam_size_is_combined():
    combos = bench.make_combos(["small"], "cpu", [2, 4], cfg.Config(), beams=[1, 5])
    assert [(c.threads, c.beam_size) for c in combos] == [(2, 1), (2, 5), (4, 1), (4, 5)]
    [combo] = bench.make_combos(["small"], "cpu", [1], cfg.Config(beam_size=2, chunk_length=15))
    assert (combo.beam_size, combo.chunk_length) == (2, 15)


def test_beam_size_and_chunk_length_are_measured_and_shown(tmp_path):
    FakeTranscriber.configs = []
    combo = bench.Combo("small", "int8", "cpu", 1, beam_size=1, chunk_length=15)
    row = bench.measure(two_utterances(tmp_path), combo, None, cfg.Config(), FakeTranscriber, loud)
    [used] = FakeTranscriber.configs
    assert (used.beam_size, used.chunk_length) == (1, 15)
    table = bench.format_table([row])
    assert "beam 1" in table and "chunk_length 15" in table


def test_bench_command_takes_beam_and_chunk_length(tmp_path, monkeypatch):
    seen = {}

    def fake(audio, combos, reference, config):
        seen["combos"] = combos
        return [bench.BenchRow(c.model, c.compute_type, c.device, c.threads) for c in combos]

    monkeypatch.setattr(bench, "run_bench", fake)
    monkeypatch.setattr(__main__, "apply_offline_env", lambda offline=True: None)
    __main__.main(["bench", "a.wav", "--model", "small", "--device", "cpu", "--threads", "1",
                   "--beam", "1", "--beam", "5", "--chunk-length", "15"])
    assert [(c.beam_size, c.chunk_length) for c in seen["combos"]] == [(1, 15), (5, 15)]


class FakeRefiner(FakeTranscriber):
    def transcribe_parts(self, pcm, bounds):
        self.calls += 1
        return [Transcript("うえ") for _ in bounds]


def test_refine_mode_transcribes_several_utterances_at_once(tmp_path):
    FakeTranscriber.configs = []
    combo = bench.Combo("large-v3-turbo", "int8", "cpu", 1, mode="refine")
    row = bench.measure(two_utterances(tmp_path), combo, "うえうえ", cfg.Config(), FakeRefiner, loud)
    assert (row.mode, row.utterances, row.cer, row.error) == ("refine", 2, 0.0, None)
    assert "清書" in bench.format_table([row])


def test_modes_are_combined_with_the_models_given():
    combos = bench.make_combos(["small", "medium"], "cpu", [1], cfg.Config(), modes=["meeting", "refine"])
    assert [(c.model, c.mode) for c in combos] == [
        ("small", "meeting"), ("small", "refine"), ("medium", "meeting"), ("medium", "refine")]


def test_refine_mode_alone_measures_the_refine_model():
    [combo] = bench.make_combos([], "cpu", [1], cfg.Config(), modes=["refine"])
    assert (combo.model, combo.mode) == ("large-v3-turbo", "refine")


def test_bench_command_takes_modes(tmp_path, monkeypatch):
    seen = {}

    def fake(audio, combos, reference, config):
        seen["combos"] = combos
        return [bench.BenchRow(c.model, c.compute_type, c.device, c.threads) for c in combos]

    monkeypatch.setattr(bench, "run_bench", fake)
    monkeypatch.setattr(__main__, "apply_offline_env", lambda offline=True: None)
    __main__.main(["bench", "a.wav", "--model", "small", "--device", "cpu", "--threads", "1",
                   "--mode", "meeting", "--mode", "refine"])
    assert [c.mode for c in seen["combos"]] == ["meeting", "refine"]
