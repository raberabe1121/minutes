import os
import socket
from pathlib import Path

import pytest

from minutes import __main__ as cli
from minutes import config as cfg
from minutes.offline import apply_offline_env

OFFLINE_KEYS = ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in OFFLINE_KEYS:
        monkeypatch.setenv(key, "x")  # monkeypatch restores whatever the code sets
        monkeypatch.delenv(key)


def write(tmp_path, text):
    path = tmp_path / "minutes.toml"
    path.write_text(text, encoding="utf-8")
    return path


def make_model(folder, names=("config.json", "model.bin", "tokenizer.json")):
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_text("{}")
    return folder


def test_defaults():
    c = cfg.load_config(None)
    assert c.language == "ja"
    assert (c.source_self, c.source_other) == ("browser", "system")
    assert c.model_dir == Path.home() / "minutes-models"
    assert c.model_path is None
    assert c.save_dir == Path.home() / "minutes-data"
    assert (c.save_audio, c.refine_after_meeting, c.delete_audio_after_refine) == (True, True, True)
    assert c.port == 8765
    assert (c.close_silence_sec, c.padding_sec, c.min_speech_sec, c.max_utterance_sec) == (0.6, 0.2, 0.3, 15.0)
    assert (c.warn_on_sec, c.warn_off_sec) == (30.0, 10.0)


def test_file_overrides_and_expands_home(tmp_path):
    c = cfg.load_config(write(tmp_path, 'language = "en"\nsave_dir = "~/elsewhere"\nsave_audio = true\n'))
    assert c.language == "en"
    assert c.save_dir == Path.home() / "elsewhere"
    assert c.save_audio is True


@pytest.mark.parametrize("line", ['host = "0.0.0.0"', 'langage = "ja"', 'source_other = "speaker"', 'device = "gpu"'])
def test_unknown_key_or_value_is_rejected(tmp_path, line):
    with pytest.raises(ValueError):
        cfg.load_config(write(tmp_path, line + "\n"))


def test_missing_config_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        cfg.load_config(tmp_path / "none.toml")


def test_resolve_model_by_device():
    c = cfg.load_config(None)
    assert cfg.resolve_model(c, True) == ("cuda", "large-v3-turbo", "float16")
    assert cfg.resolve_model(c, False) == ("cpu", "small", "int8")


def test_resolve_model_overrides_win(tmp_path):
    c = cfg.load_config(write(tmp_path, 'device = "cpu"\nmodel = "medium"\n'))
    assert cfg.resolve_model(c, True) == ("cpu", "medium", "int8")
    c = cfg.load_config(write(tmp_path, 'compute_type = "int8_float16"\n'))
    assert cfg.resolve_model(c, True) == ("cuda", "large-v3-turbo", "int8_float16")


@pytest.mark.parametrize("count, libs, expected, warns", [
    (1, True, True, False),
    (1, False, False, True),
    (0, False, False, False),
])
def test_probe_cuda(monkeypatch, caplog, count, libs, expected, warns):
    monkeypatch.setattr(cfg, "_cuda_device_count", lambda: count)
    monkeypatch.setattr(cfg, "_load_cuda_libs", lambda: libs)
    assert cfg.probe_cuda() is expected
    assert ("requirements-gpu.txt" in caplog.text) is warns


def test_apply_offline_env():
    apply_offline_env()
    assert [os.environ.get(k) for k in OFFLINE_KEYS] == ["1", "1", "1"]


def test_apply_offline_env_for_download_stays_online():
    apply_offline_env(offline=False)
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_find_model_uses_model_path_without_network(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network access")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    folder = make_model(tmp_path / "carried")
    c = cfg.load_config(write(tmp_path, f"model_path = '{folder}'\n"))
    assert cfg.find_model(c, "small") == folder


def test_find_model_under_model_dir(tmp_path):
    folder = make_model(tmp_path / "models" / "small")
    c = cfg.load_config(write(tmp_path, f"model_dir = '{tmp_path / 'models'}'\n"))
    assert cfg.find_model(c, "small") == folder
    assert cfg.find_model(c, "medium") is None


def test_find_model_rejects_incomplete_folder(tmp_path):
    # without tokenizer.json faster-whisper would fetch one from the network
    make_model(tmp_path / "models" / "small", names=("config.json", "model.bin"))
    c = cfg.load_config(write(tmp_path, f"model_dir = '{tmp_path / 'models'}'\n"))
    assert cfg.find_model(c, "small") is None


def test_serve_without_model_explains_and_exits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cfg, "_cuda_device_count", lambda: 0)
    path = write(tmp_path, f"model_dir = '{tmp_path / 'models'}'\n")
    assert cli.main(["serve", "--config", str(path)]) == 2
    err = capsys.readouterr().err
    assert "fetch-model" in err and str(tmp_path / "models" / "small") in err
    assert [os.environ.get(k) for k in OFFLINE_KEYS] == ["1", "1", "1"]


def test_fetch_model_writes_plain_folder(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_download", lambda name, folder: calls.append((name, folder)))
    assert cli.main(["fetch-model", "--model", "medium", "--out", str(tmp_path)]) == 0
    assert calls == [("medium", tmp_path / "medium")]
    assert "HF_HUB_OFFLINE" not in os.environ


@pytest.mark.parametrize("cores, expected", [(16, 8), (1, 1), (None, 1), (7, 3)])
def test_cpu_threads_default_is_half_the_cores(monkeypatch, cores, expected):
    monkeypatch.setattr(cfg.os, "cpu_count", lambda: cores)
    assert cfg.load_config(None).cpu_threads == expected


def test_cpu_threads_override(tmp_path):
    assert cfg.load_config(write(tmp_path, "cpu_threads = 3\n")).cpu_threads == 3
    with pytest.raises(ValueError):
        cfg.load_config(write(tmp_path, "cpu_threads = 0\n"))


def test_beam_size_and_chunk_length(tmp_path):
    config = cfg.load_config(None)
    assert (config.beam_size, config.chunk_length) == (5, None)  # faster-whisper's own defaults
    config = cfg.load_config(write(tmp_path, "beam_size = 1\nchunk_length = 15\n"))
    assert (config.beam_size, config.chunk_length) == (1, 15)
    for text in ("beam_size = 0\n", "beam_size = 1.5\n", "chunk_length = 0\n", "chunk_length = 31\n"):
        with pytest.raises(ValueError):
            cfg.load_config(write(tmp_path, text))


def test_glossary_and_filter_settings(tmp_path):
    c = cfg.load_config(write(tmp_path, 'terms = ["脆弱性", "OpenSSL"]\nmin_avg_logprob = -0.8\n'
                                        'merge_gap_sec = 5\ndrop_fillers = false\n'))
    assert (c.terms, c.min_avg_logprob, c.merge_gap_sec, c.drop_fillers) == (
        ["脆弱性", "OpenSSL"], -0.8, 5, False)
    d = cfg.load_config(None)
    assert (d.terms, d.max_no_speech_prob, d.min_avg_logprob, d.drop_fillers) == ([], 0.6, -1.2, True)
    assert (d.merge_gap_sec, d.drop_foreign_words) == (3.0, 4)
    assert "はい" in d.fillers and "ご視聴ありがとうございました" in d.drop_phrases


@pytest.mark.parametrize("line", [
    'terms = "脆弱性"', 'terms = [1]', 'fillers = "はい"', 'drop_phrases = "x"', 'drop_fillers = "no"',
    'merge_gap_sec = -1', 'hallucination_silence_threshold = -2', 'drop_foreign_words = -1',
    'min_avg_logprob = "low"', 'max_no_speech_prob = true'])
def test_bad_filter_settings_are_rejected(tmp_path, line):
    with pytest.raises(ValueError):
        cfg.load_config(write(tmp_path, line + "\n"))


def test_refine_settings(tmp_path):
    c = cfg.Config()
    assert (c.refine_model, c.delete_audio_after_refine) == ("large-v3-turbo", True)
    c = cfg.load_config(write(tmp_path, "delete_audio_after_refine = false\n"))
    assert c.delete_audio_after_refine is False


def test_whether_to_delete_the_audio_must_be_clear(tmp_path):
    with pytest.raises(ValueError, match="delete_audio_after_refine"):
        cfg.load_config(write(tmp_path, 'delete_audio_after_refine = "false"\n'))


@pytest.mark.parametrize("text, expected", [
    ("", ["small", "large-v3-turbo"]),
    ('model = "large-v3-turbo"', ["large-v3-turbo"]),
    ("refine_after_meeting = false", ["small"])])
def test_fetch_model_without_a_name_gets_all_that_serve_needs(tmp_path, monkeypatch, text, expected):
    fetched = []
    monkeypatch.setattr(cli, "apply_offline_env", lambda offline=True: None)
    monkeypatch.setattr(cli, "_download", lambda model, folder: fetched.append(model))
    monkeypatch.setattr(cfg, "probe_cuda", lambda: False)
    assert cli.main(["fetch-model", "--config", str(write(tmp_path, text + "\n"))]) == 0
    assert fetched == expected
