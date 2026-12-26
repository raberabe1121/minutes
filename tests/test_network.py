"""Nothing is sent outside the PC, and only 127.0.0.1 listens: checked on the running program."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from audio import FIXTURES, fixture_wav
from minutes import config as cfg

# set by this package or perhaps by the user's shell: the program must manage without them
_VARIABLES = ("ORT_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK")


def can_isolate():
    if sys.platform != "linux" or not (shutil.which("unshare") and shutil.which("ip")):
        return False
    return subprocess.run(["unshare", "-rn", "ip", "link", "add", "d0", "type", "dummy"],
                          capture_output=True).returncode == 0


@pytest.mark.model
def test_serve_refine_and_bench_send_nothing_outside(tmp_path):
    if not can_isolate():
        pytest.skip("ネットワークを分けて監視できる Linux でだけ実行する")
    fixture_wav("short.wav")
    config = cfg.Config()
    if cfg.find_model(config, "small") is None:
        pytest.skip("モデルがありません: small")
    # the model of real use where there is one; what is checked here is the same with either
    refine_model = next(m for m in ("large-v3-turbo", "small") if cfg.find_model(config, m))
    env = {k: v for k, v in os.environ.items() if k not in _VARIABLES}
    env.update(HOME=str(tmp_path / "home"), XDG_CACHE_HOME=str(tmp_path / "home" / ".cache"))

    done = subprocess.run(
        ["unshare", "-rn", sys.executable, str(Path(__file__).with_name("netns_check.py")),
         str(tmp_path), str(config.model_dir), str(FIXTURES / "short.wav"), refine_model],
        env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads((tmp_path / "report.json").read_text())

    assert report["canary_seen"], "the capture itself does not work"
    assert report["results"] >= 1 and report["bench"] == 0  # it really ran the models
    assert report["audio_saved"] and report["refine"] == 0
    assert "自分" in report["refined"] and "天気" in report["refined"] and report["audio_left"] == []
    assert report["outbound"] == []
    assert report["listening"] == ["127.0.0.1:8799"]
    left = [p.name for p in (tmp_path / "home").rglob("*") if p.name in ("deviceid", "onnxruntime.db")]
    assert left == []
