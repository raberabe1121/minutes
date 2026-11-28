"""ONNX Runtime's own builds send telemetry to Microsoft unless told not to before it starts."""
import os
import subprocess
import sys

import pytest

ENTRIES = [
    # the commands call this first
    "from minutes.offline import apply_offline_env; apply_offline_env(); import onnxruntime",
    # a module used directly, as tests and scripts do
    "from minutes.vad import SileroSpeechProb; SileroSpeechProb()",
]


@pytest.mark.parametrize("code", ENTRIES)
def test_telemetry_is_off_before_onnxruntime_starts(tmp_path, code):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env.update(HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path / "cache"),
               USERPROFILE=str(tmp_path), LOCALAPPDATA=str(tmp_path / "local"))
    # checked first, so that a regression is caught without ONNX Runtime ever starting
    first = "import os, minutes; assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'\n"
    done = subprocess.run([sys.executable, "-c", first + code], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    # with telemetry on, a device id and a queue of events appear on disk
    left = [p.name for p in tmp_path.rglob("*") if p.name in ("deviceid", "onnxruntime.db")]
    assert left == []
