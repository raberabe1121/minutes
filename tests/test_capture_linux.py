"""LinuxCapture against fake pactl and parec commands. Nothing is recorded here."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from minutes import capture
from minutes.capture.base import Device
from minutes.capture.linux import LinuxCapture

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="uses fake POSIX commands")

SPEAKERS = "alsa_output.pci.analog-stereo"
USB = "alsa_output.usb.headset"
MIC = "alsa_input.pci.analog-stereo"
USB_MIC = "alsa_input.usb.headset"

PACTL = '''
import os, sys
from pathlib import Path
state = Path(os.environ["FAKE_PULSE"])
if os.environ.get("LC_ALL") != "C":
    sys.exit("expected the C locale: translated output cannot be parsed")
if (state / "no-server").exists():
    sys.exit("Connection failure: Connection refused")
sources = [line.split("|") for line in (state / "sources").read_text("utf-8").splitlines()]
out = ""
if sys.argv[1:] == ["info"]:
    out = "Server String: %s\\nServer Name: fake\\nDefault Sink: %s\\nDefault Source: %s\\n" % (
        os.environ.get("FAKE_SERVER", "/run/user/1000/pulse/native"),
        os.environ["FAKE_SINK"], os.environ["FAKE_SOURCE"])
elif sys.argv[1:] == ["list", "short", "sources"]:
    out = "".join("%d\\t%s\\tmodule\\ts16le 2ch 48000Hz\\tIDLE\\n" % (i, n) for i, (n, _) in enumerate(sources))
elif sys.argv[1:] == ["list", "sources"]:
    out = "".join("Source #%d\\n\\tState: IDLE\\n\\tName: %s\\n\\tDescription: %s\\n\\tProperties:\\n"
                  "\\t\\tdevice.description = \\"x\\"\\n\\n" % (i, n, d) for i, (n, d) in enumerate(sources))
else:
    sys.exit("unexpected arguments")
sys.stdout.buffer.write(out.encode("utf-8"))
'''

PAREC = '''
import os, sys, time
from pathlib import Path
state = Path(os.environ["FAKE_PULSE"])
(state / "parec-args").write_text(" ".join(sys.argv[1:]))
(state / "parec-pid").write_text(str(os.getpid()))
data = (1234).to_bytes(2, "little", signed=True) * 1600
for piece in (data[:3], data[3:]):          # a sample split between two reads
    sys.stdout.buffer.write(piece)
    sys.stdout.buffer.flush()
    time.sleep(0.05)
while not (state / "parec-exit").exists():
    time.sleep(0.01)
'''


def set_sources(folder, *items):
    (folder / "sources").write_text("".join(f"{n}|{d}\n" for n, d in items), "utf-8")


@pytest.fixture
def pulse(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("pactl", PACTL), ("parec", PAREC)):
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))  # the real commands must never run
    monkeypatch.setenv("FAKE_PULSE", str(tmp_path))
    monkeypatch.setenv("FAKE_SINK", SPEAKERS)
    monkeypatch.setenv("FAKE_SOURCE", MIC)
    monkeypatch.setenv("LC_ALL", "ja_JP.UTF-8")

    set_sources(tmp_path, (f"{SPEAKERS}.monitor", "内蔵スピーカーのモニター"), (f"{USB}.monitor", "Monitor of USB Headset"),
                (MIC, "内蔵マイク"), (USB_MIC, "USB Headset Mic"))
    return tmp_path


class Heard:
    def __init__(self):
        self.pieces, self.times, self.lost = [], [], 0

    def pcm(self, pcm, captured_at):
        self.pieces.append(pcm)
        self.times.append(captured_at)

    def gone(self):
        self.lost += 1

    def samples(self):
        return np.concatenate(self.pieces) if self.pieces else np.zeros(0, dtype=np.int16)


def wait_for(condition, seconds=5):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def alive(pid):
    """Still running. A process that ended but is not yet reaped (state Z) does not count."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@pytest.fixture
def source():
    made = LinuxCapture(poll_sec=0.05)
    yield made
    made.stop()


def test_monitors_are_loopback_and_other_sources_are_microphones(pulse, source):
    assert source.supported() == (True, None)
    assert source.list_devices("loopback") == [
        Device(f"{SPEAKERS}.monitor", "内蔵スピーカーのモニター", True),
        Device(f"{USB}.monitor", "Monitor of USB Headset", False)]
    assert source.list_devices("mic") == [
        Device(MIC, "内蔵マイク", True), Device(USB_MIC, "USB Headset Mic", False)]


@pytest.mark.parametrize("kind, chosen, used", [
    ("loopback", None, f"{SPEAKERS}.monitor"),
    ("loopback", f"{USB}.monitor", f"{USB}.monitor"),
    ("mic", None, MIC),
    ("mic", USB_MIC, USB_MIC)])
def test_audio_of_the_chosen_device_arrives_as_16k_mono(pulse, source, kind, chosen, used):
    heard = Heard()
    before = time.time()
    source.start(kind, chosen, heard.pcm, heard.gone)
    wait_for(lambda: len(heard.samples()) == 1600)
    assert heard.samples().dtype == np.int16 and set(heard.samples()) == {1234}
    assert before - 1 < heard.times[0] <= time.time()
    args = (pulse / "parec-args").read_text().split()
    for expected in (f"--device={used}", "--format=s16le", "--rate=16000", "--channels=1"):
        assert expected in args
    assert any(a.startswith("--latency-msec=") for a in args)


def test_parec_ending_is_reported_once(pulse, source):
    heard = Heard()
    source.start("loopback", None, heard.pcm, heard.gone)
    wait_for(lambda: len(heard.samples()))
    (pulse / "parec-exit").touch()
    wait_for(lambda: heard.lost)
    time.sleep(0.2)
    assert heard.lost == 1


def test_a_removed_device_is_reported_and_recording_ends(pulse, source):
    # the sound server may move the stream to another source (a microphone) instead of ending it
    heard = Heard()
    source.start("loopback", f"{USB}.monitor", heard.pcm, heard.gone)
    wait_for(lambda: len(heard.samples()))
    pid = int((pulse / "parec-pid").read_text())
    set_sources(pulse, (f"{SPEAKERS}.monitor", "s"), (MIC, "m"))
    wait_for(lambda: heard.lost)
    wait_for(lambda: not alive(pid))
    assert heard.lost == 1


def test_stop_ends_parec_and_reports_nothing(pulse, source):
    heard = Heard()
    source.start("mic", None, heard.pcm, heard.gone)
    wait_for(lambda: len(heard.samples()))
    pid = int((pulse / "parec-pid").read_text())
    threads = threading.active_count()
    source.stop()
    assert not alive(pid) and threading.active_count() < threads
    time.sleep(0.2)
    assert heard.lost == 0
    source.stop()  # twice is fine


@pytest.mark.parametrize("kind, chosen", [("loopback", "gone.monitor"), ("loopback", MIC),
                                          ("mic", f"{SPEAKERS}.monitor")])
def test_a_device_that_is_not_there_is_an_error(pulse, source, kind, chosen):
    with pytest.raises(LookupError):
        source.start(kind, chosen, lambda *a: None, lambda: None)
    assert not (pulse / "parec-pid").exists()


def test_without_pulseaudio_utils(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    ok, reason = LinuxCapture().supported()
    assert not ok and "pulseaudio-utils" in reason
    with pytest.raises(OSError):
        LinuxCapture().start("loopback", None, lambda *a: None, lambda: None)


def test_without_a_sound_server(pulse, source):
    (pulse / "no-server").touch()
    ok, reason = source.supported()
    assert not ok and "サウンドサーバー" in reason
    with pytest.raises(OSError):
        source.start("loopback", None, lambda *a: None, lambda: None)


def test_linux_gets_this_source(pulse, monkeypatch):
    monkeypatch.setattr(capture.platform, "release", lambda: "5.14.0-503.el9.x86_64")
    made = capture.create()
    assert isinstance(made, LinuxCapture) and made.supported() == (True, None)


@pytest.mark.parametrize("address", ["tcp:192.168.1.5:4713", "tcp6:[fd00::5]:4713", "otherpc",
                                     "{0123abcd}tcp:otherpc:4713"])
def test_a_sound_server_on_the_network_is_refused(pulse, source, monkeypatch, address):
    monkeypatch.setenv("FAKE_SERVER", address)  # audio would cross the network
    ok, reason = source.supported()
    assert not ok and "別の PC" in reason
    with pytest.raises(OSError):
        source.start("mic", None, lambda *a: None, lambda: None)
    assert not (pulse / "parec-pid").exists()


@pytest.mark.parametrize("address", ["unix:/run/user/1000/pulse/native", "{0123abcd}unix:/tmp/pulse/native"])
def test_a_local_sound_server_is_accepted(pulse, source, monkeypatch, address):
    monkeypatch.setenv("FAKE_SERVER", address)
    assert source.supported() == (True, None)
