import sys
import threading
import types

import numpy as np
import pytest

from minutes import capture
from minutes.capture.base import Device, Unsupported, to_mono16k
from minutes.capture.windows import WindowsCapture

RATE = 16000


class FakeStream:
    def __init__(self, callback):
        self.callback, self.active, self.closed = callback, True, False

    def is_active(self):
        return self.active

    def stop_stream(self):
        self.active = False

    def close(self):
        self.closed = True


def device(index, name, loopback=False, channels=2, host=1, rate=48000.0):
    return {"index": index, "name": name, "isLoopbackDevice": loopback, "maxInputChannels": channels,
            "hostApi": host, "defaultSampleRate": rate}


class FakePyAudio:
    devices = [device(0, "Mic (MME)", host=0), device(1, "Speakers", channels=0),
               device(2, "Speakers [Loopback]", loopback=True),
               device(3, "Headset [Loopback]", loopback=True),
               device(4, "Headset Mic", channels=1, rate=44100.0), device(5, "Array Mic")]
    opened = []

    def get_host_api_info_by_type(self, kind):
        return {"index": 1, "defaultInputDevice": 4}

    def get_default_wasapi_loopback(self):
        return self.devices[2]

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, index):
        return self.devices[index]

    def get_loopback_device_info_generator(self):
        return (d for d in self.devices if d["isLoopbackDevice"])

    def open(self, **kwargs):
        stream = FakeStream(kwargs["stream_callback"])
        FakePyAudio.opened.append((kwargs, stream))
        return stream

    def terminate(self):
        pass


@pytest.fixture
def pyaudio(monkeypatch):
    module = types.SimpleNamespace(PyAudio=FakePyAudio, paWASAPI=13, paInt16=8, paContinue=0)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", module)
    FakePyAudio.opened = []
    return module


def sine(rate, sec, channels):
    mono = (8000 * np.sin(2 * np.pi * 440 * np.arange(int(rate * sec)) / rate)).astype(np.int16)
    return np.repeat(mono, channels)


@pytest.mark.parametrize("rate, channels", [(48000, 2), (44100, 1), (16000, 2), (48000, 8)])
def test_device_format_becomes_16k_mono(rate, channels):
    convert = to_mono16k(rate, channels)
    audio = sine(rate, 2, channels)
    step = rate // 50 * channels  # 20 ms callbacks
    out = np.concatenate([convert(audio[i:i + step].tobytes()) for i in range(0, len(audio), step)])
    assert out.dtype == np.int16
    assert abs(len(out) - 2 * RATE) < RATE * 0.05
    spectrum = np.abs(np.fft.rfft(out[1000:17000]))
    assert abs(np.argmax(spectrum) - 440) <= 1


def test_lists_loopback_devices_with_default(pyaudio):
    assert WindowsCapture().list_devices("loopback") == [
        Device("Speakers [Loopback]", "Speakers [Loopback]", True),
        Device("Headset [Loopback]", "Headset [Loopback]", False)]


def test_lists_wasapi_microphones_only(pyaudio):
    assert WindowsCapture().list_devices("mic") == [
        Device("Headset Mic", "Headset Mic", True), Device("Array Mic", "Array Mic", False)]


@pytest.mark.parametrize("kind, chosen, index, rate, channels", [
    ("loopback", None, 2, 48000, 2),
    ("loopback", "Headset [Loopback]", 3, 48000, 2),
    ("mic", None, 4, 44100, 1),
])
def test_records_from_chosen_device(pyaudio, kind, chosen, index, rate, channels):
    got = []
    source = WindowsCapture()
    source.start(kind, chosen, lambda pcm, at: got.append((pcm, at)), lambda: None)
    [(kwargs, stream)] = FakePyAudio.opened
    assert (kwargs["input_device_index"], kwargs["rate"], kwargs["channels"]) == (index, rate, channels)
    data = sine(rate, 0.5, channels).tobytes()
    assert stream.callback(data, len(data) // 2 // channels, None, 0) == (None, pyaudio.paContinue)
    [(pcm, at)] = got
    assert abs(len(pcm) - RATE // 2) < 400 and at > 0
    source.stop()
    assert stream.closed
    source.stop()


def test_unknown_device_is_an_error(pyaudio):
    with pytest.raises(LookupError):
        WindowsCapture().start("loopback", "gone", lambda *a: None, lambda: None)


def test_lost_device_is_reported_once(pyaudio):
    lost = threading.Event()
    calls = []
    source = WindowsCapture(poll_sec=0.01)
    source.start("loopback", None, lambda *a: None, lambda: (calls.append(1), lost.set()))
    FakePyAudio.opened[0][1].active = False
    assert lost.wait(2)
    source.stop()
    assert calls == [1]


def test_stop_is_not_reported_as_lost(pyaudio):
    calls = []
    source = WindowsCapture(poll_sec=0.01)
    source.start("loopback", None, lambda *a: None, lambda: calls.append(1))
    source.stop()
    threading.Event().wait(0.05)
    assert calls == []


def test_wsl_is_unsupported_with_reason(monkeypatch):
    monkeypatch.setattr(capture.sys, "platform", "linux")
    monkeypatch.setattr(capture.platform, "release", lambda: "6.18-microsoft-standard-WSL2")
    source = capture.create()
    ok, reason = source.supported()
    assert not ok and "WSL" in reason
    assert isinstance(source, Unsupported)


def test_windows_gets_wasapi(monkeypatch, pyaudio):
    monkeypatch.setattr(capture.sys, "platform", "win32")
    assert capture.create().supported() == (True, None)


def test_windows_without_the_library_says_so(monkeypatch):
    monkeypatch.setattr(capture.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", None)
    ok, reason = capture.create().supported()
    assert not ok and "requirements.txt" in reason


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
def test_real_loopback_devices_are_listed():
    assert WindowsCapture().list_devices("loopback")
