"""PipeWire / PulseAudio through pactl and parec: the monitor of an output device, or a microphone.

Both commands come from pulseaudio-utils and work with PipeWire's PulseAudio service too.
The sound server resamples, so parec already delivers 16 kHz mono. Unlike WASAPI loopback,
a monitor keeps delivering silence while nothing is played.
"""
import logging
import os
import re
import shutil
import subprocess
import threading
import time

import numpy as np

from minutes.capture.base import Device

log = logging.getLogger(__name__)

_RATE = 16000
_CHUNK = 640  # bytes, 20 ms


def _pactl(*args) -> str:
    # the C locale, because the labels of the output are translated
    try:
        done = subprocess.run(["pactl", *args], capture_output=True, timeout=3,
                              env={**os.environ, "LC_ALL": "C"})
    except subprocess.TimeoutExpired as error:
        raise OSError("pactl が応答しません") from error
    if done.returncode != 0:
        raise OSError(f"pactl が失敗しました: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout.decode("utf-8", "replace")


def _names() -> list[str]:
    return [line.split("\t")[1] for line in _pactl("list", "short", "sources").splitlines() if "\t" in line]


def _descriptions() -> dict[str, str]:
    found, name = {}, None
    for line in _pactl("list", "sources").splitlines():
        if match := re.match(r"\s+Name: (.+)", line):
            name = match[1]
        elif name and (match := re.match(r"\s+Description: (.+)", line)):
            found[name] = match[1]
    return found


def _default(kind) -> str | None:
    label = "Default Sink: " if kind == "loopback" else "Default Source: "
    for line in _pactl("info").splitlines():
        if line.startswith(label):
            name = line.removeprefix(label)
            return f"{name}.monitor" if kind == "loopback" else name
    return None


def _is_local(info: str) -> bool:
    """Whether the sound server is on this PC. PULSE_SERVER or client.conf can name another."""
    for line in info.splitlines():
        if line.startswith("Server String: "):
            address = re.sub(r"^\{[^}]*\}", "", line.removeprefix("Server String: "))
            return address.startswith(("/", "unix:"))
    return False


def _of_kind(kind) -> list[str]:
    return [n for n in _names() if n.endswith(".monitor") == (kind == "loopback")]


class LinuxCapture:
    def __init__(self, poll_sec: float = 1.0):
        self._poll = poll_sec
        self._process = None
        self._threads = []
        self._stopped = threading.Event()

    def supported(self):
        if not (shutil.which("pactl") and shutil.which("parec")):
            return False, "pactl / parec がありません。pulseaudio-utils を入れると使えます。"
        try:
            info = _pactl("info")
        except OSError:
            return False, "サウンドサーバー(PipeWire / PulseAudio)に接続できません。"
        if not _is_local(info):
            return False, "サウンドサーバーが別の PC を指しているため使いません(PULSE_SERVER の設定を確認してください)。"
        return True, None

    def list_devices(self, kind):
        if not self.supported()[0]:
            return []
        default, described = _default(kind), _descriptions()
        return [Device(n, described.get(n, n), n == default) for n in _of_kind(kind)]

    def start(self, kind, device_id, on_pcm, on_lost):
        ok, reason = self.supported()
        if not ok:
            raise OSError(reason)
        device = device_id or _default(kind)
        if device not in _of_kind(kind):
            raise LookupError(f"装置が見つかりません: {device_id or '既定の装置'}")
        self._process = subprocess.Popen(
            ["parec", f"--device={device}", "--format=s16le", f"--rate={_RATE}", "--channels=1",
             "--latency-msec=20"], stdout=subprocess.PIPE)
        self._stopped = stopped = threading.Event()
        once = threading.Lock()

        def lost():
            # reached from both threads; report once, and not after a deliberate stop
            if once.acquire(blocking=False) and not stopped.is_set():
                on_lost()

        self._threads = [
            threading.Thread(target=self._read, args=(self._process, on_pcm, lost), daemon=True),
            threading.Thread(target=self._watch, args=(self._process, device, stopped, lost), daemon=True)]
        for thread in self._threads:
            thread.start()

    def stop(self):
        self._stopped.set()
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        for thread in self._threads:
            thread.join(timeout=5)
        self._process.stdout.close()
        self._process, self._threads = None, []

    def _read(self, process, on_pcm, lost):
        rest = b""
        while data := process.stdout.read1(_CHUNK):
            data = rest + data
            even = len(data) // 2 * 2
            data, rest = data[:even], data[even:]
            if not data:
                continue
            pcm = np.frombuffer(data, dtype="<i2").astype(np.int16)
            try:
                on_pcm(pcm, time.time() - len(pcm) / _RATE)
            except Exception:
                log.exception("capture callback failed")
        lost()

    def _watch(self, process, device, stopped, lost):
        # When a device is removed the server may move the stream to another source, even a
        # microphone, without ending parec. So check that the chosen device is still there.
        while not stopped.wait(self._poll):
            try:
                present = device in _names()
            except OSError:
                continue  # if the server is gone, parec ends and the reader reports it
            if not present and not stopped.is_set():
                process.terminate()
                lost()
                return
