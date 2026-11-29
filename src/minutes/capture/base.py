"""The interface of a server-side source. One instance records one device.

start(kind, device_id, on_pcm, on_lost): kind is "loopback" or "mic", device_id None means
the default device. on_pcm(pcm, captured_at) gets int16 16 kHz mono, and both callbacks
may be called from other threads.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Device:
    id: str
    name: str
    default: bool


class Unsupported:
    def __init__(self, reason: str):
        self._reason = reason

    def supported(self):
        return False, self._reason

    def list_devices(self, kind):
        return []

    def start(self, kind, device_id, on_pcm, on_lost):
        raise OSError(self._reason)

    def stop(self):
        pass


def to_mono16k(rate: int, channels: int):
    """A converter from interleaved int16 bytes to 16 kHz mono; keeps state between calls."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)

    def convert(data: bytes) -> np.ndarray:
        mono = np.frombuffer(data, dtype=np.int16).reshape(-1, channels).mean(axis=1).astype(np.int16)
        if not mono.size:
            return mono
        frame = av.AudioFrame.from_ndarray(mono[None, :], format="s16", layout="mono")
        frame.sample_rate = rate
        out = [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)

    return convert
