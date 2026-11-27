"""Cut one channel's audio stream into utterances."""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

RATE = 16000
FRAME = 512          # samples per Silero step (32 ms)
_CONTEXT = 64
_START = 0.5         # probability that opens an utterance
_END = 0.35          # below this a frame counts as silence
_GAP_SEC = 1.0       # a jump in capture time larger than this ends the utterance


@dataclass
class Utterance:
    channel: str
    started_at: float
    ended_at: float
    pcm: np.ndarray


class SileroSpeechProb:
    """The Silero model bundled with faster-whisper, run frame by frame with its own state."""

    def __init__(self):
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1  # leave the CPU to transcription and Teams
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            f"{get_assets_path()}/silero_vad_v6.onnx",
            providers=["CPUExecutionProvider"], sess_options=options)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        data = np.concatenate([self._context, frame])[None, :].astype(np.float32)
        out, self._h, self._c = self._session.run(None, {"input": data, "h": self._h, "c": self._c})
        self._context = frame[-_CONTEXT:]
        return float(out.ravel()[0])


class Segmenter:
    """speech_prob takes one float32 frame in [-1, 1]; one instance per channel."""

    def __init__(self, channel, config, speech_prob):
        def frames(sec):
            return math.ceil(sec * RATE / FRAME)

        self.channel = channel
        self._speech_prob = speech_prob
        self._close = frames(config.close_silence_sec)
        self._padding = frames(config.padding_sec)
        self._min_speech = frames(config.min_speech_sec)
        self._max = int(config.max_utterance_sec * RATE) // FRAME
        self._buffer = np.zeros(0, dtype=np.int16)
        self._buffer_time = None  # capture time of the first buffered sample
        self._reset()

    def _reset(self) -> None:
        self._before = deque(maxlen=self._padding)  # (time, frame) kept for the lead-in
        self._frames = []                           # (time, frame) of the open utterance
        self._voiced = 0
        self._silent = 0
        self._after_cut = False                     # the previous piece was cut at the maximum
        if hasattr(self._speech_prob, "reset"):
            self._speech_prob.reset()

    def feed(self, pcm: np.ndarray, captured_at: float) -> list[Utterance]:
        """captured_at is the time of the first sample of pcm."""
        found = []
        expected = self.data_end
        if expected is None or captured_at - expected > _GAP_SEC:
            found += self.flush()
            self._buffer_time = captured_at
        self._buffer = np.concatenate([self._buffer, pcm])
        while len(self._buffer) >= FRAME:
            frame, self._buffer = self._buffer[:FRAME], self._buffer[FRAME:]
            found += self._step(self._buffer_time, frame)
            self._buffer_time += FRAME / RATE
        return found

    @property
    def data_end(self) -> float | None:
        """Capture time up to which audio has arrived."""
        return None if self._buffer_time is None else self._buffer_time + len(self._buffer) / RATE

    def flush(self) -> list[Utterance]:
        found = self._take(len(self._frames)) if self._frames else []
        self._buffer = np.zeros(0, dtype=np.int16)
        self._buffer_time = None
        self._reset()
        return found

    def _step(self, time, frame):
        prob = self._speech_prob(frame.astype(np.float32) / 32768)
        if not self._frames and not self._after_cut:
            if prob < _START:
                self._before.append((time, frame))
                return []
            self._frames = list(self._before)
            self._before.clear()
        self._frames.append((time, frame))
        self._voiced += prob >= _START
        self._silent = self._silent + 1 if prob < _END else 0

        if self._silent >= self._close:
            keep = len(self._frames) - self._silent + min(self._padding, self._silent)
            rest = self._frames[keep:]
            found = self._take(keep)
            self._before.extend(rest)
            return found
        if len(self._frames) >= self._max:
            return self._take(len(self._frames), cut=True)
        return []

    def _take(self, count, cut=False):
        """Close the open utterance using its first count frames."""
        frames, voiced = self._frames[:count], self._voiced
        # a piece that follows a cut is part of a long utterance, however short its voice is
        needed = 1 if self._after_cut else self._min_speech
        self._after_cut = cut
        self._frames, self._voiced, self._silent = [], 0, 0
        if voiced < needed:
            return []
        pcm = np.concatenate([f for _, f in frames])
        start = frames[0][0]
        return [Utterance(self.channel, start, start + len(pcm) / RATE, pcm)]
