"""faster-whisper, loaded from a local folder only."""
import numpy as np

from minutes import config as cfg

_NO_SPEECH = 0.6  # above this, text is most likely invented from noise


def join_segments(segments) -> str:
    return "".join(s.text.strip() for s in segments if s.no_speech_prob <= _NO_SPEECH)


class Transcriber:
    def __init__(self, config: cfg.Config, has_cuda: bool):
        from faster_whisper import WhisperModel

        self.device, self.model, self.compute_type = cfg.resolve_model(config, has_cuda)
        folder = cfg.find_model(config, self.model)
        if folder is None:
            raise FileNotFoundError(f"model not found: {self.model}")
        self._language = config.language
        self._beam_size, self._chunk_length = config.beam_size, config.chunk_length
        self._whisper = WhisperModel(str(folder), device=self.device,
                                     compute_type=self.compute_type,
                                     cpu_threads=config.cpu_threads, local_files_only=True)

    def transcribe(self, pcm: np.ndarray) -> str:
        segments, _ = self._whisper.transcribe(
            pcm.astype(np.float32) / 32768, language=self._language,
            condition_on_previous_text=False,
            beam_size=self._beam_size, chunk_length=self._chunk_length,
            # no_speech_prob stays near 0 on pure noise with large-v3-turbo, which then invents
            # a stock sentence. Cutting non-speech first is what keeps that out of the record.
            vad_filter=True)
        return join_segments(segments)
