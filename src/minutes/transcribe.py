"""faster-whisper, loaded from a local folder only."""
import numpy as np

from minutes import config as cfg
from minutes import textrules
from minutes.pipeline import Transcript


def split_segments(segments, config: cfg.Config) -> Transcript:
    kept, dropped = [], []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        reason = textrules.drop_reason(segment, config)
        if reason is None:
            kept.append(text)
        else:
            dropped.append((reason, text))
    return Transcript("".join(kept), dropped)


class Transcriber:
    def __init__(self, config: cfg.Config, has_cuda: bool):
        from faster_whisper import WhisperModel

        self.device, self.model, self.compute_type = cfg.resolve_model(config, has_cuda)
        folder = cfg.find_model(config, self.model)
        if folder is None:
            raise FileNotFoundError(f"model not found: {self.model}")
        self._config = config
        self._whisper = WhisperModel(str(folder), device=self.device,
                                     compute_type=self.compute_type,
                                     cpu_threads=config.cpu_threads, local_files_only=True)

    def transcribe(self, pcm: np.ndarray) -> Transcript:
        config = self._config
        silence = config.hallucination_silence_threshold or None
        segments, _ = self._whisper.transcribe(
            pcm.astype(np.float32) / 32768, language=config.language,
            condition_on_previous_text=False,
            beam_size=config.beam_size, chunk_length=config.chunk_length,
            hotwords=", ".join(config.terms) or None,
            # the silence threshold only works with word timestamps, which cost extra time
            word_timestamps=silence is not None, hallucination_silence_threshold=silence,
            # no_speech_prob stays near 0 on pure noise with large-v3-turbo, which then invents
            # a stock sentence. Cutting non-speech first is what keeps that out of the record.
            vad_filter=True)
        return split_segments(segments, config)
