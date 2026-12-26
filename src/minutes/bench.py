"""R5: processing time / audio length, peak memory and accuracy for each model.

Each combination runs in its own process, so that memory is measured per model and a crash
(out of memory) does not stop the rest. The audio is split and transcribed utterance by
utterance, as during a meeting, or packed into windows, as `minutes refine` does. The transcript is never printed, logged or passed back:
the audio given to this command may be a real conversation.
"""
import json
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from minutes import config as cfg
from minutes.textrules import letters

DEFAULT_MODELS = ("small", "medium", "large-v3-turbo", "kotoba-tech/kotoba-whisper-v2.0-faster")
_RATE = 16000
_MODE_NAMES = {"meeting": "会議中の方式", "refine": "清書の方式"}


@dataclass
class Combo:
    model: str
    compute_type: str
    device: str
    threads: int
    beam_size: int = 5
    chunk_length: int | None = None
    mode: str = "meeting"  # or "refine"


@dataclass
class BenchRow:
    model: str
    compute_type: str
    device: str
    threads: int
    load_sec: float | None = None
    process_sec: float | None = None
    audio_sec: float | None = None
    peak_mb: float | None = None
    vram_mb: float | None = None
    cer: float | None = None
    utterances: int = 0
    error: str | None = None
    beam_size: int = 5
    chunk_length: int | None = None
    mode: str = "meeting"

    @property
    def ratio(self) -> float | None:
        if self.process_sec is None or not self.audio_sec:
            return None
        return self.process_sec / self.audio_sec


def make_combos(models, device: str, threads, config: cfg.Config, beams=None,
                modes=None) -> list[Combo]:
    """models are "name" or "name:compute_type"."""
    modes = modes or ["meeting"]
    if models:
        wanted = [(model, mode) for model in models for mode in modes]
    else:
        wanted = [(model, mode) for mode in modes
                  for model in (DEFAULT_MODELS if mode == "meeting" else [config.refine_model])]
    combos = []
    for item, mode in wanted:
        name, _, compute_type = item.partition(":")
        compute_type = compute_type or ("float16" if device == "cuda" else "int8")
        combos += [Combo(name, compute_type, device, n, beam, config.chunk_length, mode)
                   for n in threads or [config.cpu_threads]
                   for beam in beams or [config.beam_size]]
    return combos


def cer(reference: str, text: str) -> float:
    """Character error rate. A different spelling (kanji or kana) counts as an error."""
    ref, hyp = letters(reference), letters(text)
    row = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, got in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (expected != got))
    return row[-1] / max(len(ref), 1)


def peak_memory_mb() -> float:
    """The most physical memory this process has used."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / 1024**2
    # VmHWM rather than getrusage: it starts again at zero in a new program
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0]) / 1024


class _Vram:
    """Growth of the GPU memory in use while measuring (other programs disturb it)."""

    def __init__(self):
        self._before = self._most = self._read()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        if self._before is not None:
            self._thread.start()

    @staticmethod
    def _read():
        try:
            done = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True)
            return float(done.stdout.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def _watch(self):
        while not self._stop.wait(0.2):
            self._most = max(self._most, self._read() or 0)

    def stop(self) -> float | None:
        if self._before is None:
            return None
        self._stop.set()
        self._thread.join()
        return max(self._most, self._read() or 0) - self._before


def _utterances(pcm: np.ndarray, config: cfg.Config, speech_prob) -> list:
    from minutes.vad import Segmenter

    segmenter = Segmenter("other", config, speech_prob())
    return segmenter.feed(pcm, 0.0) + segmenter.flush()


def _load_audio(path) -> np.ndarray:
    """Any audio file as int16 16 kHz mono.

    Not faster_whisper.decode_audio: 1.2.1 passes an argument that the pinned av no longer takes.
    """
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=_RATE)
    pieces = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            pieces += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
    pieces += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(pieces)


def measure(audio_path, combo: Combo, reference: str | None, config: cfg.Config,
            transcriber_factory=None, speech_prob=None) -> BenchRow:
    """Measure one combination in this process."""
    from minutes import refine

    if transcriber_factory is None:
        from minutes.transcribe import Transcriber as transcriber_factory
    if speech_prob is None:
        from minutes.vad import SileroSpeechProb as speech_prob
    # model_path is dropped: it would make every candidate load the same folder
    config = replace(config, model=combo.model, compute_type=combo.compute_type,
                     device=combo.device, cpu_threads=combo.threads, model_path=None,
                     beam_size=combo.beam_size, chunk_length=combo.chunk_length)
    if combo.mode == "refine":
        config = refine.segmenter_config(config)
    row = BenchRow(**asdict(combo))
    pcm = _load_audio(audio_path)
    pieces = _utterances(pcm, config, speech_prob)
    if not pieces:
        row.error = "音声の中に発話が見つかりません"
        return row
    vram = _Vram() if combo.device == "cuda" else None
    started = time.perf_counter()
    transcriber = transcriber_factory(config, combo.device == "cuda")
    row.load_sec = time.perf_counter() - started
    started = time.perf_counter()
    if combo.mode == "refine":
        text = "".join(result.text for result in refine.transcribe(pieces, transcriber))
    else:
        text = "".join(transcriber.transcribe(piece.pcm).text for piece in pieces)
    row.process_sec = time.perf_counter() - started
    row.audio_sec = len(pcm) / _RATE
    row.utterances = len(pieces)
    row.peak_mb = peak_memory_mb()
    row.vram_mb = vram.stop() if vram else None
    row.cer = None if reference is None else cer(reference, text)
    return row


def run_bench(audio_path, combos, reference: str | None = None,
              config: cfg.Config | None = None) -> list[BenchRow]:
    config = config or cfg.Config()
    rows = []
    for combo in combos:
        if cfg.find_model(replace(config, model_path=None), combo.model) is None:
            rows.append(BenchRow(**asdict(combo), error=(
                f"モデルがありません。`minutes fetch-model --model {combo.model}` で取得してください")))
            continue
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
        request = {"audio": str(audio_path), "combo": asdict(combo), "reference": reference,
                   "settings": settings}
        done = subprocess.run([sys.executable, "-m", "minutes.bench"], input=json.dumps(request),
                              capture_output=True, encoding="utf-8", errors="replace")
        try:
            rows.append(BenchRow(**json.loads(done.stdout.strip().splitlines()[-1])))
        except (ValueError, IndexError, TypeError):
            last = (done.stderr.strip().splitlines() or ["出力がありません"])[-1]
            rows.append(BenchRow(**asdict(combo),
                                 error=f"失敗しました(終了コード {done.returncode}): {last}"))
    return rows


def format_table(rows) -> str:
    def show(value, form):
        return "-" if value is None else form.format(value)

    lines = []
    for row in rows:
        chunk = "" if row.chunk_length is None else f" / chunk_length {row.chunk_length}"
        lines.append(f"{row.model} / {row.compute_type} / {row.device} / スレッド {row.threads}"
                     f" / beam {row.beam_size}{chunk} / {_MODE_NAMES[row.mode]}")
        if row.error:
            lines.append(f"  エラー: {row.error}")
            continue
        lines.append(
            f"  処理時間÷音声の長さ {show(row.ratio, '{:.2f}')}"
            f"(処理 {show(row.process_sec, '{:.1f}')} 秒、読み込み {show(row.load_sec, '{:.1f}')} 秒、"
            f"発話 {row.utterances} 件)")
        memory = f"  メモリの最大 {show(row.peak_mb, '{:.0f}')} MB"
        if row.vram_mb is not None:
            memory += f"、VRAM の増加 {row.vram_mb:.0f} MB"
        if row.cer is not None:
            memory += f"、文字の誤り率 {row.cer:.1%}"
        lines.append(memory)
    return "\n".join(lines)


def _worker() -> None:
    """One combination, requested on stdin; the row goes to stdout as the last line."""
    from minutes.offline import apply_offline_env

    apply_offline_env()
    request = json.loads(sys.stdin.read())
    combo = Combo(**request["combo"])
    settings = request["settings"]
    for key in ("model_dir", "model_path", "save_dir"):
        if settings[key] is not None:
            settings[key] = Path(settings[key])
    config = cfg.Config(**settings)
    if combo.device == "cuda":
        cfg.probe_cuda()  # loads the CUDA libraries into this process
    try:
        row = measure(request["audio"], combo, request["reference"], config)
    except Exception as error:
        row = BenchRow(**asdict(combo), error=f"{type(error).__name__}: {error}")
    print(json.dumps(asdict(row)))


if __name__ == "__main__":
    _worker()
