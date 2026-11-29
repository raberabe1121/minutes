"""Settings (TOML) and the choice of device and model."""
import ctypes
import logging
import os
import sys
import sysconfig
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

_CHOICES = {
    "device": ("auto", "cpu", "cuda"),
    "source_self": ("browser", "server", "off"),
    "source_other": ("tab", "system", "off"),
}
_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json")


@dataclass
class Config:
    # There is deliberately no host setting: the server listens on 127.0.0.1 only.
    language: str = "ja"
    device: str = "auto"
    model: str | None = None
    compute_type: str | None = None
    # half the cores, so that Teams keeps running smoothly next to transcription
    cpu_threads: int = field(default_factory=lambda: max(1, (os.cpu_count() or 2) // 2))
    beam_size: int = 5               # 1 is faster and can be less accurate
    chunk_length: int | None = None  # seconds (30 at most); None uses the model's own
    model_dir: Path = field(default_factory=lambda: Path.home() / "minutes-models")
    model_path: Path | None = None
    save_dir: Path = field(default_factory=lambda: Path.home() / "minutes-data")
    save_audio: bool = False
    source_self: str = "browser"
    source_other: str = "system"
    port: int = 8765
    close_silence_sec: float = 0.6
    padding_sec: float = 0.2
    min_speech_sec: float = 0.3
    max_utterance_sec: float = 15.0
    warn_on_sec: float = 30.0
    warn_off_sec: float = 10.0


def load_config(path: Path | str | None) -> Config:
    if path is None:
        return Config()
    with open(path, "rb") as f:
        values = tomllib.load(f)
    known = {f.name for f in fields(Config)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown setting: {key}")
        if key in _CHOICES and value not in _CHOICES[key]:
            raise ValueError(f"{key} must be one of {', '.join(_CHOICES[key])}: {value!r}")
        if key in ("model_dir", "model_path", "save_dir"):
            values[key] = Path(value).expanduser()
    threads = values.get("cpu_threads", 1)
    if not isinstance(threads, int) or threads < 1:
        raise ValueError(f"cpu_threads must be 1 or more: {threads!r}")
    beam = values.get("beam_size", 1)
    if not isinstance(beam, int) or beam < 1:
        raise ValueError(f"beam_size must be 1 or more: {beam!r}")
    chunk = values.get("chunk_length", 30)
    if not isinstance(chunk, int) or not 1 <= chunk <= 30:
        raise ValueError(f"chunk_length must be from 1 to 30: {chunk!r}")
    return Config(**values)


def _cuda_device_count() -> int:
    import ctranslate2

    return ctranslate2.get_cuda_device_count()


def _load_cuda_libs() -> bool:
    """Load the CUDA libraries installed by requirements-gpu.txt into this process.

    LD_LIBRARY_PATH is read only at process start, so they are opened by full path.
    """
    windows = sys.platform == "win32"
    base = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    pending = []
    for package in ("cublas", "cudnn"):
        folder = base / package / ("bin" if windows else "lib")
        if windows and folder.is_dir():
            os.add_dll_directory(str(folder))
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
        pending += folder.glob("*.dll" if windows else "*.so*")
    while pending:  # the libraries depend on each other, so retry until no progress
        failed = []
        for lib in pending:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(lib)
        if len(failed) == len(pending):
            break
        pending = failed
    names = ("cublas64_12.dll", "cudnn64_9.dll") if windows else ("libcublas.so.12", "libcudnn.so.9")
    try:
        for name in names:
            ctypes.CDLL(name)
    except OSError:
        return False
    return True


def probe_cuda() -> bool:
    if _cuda_device_count() == 0:
        return False
    if not _load_cuda_libs():
        log.warning("GPU はありますが CUDA のライブラリが読めないため、CPU で動かします。"
                    "GPU を使うには requirements-gpu.txt を入れてください。")
        return False
    return True


def resolve_model(config: Config, has_cuda: bool) -> tuple[str, str, str]:
    device = config.device if config.device != "auto" else ("cuda" if has_cuda else "cpu")
    cuda = device == "cuda"
    model = config.model or ("large-v3-turbo" if cuda else "small")
    compute_type = config.compute_type or ("float16" if cuda else "int8")
    return device, model, compute_type


def model_folder(base: Path, model: str) -> Path:
    return base / model.replace("/", "--")


def find_model(config: Config, model: str) -> Path | None:
    """The local folder to load, or None. Nothing is ever downloaded here."""
    folder = config.model_path or model_folder(config.model_dir, model)
    return folder if all((folder / name).is_file() for name in _MODEL_FILES) else None
