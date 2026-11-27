"""Audio taken by the server itself (R1b)."""
import platform
import sys

from minutes.capture.base import Unsupported


def create():
    """A new, not yet started source for this PC."""
    if sys.platform == "win32":
        try:
            import pyaudiowpatch  # noqa: F401
        except ImportError:
            return Unsupported("システムの音声を取るライブラリがありません。requirements.txt を入れ直してください。")
        from minutes.capture.windows import WindowsCapture

        return WindowsCapture()
    if "microsoft" in platform.release().lower():
        return Unsupported("WSL からは Windows の音を取れません。システムの音声は Windows で直接動かしたときに使えます。")
    return Unsupported("Linux のシステム音声はまだ対応していません。")
