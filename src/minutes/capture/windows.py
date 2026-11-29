"""WASAPI through PyAudioWPatch: loopback of an output device, or a microphone."""
import logging
import threading
import time

from minutes.capture.base import Device, to_mono16k

log = logging.getLogger(__name__)


class WindowsCapture:
    def __init__(self, poll_sec: float = 1.0):
        self._poll = poll_sec
        self._audio = self._stream = None
        self._stopped = threading.Event()

    def supported(self):
        return True, None

    def list_devices(self, kind):
        import pyaudiowpatch

        audio = pyaudiowpatch.PyAudio()
        try:
            default = self._default(audio, kind)
            return [Device(d["name"], d["name"], default is not None and d["index"] == default["index"])
                    for d in self._devices(audio, kind)]
        finally:
            audio.terminate()

    def start(self, kind, device_id, on_pcm, on_lost):
        import pyaudiowpatch

        self._audio = pyaudiowpatch.PyAudio()
        try:
            if device_id is None:
                info = self._default(self._audio, kind)
            else:
                info = next((d for d in self._devices(self._audio, kind) if d["name"] == device_id), None)
            if info is None:
                raise LookupError(f"装置が見つかりません: {device_id or '既定の装置'}")
            rate, channels = int(info["defaultSampleRate"]), info["maxInputChannels"]
            convert = to_mono16k(rate, channels)

            def callback(data, frame_count, time_info, status):
                try:
                    pcm = convert(data)
                    if pcm.size:
                        on_pcm(pcm, time.time() - len(pcm) / 16000)
                except Exception:
                    log.exception("capture callback failed")
                return None, pyaudiowpatch.paContinue

            self._stream = self._audio.open(
                format=pyaudiowpatch.paInt16, channels=channels, rate=rate, input=True,
                input_device_index=info["index"], frames_per_buffer=rate // 50,
                stream_callback=callback)
        except Exception:
            self.stop()
            raise
        self._stopped = threading.Event()
        threading.Thread(target=self._watch, args=(self._stream, self._stopped, on_lost),
                         daemon=True).start()

    def stop(self):
        self._stopped.set()
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except OSError:
                log.warning("could not close the stream (device removed?)")
            self._stream = None
        if self._audio is not None:
            self._audio.terminate()
            self._audio = None

    def _watch(self, stream, stopped, on_lost):
        # Silence delivers no data on loopback, so only the stream state tells that it died.
        while not stopped.wait(self._poll):
            try:
                alive = stream.is_active()
            except OSError:
                alive = False
            if not alive and not stopped.is_set():
                on_lost()
                return

    def _devices(self, audio, kind):
        if kind == "loopback":
            return list(audio.get_loopback_device_info_generator())
        host = self._wasapi(audio)["index"]
        found = (audio.get_device_info_by_index(i) for i in range(audio.get_device_count()))
        return [d for d in found
                if d["hostApi"] == host and d["maxInputChannels"] > 0 and not d["isLoopbackDevice"]]

    def _default(self, audio, kind):
        try:
            if kind == "loopback":
                return audio.get_default_wasapi_loopback()
            index = self._wasapi(audio)["defaultInputDevice"]
            return audio.get_device_info_by_index(index) if index >= 0 else None
        except (OSError, LookupError):
            return None

    def _wasapi(self, audio):
        import pyaudiowpatch

        return audio.get_host_api_info_by_type(pyaudiowpatch.paWASAPI)
