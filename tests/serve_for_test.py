"""Run the real server with a fake transcriber, so a test can signal it."""
import sys
from pathlib import Path

import numpy as np

from minutes import server
from minutes.capture.base import Unsupported
from minutes.config import Config
from minutes.pipeline import Transcript


def no_capture():
    return Unsupported("テストでは使わない")


class Fake:
    def transcribe(self, pcm):
        return Transcript("テスト")


def loud():
    return lambda frame: 1.0 if np.abs(frame).max() > 0.01 else 0.0


if __name__ == "__main__":
    config = Config(save_dir=Path(sys.argv[1]), port=int(sys.argv[2]),
                    save_audio=False, refine_after_meeting=False)
    server.run(server.create_app(config, Fake(), loud, no_capture), config)
