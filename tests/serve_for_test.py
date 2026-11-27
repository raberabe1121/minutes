"""Run the real server with a fake transcriber, so a test can signal it."""
import sys
from pathlib import Path

import numpy as np

from minutes import server
from minutes.config import Config


class Fake:
    def transcribe(self, pcm):
        return "テスト"


def loud():
    return lambda frame: 1.0 if np.abs(frame).max() > 0.01 else 0.0


if __name__ == "__main__":
    config = Config(save_dir=Path(sys.argv[1]), port=int(sys.argv[2]))
    server.run(server.create_app(config, Fake(), loud), config)
