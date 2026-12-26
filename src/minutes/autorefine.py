"""Run `minutes refine` after each meeting, in a process of its own: its memory is free again
afterwards, and a crash does not touch the server. Use from the event loop only."""
import asyncio
import logging
import subprocess
import sys
from collections import deque

log = logging.getLogger(__name__)


def refine_command(config_path):
    settings = [] if config_path is None else ["--config", str(config_path)]
    return lambda folder: [sys.executable, "-m", "minutes", "refine", str(folder), *settings]


# Ctrl+C in the terminal is for the server, which then stops this program itself
_OWN_GROUP = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
              else {"start_new_session": True})


class AutoRefine:
    """One meeting at a time, and none while another meeting is being transcribed."""

    def __init__(self, command, on_event):
        self._command = command
        self._on_event = on_event
        self._waiting = deque()  # the first one is being refined, if any
        self._held = False
        self._stopped = False    # the running program was stopped by us
        self._process = None
        self._task = None
        self.last = None         # the latest event, for pages opened later

    def add(self, folder) -> None:
        self._waiting.append(folder)
        self._go()

    def hold(self) -> None:
        """A meeting begins: it needs the CPU more. The audio stays, so nothing is lost."""
        self._held = True
        if self._stop():
            self._tell("waiting", "会議が始まったので、清書を止めました。会議のあとに初めからやり直します。")

    def release(self) -> None:
        self._held = False
        self._go()

    async def close(self) -> None:
        self._held = True
        self._stop()
        if self._task is not None:
            await self._task
        for folder in self._waiting:
            log.warning("清書が終わっていません。あとで実行してください: minutes refine %s", folder)
        self._waiting.clear()

    def _stop(self) -> bool:
        if self._task is None or self._task.done() or self._stopped:
            return False
        self._stopped = True
        if self._process is not None and self._process.returncode is None:
            self._process.terminate()
        return True

    def _go(self):
        if self._waiting and not self._held and (self._task is None or self._task.done()):
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def _run(self):
        while self._waiting and not self._held:
            folder = self._waiting[0]
            self._stopped = False
            if not (folder / "audio.jsonl").is_file():  # nothing was recorded
                self._waiting.popleft()
                continue
            self._tell("running", f"清書しています: {folder}")
            code = await self._execute(folder)
            if code == 0:
                self._tell("done", f"清書しました: {folder / 'transcript.refined.md'}")
            elif self._stopped:
                continue  # still the first in line
            else:
                self._tell("failed", "清書に失敗しました。理由は、サーバーを起動した画面に出ています。"
                                     f"やり直すには `minutes refine {folder}` を実行してください。")
            self._waiting.popleft()

    async def _execute(self, folder):
        try:
            # its messages go to the server's terminal; they never contain the transcript
            self._process = await asyncio.create_subprocess_exec(
                *self._command(folder), stdin=subprocess.DEVNULL, **_OWN_GROUP)
        except OSError:
            log.exception("could not start refining")
            return None
        if self._stopped:  # while it was being started
            self._process.terminate()
        try:
            return await self._process.wait()
        finally:
            self._process = None

    def _tell(self, state, message):
        self.last = {"type": "refine", "state": state, "message": message}
        self._on_event(self.last)
