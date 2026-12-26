"""Refining by itself after a meeting. The refine command is replaced by small programs."""
import asyncio
import sys

import pytest

from minutes import __main__, server
from minutes import config as cfg
from minutes.autorefine import AutoRefine, refine_command
from serve_for_test import Fake, loud, no_capture
from test_server import connect, frame, speech, until

DONE = "import sys, pathlib; pathlib.Path(sys.argv[1], 'transcript.refined.md').write_text('x')"
FAIL = "import sys; sys.exit(1)"
# the first run hangs until it is stopped; the next one finishes
SLOW_ONCE = ("import sys, pathlib, time; f = pathlib.Path(sys.argv[1]); again = (f / 'began').exists()\n"
             "(f / 'began').touch()\nif not again: time.sleep(60)\n" + DONE)


def program(code):
    return lambda folder: [sys.executable, "-c", code, str(folder)]


def recorded(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "audio.jsonl").touch()
    return folder


async def wait_for(condition):
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
async def make():
    made = []

    def create(code):
        events = []
        made.append(AutoRefine(program(code), events.append))
        return made[-1], events

    yield create
    for refiner in made:
        await refiner.close()


def states(events):
    return [e["state"] for e in events]


async def test_meetings_are_refined_one_after_another(tmp_path, make):
    refiner, events = make(DONE)
    folders = [recorded(tmp_path, n) for n in ("a", "b")]
    for folder in folders:
        refiner.add(folder)
    await wait_for(lambda: len(events) == 4)
    assert states(events) == ["running", "done", "running", "done"]
    assert all((f / "transcript.refined.md").exists() for f in folders)
    assert "transcript.refined.md" in events[1]["message"]


async def test_a_failure_is_reported_and_the_next_one_still_runs(tmp_path, make):
    refiner, events = make(FAIL)
    refiner.add(recorded(tmp_path, "a"))
    refiner.add(recorded(tmp_path, "b"))
    await wait_for(lambda: len(events) == 4)
    assert states(events) == ["running", "failed"] * 2
    assert "minutes refine" in events[1]["message"]


async def test_a_new_meeting_stops_refining_which_starts_again_afterwards(tmp_path, make):
    refiner, events = make(SLOW_ONCE)
    folder = recorded(tmp_path, "a")
    refiner.add(folder)
    await wait_for((folder / "began").exists)
    refiner.hold()
    refiner.release()  # at once: the stopped run must not count as a failure
    await wait_for(lambda: "done" in states(events))
    assert states(events) == ["running", "waiting", "running", "done"]


async def test_nothing_starts_while_a_meeting_is_open(tmp_path, make):
    refiner, events = make(DONE)
    refiner.hold()
    refiner.add(recorded(tmp_path, "a"))
    await asyncio.sleep(0.1)
    assert events == []
    refiner.release()
    await wait_for(lambda: states(events) == ["running", "done"])


async def test_a_meeting_without_audio_is_passed_over(tmp_path, make):
    refiner, events = make(DONE)
    (tmp_path / "silent").mkdir()
    refiner.add(tmp_path / "silent")
    refiner.add(recorded(tmp_path, "b"))
    await wait_for(lambda: states(events) == ["running", "done"])


async def test_closing_stops_the_program_that_is_running(tmp_path, make):
    refiner, events = make(SLOW_ONCE)
    folder = recorded(tmp_path, "a")
    refiner.add(folder)
    await wait_for((folder / "began").exists)
    async with asyncio.timeout(5):
        await refiner.close()
    assert not (folder / "transcript.refined.md").exists() and states(events) == ["running"]


def test_the_command_is_minutes_refine_with_the_same_settings(tmp_path):
    folder, config = tmp_path / "m", tmp_path / "c.toml"
    assert refine_command(config)(folder) == [
        sys.executable, "-m", "minutes", "refine", str(folder), "--config", str(config)]
    assert refine_command(None)(folder)[-1] == str(folder)


@pytest.fixture
async def client(aiohttp_client, tmp_path):
    async def create(code, **settings):
        config = cfg.Config(save_dir=tmp_path, save_audio=True, **settings)
        return await aiohttp_client(server.create_app(config, Fake(), loud, no_capture, program(code)))
    return create


async def meeting(ws, end=True):
    await ws.send_json({"type": "start"})
    await until(ws, "status", state="running")
    await ws.send_bytes(frame(0, speech(1)))
    await until(ws, "result")
    if end:
        await ws.send_json({"type": "end"})


async def test_ending_a_meeting_starts_refining_and_the_page_is_told(client, tmp_path):
    client = await client(DONE)
    ws = await connect(client)
    await meeting(ws)
    await until(ws, "refine", state="done")
    [folder] = tmp_path.iterdir()
    assert (folder / "transcript.refined.md").exists()
    again = await connect(client)  # a page opened later sees it too
    await until(again, "refine", state="done")


async def test_nothing_is_refined_when_switched_off(client, tmp_path):
    ws = await connect(await client(DONE, refine_after_meeting=False))
    await meeting(ws)
    await until(ws, "status", state="idle")
    await asyncio.sleep(0.3)
    assert not list(tmp_path.glob("*/transcript.refined.md"))


async def test_the_next_meeting_comes_first(client, tmp_path):
    ws = await connect(await client(SLOW_ONCE, refine_after_meeting=True))
    await meeting(ws)
    await until(ws, "refine", state="running")
    await wait_for(lambda: list(tmp_path.glob("*/began")))
    await meeting(ws, end=False)
    await asyncio.sleep(0.2)
    assert not list(tmp_path.glob("*/transcript.refined.md"))
    [first] = tmp_path.glob("*/began")
    await ws.send_json({"type": "end"})
    await until(ws, "refine", state="done")
    assert (first.parent / "transcript.refined.md").exists()


def toml(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("text, audio, refine", [
    ("", True, True),
    ("save_audio = false", False, False),             # who keeps no audio is not surprised
    ("refine_after_meeting = false", False, False),   # audio that nothing deletes must be asked for
    ("save_audio = true\nrefine_after_meeting = false", True, False),
    ("save_audio = true", True, True),
    ("refine_after_meeting = true", True, True)])
def test_saving_audio_and_refining_go_together_unless_both_are_set(tmp_path, text, audio, refine):
    config = cfg.load_config(toml(tmp_path, text + "\n"))
    assert (config.save_audio, config.refine_after_meeting) == (audio, refine)


def test_refining_without_audio_is_refused(tmp_path):
    with pytest.raises(ValueError, match="save_audio"):
        cfg.load_config(toml(tmp_path, "refine_after_meeting = true\nsave_audio = false\n"))
    with pytest.raises(ValueError, match="refine_after_meeting"):
        cfg.load_config(toml(tmp_path, 'refine_after_meeting = "yes"\nsave_audio = true\n'))


@pytest.mark.parametrize("has_refine_model", [True, False])
def test_serve_checks_the_refine_model_before_a_meeting(tmp_path, monkeypatch, capsys, has_refine_model):
    served = []
    monkeypatch.setattr(__main__, "apply_offline_env", lambda offline=True: None)
    monkeypatch.setattr(cfg, "probe_cuda", lambda: False)
    monkeypatch.setattr(cfg, "find_model", lambda config, model: (
        tmp_path if has_refine_model or model == "small" else None))
    monkeypatch.setattr(server, "serve", lambda *args: served.append(args))
    path = toml(tmp_path, "refine_after_meeting = true\nsave_audio = true\n")
    code = __main__.main(["serve", "--config", str(path)])
    if has_refine_model:
        assert code == 0 and served[0][2] == path
    else:
        assert code == 2 and not served and "large-v3-turbo" in (err := capsys.readouterr().err)
        assert "refine_after_meeting = false" in err  # how to go on without it
