import re
import shutil
import subprocess
from pathlib import Path

import pytest

from minutes import server
from minutes.config import Config
from serve_for_test import Fake, loud, no_capture

FILES = ["/", "/static/app.js", "/static/worklet.js", "/static/style.css"]


@pytest.fixture
async def client(aiohttp_client, tmp_path):
    return await aiohttp_client(server.create_app(
        Config(save_dir=tmp_path, save_audio=False, refine_after_meeting=False), Fake(), loud, no_capture))


@pytest.mark.parametrize("path", FILES)
async def test_page_is_served_without_external_references(client, path):
    response = await client.get(path)
    assert response.status == 200
    assert not re.search(r"https?://|//[\w-]+\.\w{2,}/", await response.text())
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


async def test_page_has_the_controls_and_notes(client):
    page = await (await client.get("/")).text()
    for text in ("会議のタブを選ぶ", "マイクを使う", "開始", "一時停止", "終了", "ヘッドホン"):
        assert text in page


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_worklet_makes_100ms_int16_chunks():
    script = Path(__file__).with_name("worklet_check.js")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


async def test_page_offers_both_source_choices_and_system_audio_notes(client):
    page = await (await client.get("/")).text()
    for text in ('id="other-source"', 'id="self-source"', 'id="other-device"', 'id="self-device"',
                 "ブラウザのタブ", "システムの音声", "サーバー側のマイク",
                 "通知音や別のアプリの音も入ります", "WSL では使えません"):
        assert text in page


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_page_behaviour_in_node():
    script = Path(__file__).with_name("app_check.js")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


async def test_the_browser_is_told_not_to_translate(client):
    # translating the page would send the transcript to the translation service
    page = await (await client.get("/")).text()
    assert '<html lang="ja" translate="no">' in page
    assert '<meta name="google" content="notranslate">' in page


@pytest.mark.parametrize("path", FILES)
async def test_other_sites_cannot_frame_the_page(client, path):
    # a framed page has our origin, so a click on a disguised "start" would be accepted
    response = await client.get(path)
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
