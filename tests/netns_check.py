"""Run the real `minutes serve`, `minutes refine` and `minutes bench` where every outbound packet can be seen.

Must be started inside `unshare -rn` (see test_network.py): a network namespace of its own,
with no way out. A dummy interface takes the default route, so an attempt to reach anything
outside still sends packets, which are captured here, also when native code sends them.

usage: netns_check.py FOLDER MODEL_DIR AUDIO REFINE_MODEL    (the report is written to FOLDER/report.json)
"""
import asyncio
import json
import signal
import socket
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path

import aiohttp

PORT = 8799
CANARY = "192.0.2.1"   # a documentation address; proves that the capture sees outbound traffic
URL = f"http://127.0.0.1:{PORT}"


def set_up_network():
    for command in ("link set lo up", "link add d0 type dummy", "link set d0 up",
                    "addr add 10.9.9.1/24 dev d0", "route add default via 10.9.9.2 dev d0",
                    "-6 addr add fd00::1/64 dev d0 nodad", "-6 route add default dev d0"):
        subprocess.run(["ip", *command.split()], check=True)


class Capture:
    """Every IP packet in this namespace that goes to a non-loopback address or to DNS."""

    def __init__(self):
        self.seen = set()
        # cooked packets of all interfaces and protocols (ETH_P_ALL)
        self._socket = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, socket.htons(3))
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            data, (_, protocol, *_) = self._socket.recvfrom(65535)
            if protocol == 0x0800:
                number, target = data[9], socket.inet_ntop(socket.AF_INET, data[16:20])
                rest = data[(data[0] & 15) * 4:]
            elif protocol == 0x86DD:
                number, target = data[6], socket.inet_ntop(socket.AF_INET6, data[24:40])
                rest = data[40:]
                if number in (0, 58):  # the kernel's own neighbour and multicast messages
                    continue
            else:
                continue
            port = struct.unpack("!H", rest[2:4])[0] if number in (6, 17) else 0
            if port == 53 or not (target.startswith("127.") or target == "::1"):
                self.seen.add((target, port))


def listening():
    found = set()
    for name in ("tcp", "tcp6"):
        for line in Path(f"/proc/net/{name}").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A":  # LISTEN
                address, port = fields[1].split(":")
                if len(address) == 8:
                    address = socket.inet_ntoa(bytes.fromhex(address)[::-1])
                found.add(f"{address}:{int(port, 16)}")
    return sorted(found)


async def meeting(audio):
    """One meeting: the audio as 自分, in real time. Returns how many results arrived."""
    with wave.open(audio) as w:
        pcm = w.readframes(w.getnframes()) + bytes(16000 * 2 * 2)
    results = 0
    async with aiohttp.ClientSession() as session:
        for _ in range(240):
            try:
                async with session.get(URL):
                    break
            except aiohttp.ClientError:
                await asyncio.sleep(0.5)
        async with session.ws_connect(f"{URL}/ws", headers={"Origin": URL}) as ws:
            await ws.send_json({"type": "select_source", "self": "browser", "other": "off"})
            await ws.send_json({"type": "start"})
            for i in range(0, len(pcm), 3200):
                await ws.send_bytes(b"\x00" + pcm[i:i + 3200])
                await asyncio.sleep(0.1)
            await ws.send_json({"type": "end"})
            async with asyncio.timeout(60):
                async for message in ws:
                    data = json.loads(message.data)
                    results += data["type"] == "result"
                    if data["type"] == "status" and data["state"] == "idle" and results:
                        break
    return results


def refined(folder):
    """Wait for the server to run `minutes refine`; the audio is deleted last."""
    for _ in range(400):
        if not (folder / "audio.jsonl").exists():
            break
        threading.Event().wait(0.5)
    path = folder / "transcript.refined.md"
    return path.read_text("utf-8") if path.is_file() else ""


def main(folder, model_dir, audio, refine_model):
    set_up_network()
    capture = Capture()
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.sendto(b"canary", (CANARY, 9))

    config = folder / "config.toml"
    config.write_text(f'model = "small"\nport = {PORT}\n'
                      f'model_dir = "{model_dir}"\nsave_dir = "{folder / "meetings"}"\n'
                      f'save_audio = true\nrefine_after_meeting = true\nrefine_model = "{refine_model}"\n')
    command = [sys.executable, "-m", "minutes"]
    report = {}
    with open(folder / "server.log", "w") as log:
        server = subprocess.Popen([*command, "serve", "--config", str(config)], stdout=log, stderr=log)
        try:
            report["results"] = asyncio.run(meeting(audio))
            report["listening"] = listening()
            [meeting_folder] = (folder / "meetings").iterdir()
            report["refined"] = refined(meeting_folder)
            report["audio_left"] = [p.name for p in meeting_folder.glob("*.wav")]
            threading.Event().wait(10)  # whatever is sent a while after the start
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(30)
    bench = subprocess.run([*command, "bench", audio, "--config", str(config), "--model", "small",
                            "--device", "cpu"], capture_output=True, text=True, timeout=200)
    report["bench"] = bench.returncode
    threading.Event().wait(1)
    report["canary_seen"] = (CANARY, 9) in capture.seen
    report["outbound"] = sorted(capture.seen - {(CANARY, 9)})
    (folder / "report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
