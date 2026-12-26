"""Compare the meeting method (small) with the refine method (large-v3-turbo) on the CPU, and the
settings that cut the utterances.

    python scripts/compare_refine.py methods --threads 8
    python scripts/compare_refine.py cuts --threads 8

Only the synthetic voice in tests/fixtures is used, as it is, with added noise, or with its
sentences put closer together. Do not point it at a real conversation.
"""
import argparse
import tempfile
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from minutes import config as cfg
from minutes.bench import Combo, run_bench
from minutes.offline import apply_offline_env
from minutes.vad import RATE, Segmenter, SileroSpeechProb

FIXTURES = Path(__file__).parents[1] / "tests" / "fixtures"
TERMS = ["脆弱性", "OpenSSL", "原価率", "利益率", "有給休暇", "確定拠出年金", "年末調整", "VPN", "DNS"]


def _fixture(name):
    with wave.open(str(FIXTURES / f"{name}.wav")) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm, (FIXTURES / f"{name}.txt").read_text("utf-8")


def _noisy(pcm, snr_db):
    """White noise, against the level of the voice without its pauses."""
    voice = pcm[np.abs(pcm) > 200].astype(float)
    level = np.sqrt(np.mean(voice ** 2)) / 10 ** (snr_db / 20)
    noise = level * np.random.default_rng(0).standard_normal(len(pcm))
    return np.clip(pcm + noise, -32768, 32767).astype(np.int16)


def _closer(pcm, gaps):
    """The same sentences with these pauses between them, in seconds, used in turn."""
    segmenter = Segmenter("other", cfg.Config(padding_sec=0.1), SileroSpeechProb())
    out = []
    for i, piece in enumerate(segmenter.feed(pcm, 0.0) + segmenter.flush()):
        # 0.2 s of quiet padding is already there
        out += [piece.pcm, np.zeros(int(max(0, gaps[i % len(gaps)] - 0.2) * RATE), dtype=np.int16)]
    return np.concatenate([*out, np.zeros(RATE, dtype=np.int16)])


def sounds():
    """name -> (audio, reference, has terms)"""
    bench, bench_text = _fixture("bench60")
    terms, terms_text = _fixture("terms")
    long, long_text = _fixture("long")
    talk = _closer(bench, (0.4, 0.8, 0.5, 1.2, 0.7))
    return {
        "bench60": (bench, bench_text, False),
        "bench60+雑音10dB": (_noisy(bench, 10), bench_text, False),
        "bench60+雑音5dB": (_noisy(bench, 5), bench_text, False),
        "terms": (terms, terms_text, True),
        "terms+雑音10dB": (_noisy(terms, 10), terms_text, True),
        "間が不ぞろい": (talk, bench_text, False),
        "間が不ぞろい+雑音10dB": (_noisy(talk, 10), bench_text, False),
        "話し続ける(間0.3秒)": (_closer(bench, (0.3,)), bench_text, False),
        "切れ目なし23秒": (long, long_text, False),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("methods", "cuts"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    apply_offline_env()
    small = Combo("small", "int8", "cpu", args.threads)
    refine = Combo("large-v3-turbo", "int8", "cpu", args.threads, mode="refine")
    print("| 音声 | 用語 | 方式 | 無音 / 最大 | 発話 | 処理÷音声 | 処理(秒) | 読み込み(秒) | メモリ(MB) | 誤り率 |")
    print("|---|---|---|---|---|---|---|---|---|---|", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "a.wav"
        for name, (pcm, reference, has_terms) in sounds().items():
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm.astype("<i2").tobytes())
            if args.what == "methods":
                runs = [(cfg.Config(terms=terms), [small, replace(small, model="large-v3-turbo"), refine])
                        for terms in ([[], TERMS] if has_terms else [[]])]
            else:  # the longest utterance has no meaning for refine
                runs = [(cfg.Config(close_silence_sec=close, max_utterance_sec=longest),
                         [small] + [refine] * (longest == 15))
                        for close in (0.6, 1.0) for longest in (15, 28)]
            for config, combos in runs:
                for row in run_bench(path, combos, reference, config):
                    method = f"{row.model} {'清書' if row.mode == 'refine' else '会議中'}"
                    longest = "30" if row.mode == "refine" else f"{config.max_utterance_sec:.0f}"
                    values = row.error or (
                        f"{row.utterances} | {row.ratio:.2f} | {row.process_sec:.1f} | "
                        f"{row.load_sec:.1f} | {row.peak_mb:.0f} | {row.cer:.1%}")
                    print(f"| {name} | {'あり' if config.terms else 'なし'} | {method} | "
                          f"{config.close_silence_sec} / {longest} | {values} |", flush=True)


if __name__ == "__main__":
    main()
