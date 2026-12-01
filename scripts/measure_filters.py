"""Measure what each filter removes: made-up text on non-speech, and real speech lost by mistake.

    python scripts/measure_filters.py --model small --device cpu --out result.json

Only synthetic audio is used (numpy signals and the synthetic voice in tests/fixtures), which is
why this script may print and save the text. Do not point it at a real conversation.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from minutes import config as cfg
from minutes import textrules
from minutes.bench import cer
from minutes.offline import apply_offline_env
from minutes.vad import Segmenter, SileroSpeechProb

RATE = 16000
FIXTURES = Path(__file__).parents[1] / "tests" / "fixtures"
TERMS = "脆弱性, OpenSSL, 原価率, 利益率, 有給休暇, 確定拠出年金, 年末調整, VPN, DNS"


def _wav(name):
    import wave

    with wave.open(str(FIXTURES / name)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def _split(pcm):
    """Utterances as the server would cut them."""
    segmenter = Segmenter("other", cfg.Config(), SileroSpeechProb())
    data = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    return [u.pcm.astype(np.float32) / 32768 for u in segmenter.feed(data, 0.0) + segmenter.flush()]


def non_speech():
    """name -> audio from which no text should come."""
    rng = np.random.default_rng(0)
    t = np.arange(RATE * 5) / RATE

    def white(level, sec=5):
        return level * rng.standard_normal(int(RATE * sec))

    def brown(level):
        x = np.cumsum(rng.standard_normal(len(t)))
        x -= np.convolve(x, np.ones(800) / 800, "same")
        return level * x / np.abs(x).max()

    def clicks(count):
        x = white(0.002)
        for at in rng.integers(0, len(x) - 200, count):
            x[at:at + 200] += 0.5 * rng.standard_normal(200) * np.linspace(1, 0, 200)
        return x

    def vowel(pitch, formants):
        """A buzz through resonances: sounds like a hum or a grunt."""
        spectrum = np.fft.rfft((np.arange(len(t)) % (RATE // pitch) == 0).astype(float))
        f = np.fft.rfftfreq(len(t), 1 / RATE)
        x = np.fft.irfft(spectrum * sum(1 / (1 + ((f - c) / 80) ** 2) for c in formants), len(t))
        return 0.3 * x / np.abs(x).max()

    found = {"silence": np.zeros(RATE * 5)}
    for level in (0.002, 0.02, 0.2):
        found[f"white {level}"] = white(level)
        found[f"brown {level}"] = brown(level)
    found["hum 50Hz"] = 0.1 * np.sin(2 * np.pi * 50 * t)
    found["beep"] = 0.3 * np.sin(2 * np.pi * 880 * t) * (t % 1 < 0.2)
    found["chord"] = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (262, 330, 392))
    found["clicks few"] = clicks(5)
    found["clicks many"] = clicks(40)
    for sec in (0.3, 0.6, 1.0):
        found[f"noise burst {sec}s"] = np.concatenate([np.zeros(RATE), white(0.1, sec), np.zeros(RATE)])
    found["syllable noise"] = white(0.1) * np.maximum(0, np.sin(2 * np.pi * 4 * t))
    for name, pitch, formants in (("a", 120, (700, 1200)), ("e", 200, (500, 1900)),
                                  ("n", 100, (250, 1000))):
        found[f"vowel {name}"] = vowel(pitch, formants) * np.minimum(1, (t % 1.5) * 8) * (t % 1.5 < 0.8)
    return found


def unclear():
    """Speech-like sound with nothing a listener could write down, or almost nothing."""
    rng = np.random.default_rng(1)
    pieces = _split(_wav("bench60.wav"))
    found = {}
    for i, piece in enumerate(pieces[:6]):
        found[f"reversed {i}"] = piece[::-1].copy()
    for i, piece in enumerate(pieces[:8]):
        for sec in (0.3, 0.6):
            middle = len(piece) // 2
            found[f"fragment {sec}s {i}"] = np.concatenate(
                [np.zeros(RATE // 2), piece[middle:middle + int(sec * RATE)], np.zeros(RATE)])
    for i in range(4):
        mix = np.zeros(RATE * 4)
        for _ in range(12):
            piece = pieces[rng.integers(len(pieces))][::int(rng.choice((1, -1)))]
            at = rng.integers(0, len(mix) - RATE)
            part = piece[:len(mix) - at]
            mix[at:at + len(part)] += 0.15 * part
        found[f"babble {i}"] = mix
    for i, piece in enumerate(pieces[:6]):
        found[f"buried in noise {i}"] = piece * 0.3 + 0.15 * rng.standard_normal(len(piece))
    return found


def speech():
    """name -> (audio, reference). Text that must survive."""
    rng = np.random.default_rng(2)
    pieces = _split(_wav("bench60.wav"))
    lines = (FIXTURES / "bench60.txt").read_text("utf-8-sig").split()
    assert len(pieces) == len(lines), (len(pieces), len(lines))
    found = {}
    for i, (piece, line) in enumerate(zip(pieces, lines)):
        power = np.sqrt(np.mean(piece ** 2))
        found[f"clean {i}"] = (piece, line)
        found[f"quiet {i}"] = (piece * 0.03, line)
        found[f"noisy 10dB {i}"] = (piece + power * 0.32 * rng.standard_normal(len(piece)), line)
        found[f"then silence {i}"] = (np.concatenate([piece, np.zeros(RATE * 6)]), line)
    return found


def decode(model, audio, beam_size, vad_filter, hst, hotwords):
    segments, _ = model.transcribe(
        audio.astype(np.float32), language="ja", condition_on_previous_text=False,
        beam_size=beam_size, vad_filter=vad_filter, hotwords=hotwords,
        word_timestamps=hst is not None, hallucination_silence_threshold=hst)
    return [{"text": s.text.strip(), "no_speech": round(s.no_speech_prob, 4),
             "logprob": round(s.avg_logprob, 3)} for s in segments]


def compare(rows):
    """The old rule (no_speech_prob only) against the current ones, as the server runs them:
    unclear sounds count only if the segmenter lets them through."""
    print("\nterms rules  | unclear_with_text stock with_a_term speech_lost CER")
    for hotwords in (False, True):
        config = cfg.Config(terms=TERMS.split(", ") if hotwords else [])
        group = [r for r in rows
                 if r["vad_filter"] and r["hst"] is None and r["hotwords"] == hotwords]
        for rules in ("before", "now"):
            made = total = stock = term = lost = 0
            errors = []
            for r in group:
                text = "".join(
                    s["text"] for s in r["segments"]
                    if (s["no_speech"] <= 0.6 if rules == "before" else textrules.drop_reason(
                        SimpleNamespace(text=s["text"], no_speech_prob=s["no_speech"],
                                        avg_logprob=s["logprob"]), config) is None))
                if r["kind"] == "speech":
                    lost += not text
                    errors.append((cer(r["reference"], text), len(r["reference"])))
                elif r["kind"] == "unclear" and r["segmenter_passes"]:
                    total += 1
                    made += bool(text)
                    stock += "視聴" in text or "チャンネル登録" in text
                    term += any(t in text for t in TERMS.split(", "))
            rate = sum(e * n for e, n in errors) / sum(n for _, n in errors)
            print(f"{hotwords!s:5} {rules:6} | {made}/{total} {stock} {term} "
                  f"{lost}/{len(errors)} {rate:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    apply_offline_env()
    config = cfg.Config(model=args.model, device=args.device)
    if args.device == "cuda":
        cfg.probe_cuda()
    from faster_whisper import WhisperModel

    folder = cfg.find_model(config, args.model)
    model = WhisperModel(str(folder), device=args.device,
                         compute_type="float16" if args.device == "cuda" else "int8",
                         cpu_threads=args.threads, local_files_only=True)
    inputs = [("non_speech", name, audio, None) for name, audio in non_speech().items()]
    inputs += [("unclear", name, audio, None) for name, audio in unclear().items()]
    inputs += [("speech", name, audio, line) for name, (audio, line) in speech().items()]
    passes = {name: bool(_split(audio)) for _, name, audio, _ in inputs}
    rows = []
    for vad_filter in (True, False):
        for hst in (None, 2.0):
            for hotwords in (None, TERMS):
                for kind, name, audio, reference in inputs:
                    row = {"vad_filter": vad_filter, "hst": hst, "hotwords": bool(hotwords),
                           "kind": kind, "name": name, "reference": reference,
                           "segmenter_passes": passes[name]}
                    try:
                        row["segments"] = decode(model, audio, args.beam, vad_filter, hst, hotwords)
                    except Exception as error:
                        row["segments"], row["error"] = [], f"{type(error).__name__}: {error}"
                    rows.append(row)
                print(f"done: vad_filter={vad_filter} hst={hst} hotwords={bool(hotwords)}", flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    report(rows)
    compare(rows)


def report(rows):
    """Counts for each combination of decoding options and cutoffs."""
    cutoffs = [(None, None), (0.6, None), (0.6, -1.0), (0.6, -0.8), (0.6, -0.6)]
    print("vad hst terms | max_no_speech min_logprob | non_speech unclear speech_lost CER | errors")
    for key in sorted({(r["vad_filter"], r["hst"] or 0, r["hotwords"]) for r in rows}, reverse=True):
        group = [r for r in rows if (r["vad_filter"], r["hst"] or 0, r["hotwords"]) == key]
        for no_speech, logprob in cutoffs:
            made, total, lost, errors = {}, {}, 0, []
            for r in group:
                text = "".join(s["text"] for s in r["segments"]
                               if (no_speech is None or s["no_speech"] <= no_speech)
                               and (logprob is None or s["logprob"] >= logprob))
                total[r["kind"]] = total.get(r["kind"], 0) + 1
                made[r["kind"]] = made.get(r["kind"], 0) + bool(text)
                if r["kind"] == "speech":
                    lost += not text
                    errors.append((cer(r["reference"], text), len(r["reference"])))
            rate = sum(e * n for e, n in errors) / sum(n for _, n in errors)
            failed = sum("error" in r for r in group)
            print(f"{key[0]!s:5} {key[1]!s:3} {key[2]!s:5} | {no_speech!s:4} {logprob!s:4} | "
                  f"{made.get('non_speech', 0)}/{total['non_speech']} "
                  f"{made.get('unclear', 0)}/{total['unclear']} {lost}/{total['speech']} "
                  f"{rate:.1%} | {failed}")


if __name__ == "__main__":
    main()
