"""Measure recognition accuracy, latency and false captions on real speech.

Point it at a folder holding FLEURS test splits
(https://huggingface.co/datasets/google/fleurs, CC BY 4.0):

  <data>/en_us/test.tsv  <data>/en_us/test.tar.gz
  <data>/cmn_hans_cn/test.tsv  <data>/cmn_hans_cn/test.tar.gz
  <data>/ru_ru/test.tsv  <data>/ru_ru/test.tar.gz          (with --languages ru)

Run from the repository root with the models installed:

  python scripts/benchmark_accuracy.py asr --data <data>    # recognizers, offline
  python scripts/benchmark_accuracy.py live --data <data>   # full live session, real time
  python scripts/benchmark_accuracy.py computer --data <data>  # video-like computer audio
  python scripts/benchmark_accuracy.py noise                # false speech on noise

Settings come from .env and the environment. `--split` keeps a tuning subset
separate from the held-out subset used to confirm a change.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import tarfile
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("mode", choices=("asr", "live", "computer", "noise"))
parser.add_argument("--data", type=Path)
parser.add_argument("--split", choices=("tune", "held"), default="tune")
parser.add_argument("--clips", type=int, default=40, help="Clips per language.")
parser.add_argument("--snr", type=float, default=30.0, help="Added noise level in dB.")
parser.add_argument("--music", type=float, default=15.0,
                    help="computer: speech level above background music, in dB.")
parser.add_argument("--gap-ms", type=int, default=250, help="computer: pause between sentences.")
parser.add_argument("--engines", default="whisper", help="asr: whisper,gigaam,sensevoice,streaming")
parser.add_argument("--direction", default="both")
parser.add_argument("--languages", default="en,zh", help="From en, zh and ru. Use ru with --direction ru-en.")
parser.add_argument("--silence-ms", type=int, help="Defaults to VAD_SILENCE_MS.")
parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--output", type=Path, help="Write per-clip results as JSON.")
args = parser.parse_args()
if args.mode != "noise" and args.data is None:
    parser.error("--data is required")

root = args.source_root.resolve()
sys.path[:0] = [str(root / "src"), str(root)]

import numpy as np
from opencc import OpenCC
from scipy.io import wavfile
from scipy.signal import resample_poly

from app.config import settings
from app.live_audio import LiveAudioSession
from voice_translation.audio import SpeechAudioFilter, UtteranceSegmenter
from voice_translation.providers import LocalCPUModels
from voice_translation.types import AudioChunk, Speaker

FOLDERS = {"en": "en_us", "zh": "cmn_hans_cn", "ru": "ru_ru"}
LANGUAGES = {language: FOLDERS[language] for language in args.languages.split(",")}
FRAME_BYTES = 3840  # 20 ms of 48 kHz stereo signed 16-bit PCM
_simplify = OpenCC("t2s")


def tokens(text: str, language: str) -> list[str]:
    """Characters for Chinese, words otherwise, without case or punctuation."""
    text = _simplify.convert(text).casefold().replace("ё", "е")
    if language == "zh":
        return [c for c in text if c.isalnum()]
    return "".join(c if c.isalnum() or c == "'" else " " for c in text).split()


def edits(reference: list[str], guess: list[str]) -> int:
    row = list(range(len(guess) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, actual in enumerate(guess, 1):
            previous, row[j] = row[j], min(
                row[j] + 1, row[j - 1] + 1, previous + (expected != actual)
            )
    return row[-1]


def clips() -> list[dict]:
    """Every other transcript row belongs to the tuning split, the rest are held out."""
    result = []
    for language, folder in LANGUAGES.items():
        base = args.data / folder
        with (base / "test.tsv").open(encoding="utf-8") as handle:
            rows = {row[1]: row[2] for row in csv.reader(handle, delimiter="\t",
                                                         quoting=csv.QUOTE_NONE)}
        names = sorted(rows)[0 if args.split == "tune" else 1::2][: args.clips]
        missing = {name for name in names if not (base / "test" / name).is_file()}
        if missing:
            with tarfile.open(base / "test.tar.gz") as archive:
                wanted = [m for m in archive if m.isfile() and Path(m.name).name in missing]
                for member in wanted:
                    member.name = f"test/{Path(member.name).name}"
                    archive.extract(member, base, filter="data")
        for name in names:
            rate, audio = wavfile.read(base / "test" / name)
            if np.issubdtype(audio.dtype, np.integer):
                audio = audio.astype(np.float32) / (2 ** (np.iinfo(audio.dtype).bits - 1))
            audio = np.asarray(audio, dtype=np.float32)
            if rate != 16_000:
                audio = resample_poly(audio, 16_000, rate).astype(np.float32)
            peak = float(np.max(np.abs(audio))) or 1.0
            audio = audio * min(20.0, 0.5 / peak)
            result.append({"name": name, "language": language, "text": rows[name],
                           "audio": audio})
    return result


def speech_bounds(audio: np.ndarray) -> tuple[int, int]:
    """First and last audible 20 ms frame, used as the latency and clipping reference."""
    frames = audio[: len(audio) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = np.flatnonzero(rms > max(0.004, float(np.percentile(rms, 95)) * 0.08))
    if not active.size:
        return 0, len(audio)
    return int(active[0]) * 320, (int(active[-1]) + 1) * 320


def pink(size: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(size))
    spectrum /= np.sqrt(np.arange(1, spectrum.size + 1))
    noise = np.fft.irfft(spectrum, n=size).astype(np.float32)
    return noise / (np.sqrt(np.mean(noise * noise)) or 1.0)


def with_noise(audio: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Add lead-in, tail and a realistic noise floor. Returns audio and speech end."""
    start, end = speech_bounds(audio)
    lead = np.zeros(8_000, np.float32)
    padded = np.concatenate([lead, audio[:end], np.zeros(32_000, np.float32)])
    level = np.sqrt(np.mean(audio[start:end] ** 2)) / (10 ** (args.snr / 20))
    padded = padded + pink(padded.size, np.random.default_rng(seed)) * level
    return padded.astype(np.float32), lead.size + end


def packets(audio: np.ndarray) -> list[bytes]:
    upsampled = resample_poly(audio, 3, 1)
    pcm = np.repeat(np.clip(upsampled * 32768, -32768, 32767).astype("<i2"), 2).tobytes()
    pcm += bytes((-len(pcm)) % FRAME_BYTES)
    return [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


def summarize(rows: list[dict]) -> dict:
    summary: dict = {}
    for language in LANGUAGES:
        chosen = [r for r in rows if r["language"] == language]
        if not chosen:
            continue
        entry = {"clips": len(chosen),
                 "error_rate": round(sum(r["edits"] for r in chosen)
                                     / max(1, sum(r["length"] for r in chosen)), 4)}
        times = [r["ms"] for r in chosen if r.get("ms") is not None]
        if times:
            entry["ms_p50"] = round(float(np.percentile(times, 50)))
            entry["ms_p95"] = round(float(np.percentile(times, 95)))
        if "segments" in chosen[0]:
            entry["segments"] = sum(r["segments"] for r in chosen)
            entry["empty"] = sum(not r["guess"] for r in chosen)
        summary[language] = entry
    return summary


def score(clip: dict, guess: str, **extra: object) -> dict:
    reference = tokens(clip["text"], clip["language"])
    return {"name": clip["name"], "language": clip["language"], "guess": guess,
            "edits": edits(reference, tokens(guess, clip["language"])),
            "length": len(reference), **extra}


def run_asr(models: LocalCPUModels) -> dict:
    speaker = Speaker(id="benchmark", name="Benchmark")
    samples = [(clip, with_noise(clip["audio"], i)[0]) for i, clip in enumerate(clips())]
    report = {}
    for engine in args.engines.split(","):
        rows = []
        if engine == "sensevoice":
            from app.short_recognizer import short_recognizer
        for index, (clip, audio) in enumerate(samples):
            filtered = SpeechAudioFilter().process_segment(audio)
            if index == 0:  # load weights outside the timed region
                _decode(engine, models, filtered, speaker, clip["language"])
            started = time.perf_counter()
            guess = _decode(engine, models, filtered, speaker, clip["language"])
            rows.append(score(clip, guess, ms=(time.perf_counter() - started) * 1000))
        report[engine] = {**summarize(rows), "rows": rows}
        print(engine, json.dumps(summarize(rows)), flush=True)
    return report


def _decode(engine: str, models: LocalCPUModels, audio: np.ndarray, speaker: Speaker,
            language: str) -> str:
    hint = "ru" if language == "ru" else None
    if engine == "whisper":
        chunk = AudioChunk(samples=audio, sample_rate=16_000, speaker=speaker)
        return models.recognize_live(chunk, language_hint=hint).text
    if engine == "gigaam":
        return models.recognize_quickly(audio).text
    if engine == "sensevoice":
        from app.short_recognizer import short_recognizer

        result = short_recognizer.recognize(audio)
        return result.text if result else ""
    text = ""
    for offset in range(0, len(audio), 320):
        text = models.recognize_stream(
            "benchmark", audio[offset : offset + 320],
            started=offset == 0, ended=offset + 320 >= len(audio), language_hint=hint,
        ).text or text
    return text


class Capture:
    def __init__(self) -> None:
        self.events: list[tuple[float, dict]] = []

    async def publish(self, event: dict) -> None:
        self.events.append((time.perf_counter(), event))


async def run_live(models: LocalCPUModels) -> dict:
    silence_ms = args.silence_ms or settings.vad_silence_ms
    rows = []
    for index, clip in enumerate(clips()):
        audio, speech_end = with_noise(clip["audio"], index)
        broker = Capture()
        session = LiveAudioSession(
            models, broker, source="microphone", direction=args.direction,
            vad_mode=settings.vad_mode, silence_ms=silence_ms,
            whisper_refinement=settings.whisper_refinement, speech_output=False,
        )
        start = time.perf_counter()
        for number, frame in enumerate(packets(audio), 1):
            await asyncio.sleep(max(0, start + number * 0.02 - time.perf_counter()))
            await session.push(frame)
        await session.close()
        # Phrases can finish out of order; the app shows them in the order they were spoken.
        finals = sorted(((at, e) for at, e in broker.events if e.get("type") == "transcript"),
                        key=lambda item: item[1].get("started_at", item[0]))
        joiner = "" if clip["language"] == "zh" else " "
        guess = joiner.join(e.get("source", "") for _, e in finals).strip()
        latency = (finals[-1][0] - start - speech_end / 16_000) * 1000 if finals else None
        rows.append(score(clip, guess, ms=latency, segments=len(finals)))
    print("live", json.dumps(summarize(rows)), flush=True)
    return {"silence_ms": silence_ms, **summarize(rows), "rows": rows}


def music(size: int, rng: np.random.Generator) -> np.ndarray:
    """A simple chord loop with a beat, standing in for a video's background track."""
    times = np.arange(size) / 16_000
    chords = ((220, 277, 330), (196, 247, 294), (175, 220, 262), (165, 208, 247))
    track = np.zeros(size)
    for number, start in enumerate(range(0, size, 32_000)):
        part = slice(start, min(size, start + 32_000))
        local = times[part] - times[start]
        for pitch in chords[number % len(chords)]:
            for harmonic in (1, 2, 3):
                track[part] += np.sin(2 * np.pi * pitch * harmonic * local) / harmonic ** 1.5
        track[part] *= np.exp(-local * 0.6)
    for start in range(0, size - 2_000, 8_000):
        track[start:start + 2_000] += rng.standard_normal(2_000) * np.exp(-np.arange(2_000) / 300)
    return (track / np.sqrt(np.mean(track * track))).astype(np.float32)


async def run_computer(models: LocalCPUModels) -> dict:
    """Back-to-back sentences over music, one long session per language."""
    report = {}
    chosen = clips()
    for language in LANGUAGES:
        parts, reference = [np.zeros(8_000, np.float32)], []
        for clip in (c for c in chosen if c["language"] == language):
            start, end = speech_bounds(clip["audio"])
            speech = clip["audio"][start:end]
            level = np.sqrt(np.mean(speech * speech)) or 1.0
            parts += [speech * min(4.0, 0.08 / level), np.zeros(args.gap_ms * 16, np.float32)]
            reference += tokens(clip["text"], language)
        audio = np.concatenate([*parts, np.zeros(32_000, np.float32)])
        audio = audio + music(audio.size, np.random.default_rng(3)) * 0.08 / 10 ** (args.music / 20)
        broker = Capture()
        session = LiveAudioSession(
            models, broker, source="system", direction=args.direction,
            vad_mode=settings.vad_mode, silence_ms=args.silence_ms or settings.vad_silence_ms,
            whisper_refinement=settings.whisper_refinement, speech_output=False,
        )
        dropped = models.metrics.snapshot()["counters"].get("dropped_phrases", 0)
        start = time.perf_counter()
        for number, frame in enumerate(packets(audio), 1):
            await asyncio.sleep(max(0, start + number * 0.02 - time.perf_counter()))
            await session.push(frame)
        await session.close()
        finals = [event for _, event in broker.events if event["type"] == "transcript"]
        finals.sort(key=lambda event: event.get("started_at", 0))
        texts = [event["source"] for event in finals if event["source"]]
        guess = " ".join(texts)
        report[language] = {
            "seconds": round(audio.size / 16_000),
            "error_rate": round(edits(reference, tokens(guess, language)) / max(1, len(reference)), 4),
            "captions": len(texts),
            "dropped": models.metrics.snapshot()["counters"].get("dropped_phrases", 0) - dropped,
            "text": texts,
        }
        print(language, json.dumps(report[language], ensure_ascii=False), flush=True)
    return report


def noise_clips() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    size = 60 * 16_000
    times = np.arange(size) / 16_000
    clicks = rng.standard_normal(size).astype(np.float32) * 0.001
    for position in rng.integers(0, size - 800, 300):
        clicks[position : position + 160] += rng.standard_normal(160) * np.exp(-np.arange(160) / 30) * 0.4
    return {
        "pink_quiet": pink(size, rng) * 0.003,
        "pink_loud": pink(size, rng) * 0.05,
        "hum": (0.05 * np.sin(2 * np.pi * 120 * times)
                + 0.02 * np.sin(2 * np.pi * 240 * times)).astype(np.float32),
        "keyclicks": clicks.astype(np.float32),
    }


async def run_noise(models: LocalCPUModels) -> dict:
    report = {}
    for name, audio in noise_clips().items():
        broker = Capture()
        session = LiveAudioSession(
            models, broker, source="microphone", direction=args.direction,
            vad_mode=settings.vad_mode, silence_ms=args.silence_ms or settings.vad_silence_ms,
            whisper_refinement=settings.whisper_refinement, speech_output=False,
        )
        frames = packets(audio)
        segmenter = UtteranceSegmenter(
            vad_mode=settings.vad_mode, silence_ms=args.silence_ms or settings.vad_silence_ms)
        segments = [u.segment for f in frames for u in segmenter.push_streaming(f)
                    if u.segment is not None]
        started = time.perf_counter()
        for frame in frames:
            await session.push(frame)
        await session.close()
        captions = [e["source"] for _, e in broker.events if e.get("type") == "transcript"]
        report[name] = {"segments": len(segments), "captions": len(captions),
                        "speech_seconds": round(sum(len(s) for s in segments) / 16_000, 1),
                        "processing_seconds": round(time.perf_counter() - started, 1),
                        "text": captions[:5]}
        print(name, json.dumps(report[name], ensure_ascii=False), flush=True)
    return report


async def main() -> None:
    models = LocalCPUModels(settings)
    models.warmup("both", whisper_refinement=settings.whisper_refinement, speech_output=False)
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    if args.mode == "asr":
        report = run_asr(models)
    elif args.mode == "live":
        report = await run_live(models)
    elif args.mode == "computer":
        report = await run_computer(models)
    else:
        report = await run_noise(models)
    report["load_average_at_start"] = load
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
