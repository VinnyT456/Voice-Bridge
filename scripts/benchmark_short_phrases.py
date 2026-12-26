"""Benchmark local live captions without audio devices.

Run from the repository root with the local CPU models installed:
  .venv/bin/python scripts/benchmark_short_phrases.py --generate
  .venv/bin/python scripts/benchmark_short_phrases.py --manifest clips.json

A manifest is a JSON array of {"path": "clip.wav", "text": "Hello."} objects.
Paths are relative to the manifest. An empty text denotes a silence control.
The generated samples use the installed local TTS model and remain in memory.
Latency is measured from the last sample above an amplitude threshold to the
first source partial, first translated caption, or final translated event.
The input retains 40 ms of trailing audio where available. Older benchmark
results started the clock 40 ms later and therefore reported lower latency.
Exact matches ignore case, whitespace, and punctuation. Script variants remain
distinct. Missing translated captions count as incorrect.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from itertools import product
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--manifest", type=Path)
source.add_argument("--generate", action="store_true")
parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="Code checkout to benchmark; model paths remain relative to the working directory.")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--device", choices=("cpu", "auto", "mps", "cuda"), default="cpu")
parser.add_argument("--no-refinement", action="store_true")
parser.add_argument("--repeat", type=int, default=1, help="Number of runs per recording.")
parser.add_argument("--uncached-translations", action="store_true",
                    help="Clear the translation cache before each timed recording.")
args = parser.parse_args()
if args.repeat < 1:
    parser.error("--repeat must be at least 1")
root = args.source_root.resolve()
sys.path[:0] = [str(root / "src"), str(root)]

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from app.live_audio import LiveAudioSession
from voice_translation.providers import LocalCPUConfig, LocalCPUModels

SAMPLES = [
    ("en", "Yes."), ("en", "Thank you."), ("zh", "谢谢。"),
    ("en", "Sure."), ("en", "Got it."), ("en", "Not yet."),
    ("zh", "明白了。"), ("zh", "可以。"), ("zh", "不是。"),
    ("en", "Please send the report tomorrow."), ("zh", "请明天发送报告。"),
    ("en", ""),
]
FRAME_BYTES = 3840  # 20 ms, 48 kHz stereo, signed 16-bit PCM


def normalize(text: str) -> str:
    return "".join(c.casefold() for c in text if c.isalnum())


def packets(samples: np.ndarray, rate: int) -> tuple[list[bytes], float]:
    audio = np.asarray(samples, dtype=np.float32)
    if not audio.size or rate <= 0:
        raise ValueError("Audio must contain samples and have a positive sample rate.")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    divisor = math.gcd(rate, 48_000)
    audio = resample_poly(audio, 48_000 // divisor, rate // divisor)
    # Trim file padding so the latency clock begins near the last audible sample.
    audible = np.flatnonzero(np.abs(audio) > 0.008)
    end = min(len(audio), int(audible[-1]) + 1920) if audible.size else len(audio)
    pcm = np.repeat(np.clip(audio[:end] * 32768, -32768, 32767).astype("<i2"), 2).tobytes()
    pcm += bytes((-len(pcm)) % FRAME_BYTES)
    frames = [pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]
    audible_end = (int(audible[-1]) + 1) / 48_000 if audible.size else end / 48_000
    return frames + [bytes(FRAME_BYTES)] * 65, audible_end


def load_samples(models: LocalCPUModels) -> list[tuple[str, list[bytes], float]]:
    if args.generate:
        result = []
        for language, text in SAMPLES:
            if text:
                audio = models.synthesize(text, language)
                frames, end = packets(audio.samples, audio.sample_rate)
            else:
                frames, end = [bytes(FRAME_BYTES)] * 75, 0.0
            result.append((text, frames, end))
        return result

    result = []
    for item in json.loads(args.manifest.read_text(encoding="utf-8")):
        rate, audio = wavfile.read(args.manifest.parent / item["path"])
        if np.issubdtype(audio.dtype, np.integer):
            scale = 2 ** (np.iinfo(audio.dtype).bits - 1)
            audio = audio.astype(np.float32)
            if scale == 128 and audio.min() >= 0:
                audio -= 128
            audio /= scale
        frames, end = packets(audio, rate)
        result.append((item["text"], frames, end))
    return result


class Capture:
    def __init__(self) -> None:
        self.events: list[tuple[float, dict]] = []

    async def publish(self, event: dict) -> None:
        self.events.append((time.perf_counter(), event))


async def measure(models: LocalCPUModels, frames: list[bytes], end: float) -> dict:
    broker = Capture()
    session = LiveAudioSession(
        models, broker, source="microphone", direction="both", vad_mode=2,
        silence_ms=500, whisper_refinement=not args.no_refinement, speech_output=False,
    )
    start = time.perf_counter()
    for index, frame in enumerate(frames, 1):
        await asyncio.sleep(max(0, start + index * 0.02 - time.perf_counter()))
        await session.push(frame)
    await session.close()
    partials = [(at, event) for at, event in broker.events
                if event.get("type") == "transcript_partial" and event.get("source")]
    captions = [(at, event) for at, event in broker.events if event.get("translated")]
    previews = [(at, event) for at, event in captions if event.get("preview")]
    finals = [(at, event) for at, event in broker.events if event.get("type") == "transcript"]
    final_captions = [(at, event) for at, event in finals if event.get("translated")]
    final = finals[-1][1] if finals else {}
    def latency(events: list) -> int | None:
        return round((events[0][0] - start - end) * 1000) if events else None
    return {
        "source": final.get("source", ""), "translation": final.get("translated", ""),
        "first_source_ms": latency(partials), "caption_ms": latency(captions),
        "preview_ms": latency(previews), "preview_source": previews[0][1].get("source", "") if previews else "",
        "final_ms": latency(final_captions),
        "source_activity": bool(partials or final.get("source")),
        "warnings": [e.get("message") for _, e in broker.events if e.get("type") == "warning"],
    }


async def main() -> None:
    models = LocalCPUModels(LocalCPUConfig(
        model_device=args.device, cpu_threads=args.threads, pipeline_workers=2,
    ))
    models.warmup("both", whisper_refinement=not args.no_refinement, speech_output=False)
    samples = load_samples(models)
    if not samples:
        raise ValueError("No clips in manifest.")
    # Exercise inference and translation once before timing.
    warm = next((sample for sample in samples if sample[0]), None)
    if warm:
        await measure(models, warm[1], warm[2])
    results = []
    for repetition, (reference, frames, end) in product(range(1, args.repeat + 1), samples):
        if args.uncached_translations:
            with models._locks["translation_cache"]:
                models._translation_cache.clear()
        result = await measure(models, frames, end)
        result.update(
            reference=reference,
            repetition=repetition,
            exact=(result["final_ms"] is not None and
                   normalize(result["source"]) == normalize(reference)) if reference else
                  not result["source_activity"],
            preview_exact=(normalize(result["preview_source"]) == normalize(reference)
                           if result["preview_ms"] is not None else None),
            preview_final_mismatch=(normalize(result["preview_source"]) != normalize(result["source"])
                                    if result["preview_ms"] is not None and result["final_ms"] is not None
                                    else None),
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    spoken = [r for r in results if r["reference"]]
    def median(key: str) -> float | None:
        values = [r[key] for r in spoken if r[key] is not None]
        return float(np.median(values)) if values else None

    previews = [r for r in spoken if r["preview_ms"] is not None]
    finals = [r for r in spoken if r["final_ms"] is not None]
    final_latencies = [r["final_ms"] for r in finals]
    print(json.dumps({
        "exact": sum(r["exact"] for r in spoken), "spoken": len(spoken),
        "exact_under_1000_ms": sum(r["exact"] and r["final_ms"] is not None and r["final_ms"] < 1000 for r in spoken),
        "finals_under_1000_ms": sum(r["final_ms"] < 1000 for r in finals),
        "finals_delivered": len(finals), "previews_delivered": len(previews),
        "previews_exact": sum(r["preview_exact"] is True for r in previews),
        "preview_final_mismatches": sum(r["preview_final_mismatch"] is True for r in spoken),
        "silence_false_positives": sum(r["source_activity"] for r in results if not r["reference"]),
        "median_caption_ms": median("caption_ms"), "median_preview_ms": median("preview_ms"),
        "median_final_ms": median("final_ms"),
        "p95_final_ms": float(np.percentile(final_latencies, 95)) if final_latencies else None,
    }), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
