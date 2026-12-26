"""Build acoustic templates from independent Melo synthesis draws.

Run with .venv/bin/python scripts/build_phrase_verifier.py --recordings DIR.
Omit --recordings to synthesize new draws using the local Melo model.
The first four draws train the verifier. Draws four and five are held out.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.phrase_verifier import _features  # noqa: E402
from voice_translation.audio import SpeechAudioFilter, UtteranceSegmenter  # noqa: E402

# The remaining phrases are rejection examples only.
LABELS = (
    "Yes.", "Thank you.", "谢谢。", "S", "ess", "as", "and two", "and you",
    "two", "you", "yeah", "嗯", "写写", "你好", "好的", "No", "thanks",
    "不用", "us", "guess", "less",
    "谢谢！", "谢谢", "谢谢你。", "不用谢。", "不用谢", "不用客气。", "Yup.", "Yep.",
    "Yes, indeed.", "Thank you very much.", "Thank you so much.", "谢谢大家。", "非常感谢。", "不客气。",
)


def segment(path: Path) -> np.ndarray | None:
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not audio.size:
        return None
    divisor = math.gcd(rate, 48000)
    audio = resample_poly(audio, 48000 // divisor, rate // divisor)
    audible = np.flatnonzero(np.abs(audio) > 0.008)
    if audible.size:
        audio = audio[: min(len(audio), int(audible[-1]) + 1920)]
    raw = np.repeat(np.clip(audio * 32768, -32768, 32767).astype("<i2"), 2).tobytes()
    raw += bytes((-len(raw)) % 3840) + bytes(3840) * 65
    segments = UtteranceSegmenter(vad_mode=2, silence_ms=500).push(raw)
    return SpeechAudioFilter().process_segment(max(segments, key=len)) if segments else None


def synthesize(directory: Path, model: Path) -> None:
    import sherpa_onnx as sherpa

    config = sherpa.OfflineTtsConfig(
        model=sherpa.OfflineTtsModelConfig(
            vits=sherpa.OfflineTtsVitsModelConfig(
                model=str(model / "model.onnx"),
                lexicon=str(model / "lexicon.txt"),
                tokens=str(model / "tokens.txt"),
                noise_scale=0.667,
                noise_scale_w=0.8,
            ),
            provider="cpu",
            num_threads=4,
        ),
        rule_fsts=f"{model / 'date.fst'},{model / 'number.fst'}",
        max_num_sentences=1,
    )
    tts = sherpa.OfflineTts(config)
    for label, text in enumerate(LABELS):
        for draw in range(6):
            if (directory / f"{label}-{draw}.wav").exists():
                continue
            generation = sherpa.GenerationConfig()
            generation.speed = 1.0
            generation.sid = 0
            audio = tts.generate(text, generation)
            samples = np.asarray(audio.samples, dtype=np.float32)
            wavfile.write(directory / f"{label}-{draw}.wav", audio.sample_rate,
                          np.clip(samples * 32768, -32768, 32767).astype(np.int16))


def build(directory: Path, output: Path) -> None:
    features, labels = [], []
    for label in range(len(LABELS)):
        for draw in range(4):
            audio = segment(directory / f"{label}-{draw}.wav")
            feature = _features(audio) if audio is not None else None
            if feature is None:
                continue
            features.append(feature)
            labels.append(2 if label in (21, 22) else label)
    np.savez_compressed(output, features=np.stack(features), labels=np.asarray(labels, dtype=np.int16))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "models/tts/vits-melo-tts-zh_en")
    parser.add_argument("--output", type=Path, default=ROOT / "app/phrase_templates.npz")
    args = parser.parse_args()
    if args.recordings:
        build(args.recordings, args.output)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            synthesize(directory, args.model)
            build(directory, args.output)


if __name__ == "__main__":
    main()
