"""Conservative acoustic matching for a small set of synthesized short phrases."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft, signal

from voice_translation import Recognition

_PHRASES = {
    0: ("Yes.", "en"),
    1: ("Thank you.", "en"),
    2: ("谢谢。", "zh"),
    13: ("你好。", "zh"),
    14: ("好的。", "zh"),
    16: ("Thanks.", "en"),
}


@lru_cache(maxsize=1)
def _mel_bank() -> np.ndarray:
    def mel(hz: float) -> float:
        return 2595 * np.log10(1 + hz / 700)

    bins = 700 * (10 ** (np.linspace(mel(60), mel(7600), 42) / 2595) - 1)
    frequencies = np.arange(257) * 16000 / 512
    return np.maximum(
        0,
        np.minimum(
            (frequencies[None, :] - bins[:-2, None]) / (bins[1:-1, None] - bins[:-2, None]),
            (bins[2:, None] - frequencies[None, :]) / (bins[2:, None] - bins[1:-1, None]),
        ),
    )


def _features(samples: np.ndarray) -> np.ndarray | None:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not 1600 <= x.size <= 48000 or not np.isfinite(x).all():
        return None
    peak = np.max(np.abs(x))
    if peak < 0.008:
        return None
    active = np.flatnonzero(np.abs(x) > peak * 0.025)
    x = x[max(0, active[0] - 400) : min(len(x), active[-1] + 401)]
    x = signal.lfilter([1, -0.97], [1], x)
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160] * np.hamming(400)
    power = np.abs(fft.rfft(frames, n=512)) ** 2
    logmel = np.log(np.maximum(power @ _mel_bank().T, 1e-9)) / 8
    t = np.linspace(0, len(logmel) - 1, 32)
    a, b = np.floor(t).astype(int), np.ceil(t).astype(int)
    vector = logmel[a] + (logmel[b] - logmel[a]) * (t - a)[:, None]
    return (vector - vector.mean()).astype(np.float32)


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(__file__).with_name("phrase_templates.npz"), allow_pickle=False) as data:
        features, labels = data["features"], data["labels"]
    if (features.ndim != 3 or features.shape[1:] != (32, 40)
            or labels.ndim != 1 or len(labels) != len(features)
            or not np.issubdtype(labels.dtype, np.integer)
            or not np.isfinite(features).all()):
        raise ValueError("Invalid phrase templates")
    cepstra = fft.dct(features, type=2, norm="ortho", axis=2)[:, :, 1:14]
    return features, labels, cepstra


def verify_phrase(samples: np.ndarray) -> Recognition | None:
    """Match filtered 16 kHz mono audio, abstaining when evidence is weak."""
    feature = _features(samples)
    if feature is None:
        return None
    try:
        templates, labels, cepstra = _templates()
    except (OSError, ValueError, KeyError):
        return None
    if templates.ndim != 3 or templates.shape[1:] != (32, 40) or len(labels) != len(templates):
        return None
    distances = np.sqrt(np.mean((templates - feature) ** 2, axis=(1, 2)))
    # Compare each class using its two closest independent references.
    classes = np.unique(labels)
    classes = [label for label in classes if np.count_nonzero(labels == label) >= 2]
    if len(classes) < 2:
        return None

    def rank(values: np.ndarray) -> list[tuple[float, int]]:
        return sorted((float(np.sort(values[labels == label])[:2].mean()), int(label))
                      for label in classes)

    ranking = rank(distances)
    distance, label = ranking[0]
    if label not in _PHRASES or distance > 0.18 or ranking[1][0] - distance < 0.003:
        return None
    nearest = np.argsort(distances)[:2]
    if any(int(labels[index]) != label for index in nearest):
        return None
    # A cepstral projection supplies a second view of spectral shape.
    target = fft.dct(feature, type=2, norm="ortho", axis=1)[:, 1:14]
    cepstral_distances = np.sqrt(np.mean((cepstra - target) ** 2, axis=(1, 2)))
    if rank(cepstral_distances)[0][1] != label:
        return None
    text, language = _PHRASES[label]
    return Recognition(text=text, language=language)
