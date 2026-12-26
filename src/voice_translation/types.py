from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Speaker:
    id: str
    name: str


@dataclass(frozen=True)
class AudioChunk:
    """A complete speech segment. Samples should be mono float32 unless noted."""

    samples: np.ndarray
    sample_rate: int
    speaker: Speaker


@dataclass(frozen=True)
class AudioBuffer:
    samples: np.ndarray
    sample_rate: int
    channels: int = 1


@dataclass(frozen=True)
class Recognition:
    text: str
    language: str
    confidence_hint: float | None = None
    # The recognizer judged the audio to be noise rather than speech.
    no_speech: bool = False


@dataclass(frozen=True)
class TranslationResult:
    speaker: Speaker
    source_text: str
    translated_text: str
    source_language: str
    target_language: str | None
    confidence_hint: float | None = None
    speech: AudioBuffer | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the text event without serializing its optional audio samples."""
        return {
            "type": "transcript",
            "speaker": self.speaker.name,
            "speaker_id": self.speaker.id,
            "source": self.source_text,
            "translated": self.translated_text,
            "source_language": self.source_language,
            "target_language": self.target_language or "",
            "confidence_hint": self.confidence_hint,
        }
