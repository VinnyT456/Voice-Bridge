"""Reusable, platform-independent speech translation SDK."""

from voice_translation.audio import StreamingAudioUpdate, UtteranceSegmenter
from voice_translation.pipeline import TranslationPipeline, language_pair
from voice_translation.queue import LatestQueue
from voice_translation.session import TranslationSession
from voice_translation.types import AudioBuffer, AudioChunk, Recognition, Speaker, TranslationResult

__all__ = [
    "AudioBuffer",
    "AudioChunk",
    "LatestQueue",
    "Recognition",
    "Speaker",
    "StreamingAudioUpdate",
    "TranslationPipeline",
    "TranslationResult",
    "TranslationSession",
    "UtteranceSegmenter",
    "language_pair",
]
