from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from voice_translation.types import AudioBuffer, AudioChunk, Recognition, Speaker


@runtime_checkable
class SpeechRecognizer(Protocol):
    def recognize(self, chunk: AudioChunk) -> Recognition: ...


@runtime_checkable
class TextTranslator(Protocol):
    def translate(self, text: str, source_language: str, target_language: str) -> str: ...


@runtime_checkable
class SpeechSynthesizer(Protocol):
    def synthesize(self, text: str, language: str) -> AudioBuffer: ...


@runtime_checkable
class AudioSource(Protocol):
    def receive(self) -> AsyncIterator[AudioChunk]: ...


@runtime_checkable
class AudioSink(Protocol):
    async def play(self, audio: AudioBuffer, speaker: Speaker) -> None: ...
