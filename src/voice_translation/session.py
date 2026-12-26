from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from voice_translation.pipeline import TranslationPipeline
from voice_translation.protocols import AudioSink, AudioSource
from voice_translation.types import TranslationResult


class TranslationSession:
    """Connect a phrase-producing audio source and playback sink to the SDK."""

    def __init__(
        self,
        pipeline: TranslationPipeline,
        source: AudioSource,
        sink: AudioSink | None = None,
        *,
        on_result: Callable[[TranslationResult], Any | Awaitable[Any]] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.source = source
        self.sink = sink
        self.on_result = on_result

    async def run(self) -> None:
        async for chunk in self.source.receive():
            result = await self.pipeline.process_segment(chunk)
            if result is None:
                continue
            if self.on_result is not None:
                callback_result = self.on_result(result)
                if hasattr(callback_result, "__await__"):
                    await callback_result
            if result.speech is not None and self.sink is not None:
                await self.sink.play(result.speech, result.speaker)
