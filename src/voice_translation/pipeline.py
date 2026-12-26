from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, Literal

from voice_translation.protocols import SpeechRecognizer, SpeechSynthesizer, TextTranslator
from voice_translation.types import AudioChunk, Recognition, Speaker, TranslationResult

Direction = Literal["both", "en", "zh", "en-ru", "ru-en"]
ResultHandler = Callable[[TranslationResult], Any | Awaitable[Any]]


def language_pair(
    detected_language: str, direction: Direction, text: str = ""
) -> tuple[str, str] | None:
    language = detected_language.lower()
    if len(text.split()) <= 4:
        has_han = any("\u4e00" <= character <= "\u9fff" for character in text)
        has_latin = any(character.isascii() and character.isalpha() for character in text)
        has_cyrillic = any("\u0400" <= character <= "\u04ff" for character in text)
        if has_han and not has_latin:
            language = "zh"
        elif has_cyrillic and not has_latin and not has_han:
            language = "ru"
        elif has_latin and not has_han:
            language = "en"
    if direction in {"en-ru", "ru-en"}:
        source, target = direction.split("-", maxsplit=1)
        return (source, target) if language.startswith(source) else None
    if language.startswith("zh"):
        source = "zh"
    elif language.startswith("en"):
        source = "en"
    else:
        return None

    if direction == "both":
        return source, "zh" if source == "en" else "en"
    if direction != source:
        return source, direction
    return None


async def _invoke(callable_object: Callable[..., Any], *args: Any) -> Any:
    if inspect.iscoroutinefunction(callable_object):
        return await callable_object(*args)
    value = await asyncio.to_thread(callable_object, *args)
    if inspect.isawaitable(value):
        return await value
    return value


class TranslationPipeline:
    """Framework-independent speech → translation → speech orchestration.

    Feed this class complete speech segments from any audio platform. Implement
    the recognizer, translator, and synthesizer protocols to use different models.
    """

    def __init__(
        self,
        recognizer: SpeechRecognizer,
        translator: TextTranslator,
        synthesizer: SpeechSynthesizer | None = None,
        *,
        direction: Direction = "both",
        on_result: ResultHandler | None = None,
    ) -> None:
        self.recognizer = recognizer
        self.translator = translator
        self.synthesizer = synthesizer
        self.direction = direction
        self.on_result = on_result

    def set_direction(self, direction: Direction) -> None:
        if direction not in {"both", "en", "zh", "en-ru", "ru-en"}:
            raise ValueError("Choose a supported translation direction.")
        self.direction = direction

    async def process_segment(
        self, chunk: AudioChunk, *, synthesize: bool = True
    ) -> TranslationResult | None:
        """Recognize and translate a segment, optionally generating spoken output."""
        recognized = await _invoke(self.recognizer.recognize, chunk)
        return await self.process_recognition(
            recognized, chunk.speaker, synthesize=synthesize
        )

    async def process_recognition(
        self,
        recognized: Recognition,
        speaker: Speaker,
        *,
        synthesize: bool = True,
    ) -> TranslationResult | None:
        """Translate text that is already available from a streaming recognizer."""
        source_text = recognized.text.strip()
        if not source_text:
            return None

        pair = language_pair(recognized.language, self.direction, source_text)
        if pair is None:
            result = TranslationResult(
                speaker=speaker,
                source_text=source_text,
                translated_text="",
                source_language=recognized.language,
                target_language=None,
                confidence_hint=recognized.confidence_hint,
            )
        else:
            source_language, target_language = pair
            translated = await _invoke(
                self.translator.translate, source_text, source_language, target_language
            )
            result = TranslationResult(
                speaker=speaker,
                source_text=source_text,
                translated_text=translated,
                source_language=source_language,
                target_language=target_language,
                confidence_hint=recognized.confidence_hint,
            )
            if synthesize:
                result = await self.synthesize_result(result)

        if self.on_result is not None:
            await _invoke(self.on_result, result)
        return result

    async def synthesize_result(self, result: TranslationResult) -> TranslationResult:
        """Generate speech for an already translated result."""
        if (
            self.synthesizer is None
            or not result.translated_text
            or not result.target_language
        ):
            return result
        speech = await _invoke(
            self.synthesizer.synthesize,
            result.translated_text,
            result.target_language,
        )
        return replace(result, speech=speech)
