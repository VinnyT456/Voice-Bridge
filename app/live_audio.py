from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import numpy as np
from opencc import OpenCC

from app.events import EventBroker
from app.audio_devices import play_to_virtual_microphone
from app.short_recognizer import short_recognizer
from app.phrase_verifier import verify_phrase
from voice_translation import (
    AudioBuffer,
    AudioChunk,
    Recognition,
    Speaker,
    TranslationPipeline,
)
from voice_translation.types import TranslationResult
from voice_translation.audio import SpeechAudioFilter, UtteranceSegmenter

logger = logging.getLogger(__name__)

# Finished phrases that may wait for a free worker before the oldest is skipped.
MAX_WAITING_PHRASES = 3
# Returned by playback when a phrase was deliberately not spoken.
SKIPPED = "skipped"


@dataclass
class _SpeculativeResult:
    recognition: Recognition | None
    translation: TranslationResult | None = None


@cache
def _simplified_converter() -> OpenCC:
    return OpenCC("t2s")


def _simplify_chinese(recognition: Recognition) -> Recognition:
    """Normalize live Chinese recognition without changing glossary entries."""
    if recognition.language.lower().split("-")[0] != "zh":
        return recognition
    text = _simplified_converter().convert(recognition.text)
    return replace(recognition, text=text) if text != recognition.text else recognition


def with_simplified_terms(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Add Simplified spellings of Chinese terms so they match live captions."""
    extra = []
    for entry in entries:
        if entry.get("source_language") == "zh":
            simplified = _simplified_converter().convert(entry.get("source_term", ""))
            if simplified != entry.get("source_term"):
                extra.append({**entry, "source_term": simplified})
    return [*entries, *extra]


def _text_language(text: str) -> str | None:
    """Identify a language when the writing system provides clear evidence."""
    han = any("\u4e00" <= c <= "\u9fff" for c in text)
    cyrillic = any("\u0400" <= c <= "\u04ff" for c in text)
    latin = any(c.isascii() and c.isalpha() for c in text)
    if han and cyrillic:
        return None
    if han:
        return "zh"
    if cyrillic:
        return "ru"
    return "en" if latin else None


def _substantive_text(text: str, language: str) -> bool:
    if language == "zh":
        return sum("\u4e00" <= c <= "\u9fff" for c in text) >= 3
    return len(re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)) >= 2


def _shares_a_word(first: str, second: str) -> bool:
    words = [set(re.findall(r"[^\W\d_]+", text.casefold())) for text in (first, second)]
    return bool(words[0] & words[1])


def _voiced_seconds(samples: np.ndarray) -> float:
    """Estimate voiced time in 20 ms frames, excluding the VAD's quiet tail."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    frame_size = 320
    count = audio.size // frame_size
    if not count or not np.isfinite(audio).all():
        return 0.0
    frames = audio[: count * frame_size].reshape(count, frame_size)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(0.002, float(rms.max()) * 0.15)
    return float(np.count_nonzero(rms >= threshold)) * 0.02


def _valid_short_preview(recognized: Recognition | None, direction: str) -> bool:
    if recognized is None or direction not in {"both", "en", "zh"}:
        return False
    language = recognized.language.lower()
    if language not in {"en", "zh"} or (direction != "both" and language == direction):
        return False
    text = recognized.text.strip()
    if _text_language(text) != language:
        return False
    if language == "zh":
        return (not any(c.isascii() and c.isalpha() for c in text)
                and sum("\u4e00" <= c <= "\u9fff" for c in text) >= 2)
    return sum(c.isascii() and c.isalpha() for c in text) >= 2


def _same_short_text(first: Recognition, second: Recognition) -> bool:
    def normalize(text: str) -> str:
        return "".join(c.casefold() for c in text if c.isalnum())

    return (first.language.lower() == second.language.lower()
            and bool(normalize(first.text))
            and normalize(first.text) == normalize(second.text))


def _private_short_phrase(recognized: Recognition) -> bool:
    """Limit private guesses to two English words or at least two Han characters."""
    if recognized.language.lower() == "zh":
        return sum("\u4e00" <= c <= "\u9fff" for c in recognized.text) >= 2
    if recognized.language.lower() == "en":
        return bool(re.fullmatch(r"\s*[A-Za-z]+\s+[A-Za-z]+[.!?]?\s*", recognized.text))
    return False


class LiveAudioSession:
    """Translate a single live microphone or system-audio source."""

    def __init__(
        self,
        models: Any,
        broker: EventBroker,
        *,
        source: str,
        direction: str,
        vad_mode: int,
        silence_ms: int,
        mic_output_device: int | None = None,
        whisper_refinement: bool = True,
        speech_output: bool = True,
    ) -> None:
        self.models = models
        self.broker = broker
        self.source = source
        self.direction = direction
        self.mic_output_device = mic_output_device
        self.whisper_refinement = whisper_refinement
        self.speech_output = speech_output
        self.speaker = Speaker(
            id=f"live-{source}",
            name="Microphone" if source == "microphone" else "Computer audio",
        )
        self.session_id = uuid.uuid4().hex
        # VAD keeps recognition focused on speech without adding another model's
        # startup or per-chunk processing delay.
        self.segmenter = UtteranceSegmenter(
            vad_mode=vad_mode,
            silence_ms=silence_ms,
            speculative=whisper_refinement,
            continuous=source == "system",
        )
        self.audio_filter = SpeechAudioFilter()
        self.pipeline = TranslationPipeline(
            recognizer=models,
            translator=models,
            synthesizer=models,
            direction=direction,  # type: ignore[arg-type]
        )
        self.transcript_id: str | None = None
        self._started_at: dict[str, float] = {}
        self.revision = 0
        self.last_text = ""
        self.last_language = "en"
        self.final_tasks: set[asyncio.Task[None]] = set()
        self.preview_tasks: set[asyncio.Task[Any]] = set()
        self._speculative_task: asyncio.Task[_SpeculativeResult] | None = None
        self._speculation: tuple[
            np.ndarray, str | None, asyncio.Task[_SpeculativeResult],
            asyncio.Task[Recognition | None],
        ] | None = None
        self._next_utterance_sequence = 0
        self._next_output_sequence = 0
        self._skip_output_before = 0
        self._output_condition = asyncio.Condition()
        config = getattr(models, "config", None)
        self._worker_limit = max(1, int(getattr(config, "pipeline_workers", 2)))
        self._running = 0
        self._voicing = 0
        self._waiting: deque[asyncio.Future[bool]] = deque()
        # Phrases still holding a worker slot, keyed by transcript id.
        self._busy: set[str] = set()

    async def _publish(self, event: dict[str, Any]) -> None:
        """Send a caption event with its phrase's start time, so windows can keep the order."""
        transcript_id = event["transcript_id"]
        started_at = self._started_at.get(transcript_id)
        if started_at is not None:
            event = {**event, "started_at": started_at}
        if event["type"] in {"transcript", "transcript_discard"}:
            self._started_at.pop(transcript_id, None)
        await self.broker.publish(event)

    async def push(self, packet: bytes) -> None:
        for update in self.segmenter.push_streaming(packet):
            phrase_completed_at = time.perf_counter() if update.ended else None
            if update.started or self.transcript_id is None:
                self.transcript_id = uuid.uuid4().hex
                self._started_at[self.transcript_id] = time.time()
                self.revision = 0
                self.last_text = ""

            transcript_id = self.transcript_id
            try:
                clean_samples = self.audio_filter.process_stream(
                    update.samples,
                    reset=update.started,
                )
                recognized = await asyncio.to_thread(
                    self.models.recognize_stream,
                    self.session_id,
                    clean_samples,
                    started=update.started,
                    ended=update.ended,
                    language_hint="ru" if self.direction == "ru-en" else None,
                )
            except Exception as exc:
                logger.exception("Live streaming recognition failed")
                await self.broker.publish(
                    {"type": "warning", "message": f"Live speech recognition failed: {exc}"}
                )
                if not update.ended:
                    continue
                # The complete VAD segment can still be recognized by Whisper.
                recognized = Recognition(text="", language=self.last_language)

            text = recognized.text.strip() or self.last_text
            language = recognized.language or self.last_language
            if text and text != self.last_text:
                self.last_text = text
                self.last_language = language
                self.revision += 1
                await self._publish(
                    {
                        "type": "transcript_partial",
                        "transcript_id": transcript_id,
                        "revision": self.revision,
                        "partial": True,
                        "speaker": self.speaker.name,
                        "speaker_id": self.speaker.id,
                        "source": text,
                        "translated": "",
                        "source_language": language,
                    }
                )

            speculative_segment = getattr(update, "speculative_segment", None)
            if speculative_segment is not None:
                self._speculation = None
                can_refine = getattr(self.models, "can_refine", None)
                if (self.whisper_refinement and callable(getattr(self.models, "recognize", None))
                        and (not callable(can_refine) or can_refine())
                        and (self._speculative_task is None or self._speculative_task.done())):
                    current = Recognition(text=self.last_text, language=self.last_language)
                    hint = self._refinement_hint(current)
                    verification = asyncio.create_task(self._verify_segment(speculative_segment))
                    task = asyncio.create_task(
                        self._speculate_segment(speculative_segment, hint, verification)
                    )
                    self._speculative_task = task
                    self._speculation = (speculative_segment, hint, task, verification)

            if update.ended:
                final_text = text or self.last_text
                final_language = language or self.last_language
                can_refine = getattr(self.models, "can_refine", None)
                refinement_available = (
                    self.whisper_refinement and update.segment is not None
                    and callable(getattr(self.models, "recognize", None))
                    and (not callable(can_refine) or can_refine())
                )
                if final_text or refinement_available:
                    output_sequence = None
                    if self.mic_output_device is not None:
                        output_sequence = self._next_utterance_sequence
                        self._next_utterance_sequence += 1
                    final_recognition = Recognition(
                        text=final_text,
                        language=final_language,
                        confidence_hint=recognized.confidence_hint,
                    )
                    queued_at = time.perf_counter()
                    speculative_task = None
                    verification_task = None
                    if self._speculation is not None and update.segment is not None:
                        _, hint, candidate, verification = self._speculation
                        if (hint == self._refinement_hint(final_recognition)
                                and update.speculation_valid):
                            speculative_task = candidate
                            verification_task = verification
                    task = asyncio.create_task(
                        self._process_when_free(
                            self._admit(),
                            transcript_id,
                            final_recognition,
                            self.revision,
                            update.segment,
                            output_sequence,
                            queued_at,
                            phrase_completed_at,
                            speculative_task,
                            verification_task,
                        ),
                        name=f"live-translation-{transcript_id[:8]}",
                    )
                    self.final_tasks.add(task)
                    task.add_done_callback(self.final_tasks.discard)
                else:
                    self._started_at.pop(transcript_id, None)
                self._speculation = None
                self._reset_transcript()

    def _admit(self) -> asyncio.Future[bool]:
        """Queue a phrase. Resolves False if it is skipped to stay close to live."""
        turn: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        if self._running < self._worker_limit:
            self._running += 1
            turn.set_result(True)
        else:
            self._waiting.append(turn)
            if len(self._waiting) > MAX_WAITING_PHRASES:
                self._waiting.popleft().set_result(False)
        return turn

    def _release(self, transcript_id: str) -> None:
        """Free this phrase's worker slot. Safe to call more than once."""
        if transcript_id not in self._busy:
            return
        self._busy.discard(transcript_id)
        if self._waiting:
            self._waiting.popleft().set_result(True)
        else:
            self._running -= 1

    async def _process_when_free(
        self, turn: asyncio.Future[bool], transcript_id: str, recognized: Recognition,
        revision: int, audio_segment: np.ndarray | None, output_sequence: int | None,
        *args: Any,
    ) -> None:
        if not await turn:
            metrics = getattr(self.models, "metrics", None)
            if metrics is not None:
                metrics.increment("dropped_phrases")
            await self._publish({
                "type": "transcript_discard",
                "transcript_id": transcript_id,
                "revision": revision + 1,
            })
            if output_sequence is not None:
                await self._play_in_order(output_sequence, None)
            return
        self._busy.add(transcript_id)
        try:
            await self._translate_and_speak(
                transcript_id, recognized, revision, audio_segment, output_sequence, *args
            )
        finally:
            self._release(transcript_id)

    def _refinement_hint(self, recognized: Recognition) -> str | None:
        expected_source = {"en": "zh", "zh": "en", "en-ru": "en", "ru-en": "ru"}.get(self.direction)
        if (expected_source and recognized.language.lower() == expected_source
                and _text_language(recognized.text) == expected_source
                and _substantive_text(recognized.text, expected_source)):
            return expected_source
        return None

    def _verified_phrase(
        self, audio_segment: np.ndarray, filtered: np.ndarray | None = None,
    ) -> Recognition | None:
        if (not self.whisper_refinement or self.direction not in {"both", "en", "zh"}
                or not 0 < audio_segment.size <= 32_000):
            return None
        try:
            samples = filtered if filtered is not None else self.audio_filter.process_segment(audio_segment)
            recognized = verify_phrase(samples)
            if recognized is None or not _valid_short_preview(recognized, self.direction):
                return None
            return _simplify_chinese(recognized)
        except Exception:
            logger.exception("Short phrase verification failed")
            return None

    async def _verify_segment(self, audio_segment: np.ndarray) -> Recognition | None:
        if (not self.whisper_refinement or self.direction not in {"both", "en", "zh"}
                or not 0 < audio_segment.size <= 32_000):
            return None
        return await asyncio.to_thread(self._verified_phrase, audio_segment)

    async def _speculate_segment(
        self, audio_segment: np.ndarray, hint: str | None,
        verification: asyncio.Task[Recognition | None],
    ) -> _SpeculativeResult:
        """Prepare a verified translation privately until the exact endpoint is known."""
        verified = await asyncio.shield(verification)
        if verified is not None:
            try:
                translation = await self.pipeline.process_recognition(
                    verified, self.speaker, synthesize=False
                )
                return _SpeculativeResult(verified, translation)
            except Exception:
                logger.exception("Speculative phrase translation failed")
                return _SpeculativeResult(verified)
        refined = await self._refine_segment(
            audio_segment, hint, verification_checked=True,
            streamed=Recognition(self.last_text, self.last_language),
        )
        if refined is None or refined.no_speech or not refined.text.strip():
            return _SpeculativeResult(refined)
        # Translate during the pause too, so the caption is ready when the phrase ends.
        try:
            return _SpeculativeResult(refined, await self.pipeline.process_recognition(
                _simplify_chinese(refined), self.speaker, synthesize=False
            ))
        except Exception:
            logger.exception("Speculative phrase translation failed")
            return _SpeculativeResult(refined)

    async def _refine_segment(
        self, audio_segment: np.ndarray, hint: str | None,
        filtered: np.ndarray | None = None,
        *, verification_checked: bool = False, streamed: Recognition | None = None,
    ) -> Recognition | None:
        try:
            if not verification_checked:
                verified = await asyncio.to_thread(self._verified_phrase, audio_segment, filtered)
                if verified is not None:
                    return verified

            def recognize_segment() -> Recognition:
                samples = filtered if filtered is not None else self.audio_filter.process_segment(audio_segment)
                quick = (self._recognize_short(samples)
                         or self._recognize_chinese(samples, streamed.language if streamed else None)
                         or self._recognize_quickly(samples, streamed))
                if quick is not None:
                    return quick
                recognize = getattr(self.models, "recognize_live", self.models.recognize)
                return recognize(
                    AudioChunk(samples=samples, sample_rate=16_000, speaker=self.speaker),
                    language_hint=hint,
                )

            return await asyncio.to_thread(recognize_segment)
        except Exception:
            logger.exception("Whisper could not refine a live transcript")
            return None

    def _recognize_short(self, samples: np.ndarray) -> Recognition | None:
        """Accept a short phrase when two fast recognizers independently hear the same thing.

        The streaming recognizer often has nothing yet for a phrase this short, so
        it cannot choose the recognizer. Returns None to use the longer route.
        """
        available = getattr(self.models, "can_recognize_quickly", None)
        if (self.direction not in {"both", "en", "zh"} or not 0 < samples.size <= 32_000
                or not callable(available) or not available()
                or not short_recognizer.available()):
            return None
        first = short_recognizer.recognize(samples)
        if not _valid_short_preview(first, self.direction):
            return None
        hotwords = getattr(self.models, "_whisper_hotwords", None)
        if callable(hotwords) and hotwords(first.language):
            return None
        try:
            if first.language == "zh":
                second = self.models.recognize_stream(
                    "short-phrase-check", np.pad(samples, (0, 12_800)), started=True, ended=True,
                )
            else:
                second = self.models.recognize_quickly(samples)
        except Exception:
            logger.exception("Short phrase check failed; using the longer route")
            return None
        same = _same_short_text(_simplify_chinese(first), _simplify_chinese(second))
        return first if same else None

    def _recognize_chinese(
        self, samples: np.ndarray, language_guess: str | None,
    ) -> Recognition | None:
        """Use SenseVoice for Chinese: fewer errors than Whisper small, and much faster.

        Returns None to fall back to Whisper, which is also the only recognizer
        that can favour the user's glossary terms.
        """
        if language_guess != "zh" or self.direction not in {"both", "en"}:
            return None
        hotwords = getattr(self.models, "_whisper_hotwords", None)
        if (callable(hotwords) and hotwords("zh")) or not short_recognizer.available():
            return None
        result = short_recognizer.recognize(samples)
        if (result is None or result.language != "zh"
                or not _substantive_text(result.text, "zh")):
            return None
        return result

    def _recognize_quickly(
        self, samples: np.ndarray, streamed: Recognition | None,
    ) -> Recognition | None:
        """Use GigaAM for English and Russian: fewer errors than Whisper small, and faster.

        It cannot report a language or silence, so it is trusted only when it agrees
        with what the streaming recognizer heard. Returns None to fall back to Whisper.
        """
        language = streamed.language if streamed is not None else None
        sources = {"both": "en", "zh": "en", "en-ru": "en", "ru-en": "ru"}
        if language is None or sources.get(self.direction) != language:
            return None
        available = getattr(self.models, "can_recognize_quickly", None)
        hotwords = getattr(self.models, "_whisper_hotwords", None)
        if (not callable(available) or not available()
                or (callable(hotwords) and hotwords(language))
                or not _substantive_text(streamed.text, language)):
            return None
        try:
            result = self.models.recognize_quickly(samples)
        except Exception:
            logger.exception("Quick recognition failed; using Whisper")
            return None
        if (_text_language(result.text) != language
                or not _substantive_text(result.text, language)
                or not _shares_a_word(result.text, streamed.text)):
            return None
        return result

    async def _translate_and_speak(
        self,
        transcript_id: str | None,
        recognized: Recognition,
        revision: int,
        audio_segment: np.ndarray | None,
        output_sequence: int | None,
        queued_at: float,
        phrase_completed_at: float | None = None,
        speculative_task: asyncio.Task[_SpeculativeResult] | None = None,
        verification_task: asyncio.Task[Recognition | None] | None = None,
    ) -> None:
        output_sequence_finished = False
        preview_published = False
        final_published = False
        preview_result = None
        preview_private = False
        preview_recognition = None
        filtered_task = None
        metrics = getattr(self.models, "metrics", None)
        if metrics is not None:
            metrics.record_queue_wait((time.perf_counter() - queued_at) * 1000)
        try:
            verified = (await asyncio.shield(verification_task) if verification_task is not None
                        else await self._verify_segment(audio_segment)
                        if audio_segment is not None else None)
            verified_translation = None
            early_translation: TranslationResult | None = None
            if verified is not None and speculative_task is not None:
                candidate = await asyncio.shield(speculative_task)
                if (candidate.recognition is not None
                        and candidate.recognition.text == verified.text
                        and candidate.recognition.language == verified.language):
                    verified_translation = candidate.translation

            async def refine_with_whisper() -> Recognition | None:
                nonlocal early_translation
                if verified is not None:
                    return verified
                if not self.whisper_refinement or audio_segment is None or not callable(
                    getattr(self.models, "recognize", None)
                ):
                    return None
                can_refine = getattr(self.models, "can_refine", None)
                if callable(can_refine) and not can_refine():
                    return None
                try:
                    filtered = await asyncio.shield(filtered_task) if filtered_task else None
                    if speculative_task is not None:
                        result = await asyncio.shield(speculative_task)
                        if result.recognition is not None:
                            early_translation = result.translation
                            return result.recognition
                    return await self._refine_segment(
                        audio_segment, self._refinement_hint(recognized), filtered,
                        verification_checked=True, streamed=recognized,
                    )
                except Exception:
                    # Keep the streaming transcript if the accuracy pass fails.
                    logger.exception("Whisper could not refine a live transcript")
                    return None

            async def make_preview():
                nonlocal preview_private, preview_recognition
                try:
                    samples = await asyncio.shield(filtered_task)
                    short = await asyncio.to_thread(short_recognizer.recognize, samples)
                    if not _valid_short_preview(short, self.direction):
                        return None
                    short = _simplify_chinese(short)
                    if voiced_seconds < 0.5 and not _same_short_text(short, recognized):
                        if not _same_short_text(short, _simplify_chinese(recognized)):
                            if not _private_short_phrase(short):
                                return None
                            preview_private = True
                    preview_recognition = short
                    return await self.pipeline.process_recognition(
                        short, self.speaker, synthesize=False
                    )
                except Exception:
                    logger.exception("Optional short speech preview failed")
                    return None

            preview_task = None
            voiced_seconds = 0.0
            can_refine = getattr(self.models, "can_refine", None)
            preview_eligible = (verified is None and self.whisper_refinement and audio_segment is not None
                    and self.direction in {"both", "en", "zh"}
                    and callable(getattr(self.models, "recognize", None))
                    and (not callable(can_refine) or can_refine())
                    and short_recognizer.available())
            if preview_eligible:
                voiced_seconds = _voiced_seconds(audio_segment)
            if preview_eligible and 0.12 <= voiced_seconds <= 1.25:
                filtered_task = asyncio.create_task(asyncio.to_thread(
                    self.audio_filter.process_segment, audio_segment
                ))
                self.preview_tasks.add(filtered_task)
                filtered_task.add_done_callback(self.preview_tasks.discard)
                preview_task = asyncio.create_task(make_preview())
                self.preview_tasks.add(preview_task)
                preview_task.add_done_callback(self.preview_tasks.discard)
            whisper_task = asyncio.create_task(refine_with_whisper())
            try:
                if preview_task is not None:
                    done, _ = await asyncio.wait(
                        {preview_task, whisper_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if preview_task in done and whisper_task not in done:
                        preview_result = preview_task.result()
                        if (preview_result is not None and preview_result.translated_text
                                and not preview_private):
                            revision += 1
                            event = preview_result.to_dict()
                            event.update(type="transcript_partial", transcript_id=transcript_id,
                                         revision=revision, partial=True, preview=True)
                            await self._publish(event)
                            preview_published = True
                whisper_result = await asyncio.shield(whisper_task)
                if (preview_result is None and preview_task is not None
                        and preview_task.done() and not preview_task.cancelled()):
                    preview_result = preview_task.result()
            finally:
                if not whisper_task.done():
                    await asyncio.shield(whisper_task)
            final_recognition = _simplify_chinese(
                verified if verified is not None
                else self._select_recognition(recognized, whisper_result)
            )
            if not final_recognition.text.strip():
                # Noise: remove any provisional caption this phrase already showed.
                preview_published = False
                await self._publish({
                    "type": "transcript_discard",
                    "transcript_id": transcript_id,
                    "revision": revision + 1,
                })
                return
            # A single Latin letter can be a valid utterance. Only restore a
            # longer word when the independent streaming result agrees with it.
            if (not preview_private and preview_result is not None and preview_result.source_language == "en"
                    and final_recognition.language == "en"
                    and re.fullmatch(r"[A-Za-z][.!?]?", final_recognition.text.strip())):
                word = re.fullmatch(r"([A-Za-z]{3,})[.!?]?", preview_result.source_text.strip())
                stream_word = re.fullmatch(r"([A-Za-z]{3,})[.!?]?", recognized.text.strip())
                if (word and stream_word and word[1].lower() == stream_word[1].lower()
                        and word[1][-1].lower() == final_recognition.text.strip()[0].lower()):
                    final_recognition = recognized
            source_changed = (
                final_recognition.text.strip() != (
                    preview_result.source_text if preview_published else recognized.text.strip()
                )
                or final_recognition.language != (
                    preview_result.source_language if preview_published else recognized.language
                )
            )
            if source_changed:
                revision += 1
                await self._publish(
                    {
                        "type": "transcript_partial",
                        "transcript_id": transcript_id,
                        "revision": revision,
                        "partial": True,
                        "speaker": self.speaker.name,
                        "speaker_id": self.speaker.id,
                        "source": final_recognition.text.strip(),
                        "translated": "",
                        "source_language": final_recognition.language,
                    }
                )
            if (preview_result is None and preview_task is not None
                    and preview_recognition is not None
                    and final_recognition.text.strip() == preview_recognition.text.strip()
                    and final_recognition.language == preview_recognition.language):
                preview_result = await asyncio.shield(preview_task)
            if verified_translation is not None:
                result = verified_translation
            elif (preview_result is not None
                    and final_recognition.text.strip() == preview_result.source_text
                    and final_recognition.language == preview_result.source_language):
                result = preview_result
            elif (early_translation is not None
                    and final_recognition.text.strip() == early_translation.source_text
                    and final_recognition.language == early_translation.source_language):
                result = early_translation
            else:
                result = await self.pipeline.process_recognition(
                    final_recognition, self.speaker, synthesize=False
                )
            if result is None:
                return

            if result.translated_text:
                revision += 1
                translation_event = result.to_dict()
                translation_event.update(
                    {
                        "type": "transcript_partial",
                        "transcript_id": transcript_id,
                        "revision": revision,
                        "partial": True,
                    }
                )
                await self._publish(translation_event)
                # The accuracy pass has confirmed or replaced the provisional text.
                preview_published = False
                if metrics is not None:
                    metrics.record_stage(
                        "caption", (time.perf_counter() - (phrase_completed_at or queued_at)) * 1000
                    )

            # Publish the finished caption before the voice, which takes far longer.
            event = result.to_dict()
            event["transcript_id"] = transcript_id
            event["revision"] = revision + 1
            await self._publish(event)
            final_published = True

            can_synthesize = getattr(self.models, "can_synthesize", None)
            if not self.speech_output or (
                callable(can_synthesize) and not can_synthesize(result.target_language)
            ):
                return
            speaks_to_mic = output_sequence is not None and self.mic_output_device is not None
            # Voice and playback are serialized elsewhere, so they must not hold up later captions.
            self._release(transcript_id)
            if (speaks_to_mic and output_sequence < self._skip_output_before) or (
                self._voicing > MAX_WAITING_PHRASES
            ):
                return
            self._voicing += 1
            try:
                result = await self.pipeline.synthesize_result(result)
            except Exception:
                logger.exception("Translated speech generation failed")
                await self.broker.publish(
                    {
                        "type": "warning",
                        "message": "Could not generate translated speech. Captions are still available.",
                    }
                )
                return
            finally:
                self._voicing -= 1
            if result.speech is None:
                return
            voice_event = {"type": "transcript_audio", "transcript_id": transcript_id}
            if speaks_to_mic:
                error = await self._play_in_order(output_sequence, result.speech)
                output_sequence_finished = True
                voice_event["mic_replaced"] = error is None
                if error is None:
                    voice_event["audio_output"] = "virtual_microphone"
                elif error != SKIPPED:
                    voice_event["audio_wav_base64"] = self._audio_wav_base64(result.speech)
                    await self.broker.publish(
                        {
                            "type": "warning",
                            "message": f"Could not send translated speech to the virtual microphone: {error}",
                        }
                    )
            else:
                voice_event["audio_wav_base64"] = self._audio_wav_base64(result.speech)
            await self.broker.publish(voice_event)
        except Exception:
            logger.exception("Live translation or speech playback preparation failed")
            await self.broker.publish(
                {
                    "type": "warning",
                    "message": "Could not finish the live translation. Try speaking again.",
                }
            )
        finally:
            if preview_published and not final_published:
                await self._publish({
                    "type": "transcript_discard",
                    "transcript_id": transcript_id,
                    "revision": revision + 1,
                })
            if (
                output_sequence is not None
                and self.mic_output_device is not None
                and not output_sequence_finished
            ):
                self._release(transcript_id)
                await self._play_in_order(output_sequence, None)

    def _select_recognition(
        self, streaming: Recognition, refined: Recognition | None
    ) -> Recognition:
        """Use independently detected refinement when its language fits the text and direction."""
        if refined is not None and refined.no_speech:
            # Trust the streaming recognizer only if it heard a real phrase.
            if _substantive_text(streaming.text, streaming.language):
                return streaming
            return refined
        if refined is None or not refined.text.strip():
            return streaming
        if not streaming.text.strip():
            # Preserve the source caption even when the direction cannot translate it.
            return refined
        from voice_translation.pipeline import language_pair

        language = refined.language.lower().split("-")[0]
        if language not in {"en", "zh", "ru"} or language_pair(
            language, self.direction, refined.text
        ) is None:
            return streaming
        if streaming.text.strip() and language != streaming.language.lower().split("-")[0]:
            if _text_language(refined.text) != language:
                return streaming
        return refined

    def stop_speaking(self) -> None:
        """Skip translated speech for every phrase that has already ended."""
        self._skip_output_before = self._next_utterance_sequence

    async def _play_in_order(
        self, sequence: int, audio: AudioBuffer | None
    ) -> str | None:
        """Play completed phrases in capture order, even when MT jobs race."""
        async with self._output_condition:
            await self._output_condition.wait_for(
                lambda: sequence == self._next_output_sequence
            )
            error = None
            if audio is not None and sequence < self._skip_output_before:
                error = SKIPPED
            elif (audio is not None
                    and self._next_utterance_sequence - sequence > MAX_WAITING_PHRASES + 1):
                # Speaking this would push the virtual microphone further behind.
                error = SKIPPED
                metrics = getattr(self.models, "metrics", None)
                if metrics is not None:
                    metrics.increment("dropped_phrases")
            elif audio is not None and self.mic_output_device is not None:
                playback_started = time.perf_counter()
                metrics = getattr(self.models, "metrics", None)
                try:
                    await asyncio.to_thread(
                        play_to_virtual_microphone, audio, self.mic_output_device
                    )
                except Exception as exc:
                    logger.exception("Could not play translated speech to virtual microphone")
                    error = str(exc)
                finally:
                    if metrics is not None:
                        metrics.record_stage(
                            "playback", (time.perf_counter() - playback_started) * 1000
                        )
            self._next_output_sequence += 1
            self._output_condition.notify_all()
            return error

    @staticmethod
    def _audio_wav_base64(audio: AudioBuffer) -> str:
        import base64
        import io
        import wave

        channels = max(1, int(audio.channels))
        samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1, channels)
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
        output = io.BytesIO()
        with wave.open(output, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(audio.sample_rate))
            wav_file.writeframes(pcm.tobytes())
        return base64.b64encode(output.getvalue()).decode("ascii")

    def _reset_transcript(self) -> None:
        reset = getattr(self.models, "reset_streams", None)
        if reset is not None:
            reset(self.session_id)
        self.transcript_id = None
        self.last_text = ""

    async def close(self) -> None:
        # Let the VAD close a phrase that was still active when the source stopped.
        await self.flush()
        self._reset_transcript()
        if self.final_tasks:
            await asyncio.gather(*self.final_tasks, return_exceptions=True)
        if self._speculative_task is not None:
            await asyncio.gather(self._speculative_task, return_exceptions=True)
        if self.preview_tasks:
            await asyncio.gather(*self.preview_tasks, return_exceptions=True)

    async def flush(self) -> None:
        # Allow the longest supported VAD pause plus a frame for packet alignment.
        await self.push(bytes(3_840 * 60))
