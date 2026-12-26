import asyncio
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app.live_audio import LiveAudioSession, _valid_short_preview, _voiced_seconds
from app.short_recognizer import ShortRecognizer
from voice_translation import Recognition


def speech(seconds=0.7):
    t = np.arange(round(16000 * seconds), dtype=np.float32) / 16000
    return np.concatenate((0.1 * np.sin(2 * np.pi * 220 * t), np.zeros(8000, np.float32)))


class Broker:
    def __init__(self):
        self.events = []
        self.preview = threading.Event()

    async def publish(self, event):
        self.events.append(event)
        if event.get("preview"):
            self.preview.set()


class Models:
    def __init__(self, broker, final):
        self.broker = broker
        self.final = final
        self.translations = []
        self.syntheses = []

    def recognize(self, chunk):
        return self.final

    def recognize_live(self, chunk, language_hint=None):
        self.broker.preview.wait(timeout=2)
        return self.final

    def translate(self, text, source, target):
        self.translations.append((text, source, target))
        return "translated " + text

    def synthesize(self, text, language):
        self.syntheses.append(text)
        return None


class ShortPreviewTests(unittest.IsolatedAsyncioTestCase):
    def session(self, final, **options):
        broker = Broker()
        models = Models(broker, final)
        session = LiveAudioSession(models, broker, source="microphone", direction="both",
                                   vad_mode=2, silence_ms=500, speech_output=False, **options)
        return session, models, broker

    async def run_phrase(self, session, streaming=Recognition("", "")):
        await session._translate_and_speak("id", streaming, 3, speech(), None, time.perf_counter())
        if session.preview_tasks:
            await asyncio.gather(*session.preview_tasks)

    async def test_preview_reused_for_matching_final(self):
        session, models, broker = self.session(Recognition("Hello.", "en"))
        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("Hello.", "en")
        with patch("app.live_audio.short_recognizer", short):
            await self.run_phrase(session)
        preview = next(e for e in broker.events if e.get("preview"))
        final = broker.events[-1]
        self.assertEqual(final["type"], "transcript")
        self.assertGreater(final["revision"], preview["revision"])
        self.assertEqual(models.translations, [("Hello.", "en", "zh")])
        self.assertFalse(models.syntheses)

    async def test_only_confirmed_translation_is_synthesized(self):
        session, models, broker = self.session(Recognition("Good morning.", "en"))
        session.speech_output = True
        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("Hello.", "en")
        with patch("app.live_audio.short_recognizer", short):
            await self.run_phrase(session)
        self.assertTrue(any(e.get("preview") for e in broker.events))
        self.assertEqual(models.translations, [("Hello.", "en", "zh"),
                                               ("Good morning.", "en", "zh")])
        self.assertEqual(models.syntheses, ["translated Good morning."])
        self.assertEqual(broker.events[-1]["source"], "Good morning.")

    async def test_traditional_final_reuses_simplified_preview_translation(self):
        session, models, broker = self.session(Recognition("謝謝。", "zh"))
        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("谢谢。", "zh")
        with patch("app.live_audio.short_recognizer", short):
            await self.run_phrase(session)
        self.assertTrue(any(e.get("preview") for e in broker.events))
        self.assertEqual(models.translations, [("谢谢。", "zh", "en")])
        self.assertEqual(broker.events[-1]["source"], "谢谢。")

    async def test_empty_final_discards_preview(self):
        session, _, broker = self.session(Recognition("", ""))
        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("Hello.", "en")
        with patch("app.live_audio.short_recognizer", short):
            await self.run_phrase(session)
        self.assertEqual(broker.events[-1]["type"], "transcript_discard")
        self.assertGreater(broker.events[-1]["revision"], broker.events[0]["revision"])

    async def test_whisper_wins_without_waiting_for_preview(self):
        session, models, broker = self.session(Recognition("Final.", "en"))
        release = threading.Event()
        models.recognize_live = lambda *args, **kwargs: models.final
        short = Mock()
        short.available.return_value = True
        short.recognize.side_effect = lambda samples: (release.wait(timeout=2), Recognition("Guess.", "en"))[1]
        with patch("app.live_audio.short_recognizer", short):
            try:
                await asyncio.wait_for(
                    session._translate_and_speak("id", Recognition("", ""), 0, speech(),
                                                None, time.perf_counter()), timeout=1
                )
                self.assertFalse(any(e.get("preview") for e in broker.events))
                self.assertEqual(broker.events[-1]["source"], "Final.")
            finally:
                release.set()
                await session.close()

    async def test_private_short_translation_reused_only_for_matching_final(self):
        for final, expected in [("Thank you.", ["Thank you."]),
                                ("Good morning.", ["Thank you.", "Good morning."])]:
            with self.subTest(final=final):
                session, models, broker = self.session(Recognition(final, "en"))
                session.speech_output = True
                translated = asyncio.Event()
                process = session.pipeline.process_recognition

                async def mark_translated(*args, **kwargs):
                    result = await process(*args, **kwargs)
                    translated.set()
                    return result

                async def refine(*args, **kwargs):
                    await translated.wait()
                    return models.final

                short = Mock()
                short.available.return_value = True
                short.recognize.return_value = Recognition("Thank you.", "en")
                with (patch("app.live_audio.short_recognizer", short),
                      patch.object(session.pipeline, "process_recognition", mark_translated),
                      patch.object(session, "_refine_segment", refine)):
                    await session._translate_and_speak(
                        "id", Recognition("Hello.", "en"), 0, speech(0.32), None,
                        time.perf_counter(),
                    )
                self.assertFalse(any(e.get("preview") for e in broker.events))
                self.assertEqual([t[0] for t in models.translations], expected)
                self.assertEqual(models.syntheses, ["translated " + final])
                self.assertEqual(broker.events[-1]["source"], final)
                if final != "Thank you.":
                    self.assertFalse(any(e.get("source") == "Thank you." for e in broker.events))

    async def test_pending_private_translation_does_not_delay_final(self):
        session, models, broker = self.session(Recognition("Good morning.", "en"))
        started, release = asyncio.Event(), asyncio.Event()
        process = session.pipeline.process_recognition

        async def delay_guess(recognition, *args, **kwargs):
            if recognition.text == "Thank you.":
                started.set()
                await release.wait()
            return await process(recognition, *args, **kwargs)

        async def refine(*args, **kwargs):
            await started.wait()
            return models.final

        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("Thank you.", "en")
        with (patch("app.live_audio.short_recognizer", short),
              patch.object(session.pipeline, "process_recognition", delay_guess),
              patch.object(session, "_refine_segment", refine)):
            try:
                await asyncio.wait_for(session._translate_and_speak(
                    "id", Recognition("Hello.", "en"), 0, speech(0.32), None,
                    time.perf_counter(),
                ), timeout=1)
                self.assertEqual(broker.events[-1]["source"], "Good morning.")
                self.assertFalse(any(e.get("preview") for e in broker.events))
            finally:
                release.set()
                if session.preview_tasks:
                    await asyncio.gather(*session.preview_tasks)

    async def test_matching_inflight_private_translation_is_reused(self):
        session, models, broker = self.session(Recognition("谢谢。", "zh"))
        started, release = asyncio.Event(), asyncio.Event()
        process = session.pipeline.process_recognition

        async def delay_guess(recognition, *args, **kwargs):
            started.set()
            await release.wait()
            return await process(recognition, *args, **kwargs)

        async def refine(*args, **kwargs):
            await started.wait()
            asyncio.get_running_loop().call_later(0.01, release.set)
            return models.final

        short = Mock()
        short.available.return_value = True
        short.recognize.return_value = Recognition("谢谢。", "zh")
        with (patch("app.live_audio.short_recognizer", short),
              patch.object(session.pipeline, "process_recognition", delay_guess),
              patch.object(session, "_refine_segment", refine)):
            await asyncio.wait_for(session._translate_and_speak(
                "id", Recognition("你好。", "zh"), 0, speech(0.32), None,
                time.perf_counter(),
            ), timeout=1)
        self.assertFalse(any(e.get("preview") for e in broker.events))
        self.assertEqual(models.translations, [("谢谢。", "zh", "en")])
        self.assertEqual(broker.events[-1]["source"], "谢谢。")

    def test_language_and_duration_gates(self):
        self.assertAlmostEqual(_voiced_seconds(speech()), 0.7, places=2)
        self.assertEqual(_voiced_seconds(np.zeros(16000, np.float32)), 0)
        self.assertTrue(_valid_short_preview(Recognition("谢谢。", "zh"), "both"))
        self.assertFalse(_valid_short_preview(Recognition("谢谢。", "en"), "both"))
        self.assertFalse(_valid_short_preview(Recognition("Hello.", "en"), "en"))
        self.assertFalse(_valid_short_preview(Recognition("Hello.", "en"), "ru-en"))

    def test_missing_model_is_optional(self):
        from pathlib import Path
        short = ShortRecognizer(Path("/nonexistent-sensevoice-test-model"))
        self.assertFalse(short.available())
        self.assertFalse(short.warmup())
        self.assertIsNone(short.recognize(speech()))
        short.reset()
