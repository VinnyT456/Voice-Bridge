from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app import config
from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation import Recognition

SAMPLES = np.ones(48_000, dtype=np.float32) * 0.1
WHISPER = Recognition("From Whisper instead.", "en")


def refine(direction: str, streamed: Recognition, heard: str, *, hotwords=None, error=None):
    models = SimpleNamespace(
        can_recognize_quickly=lambda: True,
        recognize_quickly=Mock(return_value=Recognition(heard, "?"), side_effect=error),
        recognize=Mock(return_value=WHISPER), _whisper_hotwords=lambda language: hotwords,
    )
    session = LiveAudioSession(models, EventBroker(), source="microphone", direction=direction,
                               vad_mode=2, silence_ms=500)
    return session._refine_segment(SAMPLES, None, verification_checked=True, streamed=streamed), models


class QuickRecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def test_english_and_russian_skip_whisper(self) -> None:
        for direction, language, streamed, heard in (
            ("both", "en", "see you tomorow then", "See you tomorrow, then."),
            ("en-ru", "en", "see you tomorow then", "See you tomorrow, then."),
            ("ru-en", "ru", "погода сегодня холодна", "Погода сегодня холодная."),
        ):
            with self.subTest(direction=direction):
                work, models = refine(direction, Recognition(streamed, language), heard)
                self.assertEqual((await work).text, heard)
                models.recognize.assert_not_called()

    async def test_whisper_decides_when_the_result_cannot_be_trusted(self) -> None:
        english = Recognition("see you tomorrow", "en")
        cases = {
            "one word heard live": ("both", Recognition("hello", "en"), "Hello there.", {}),
            "nothing heard live": ("both", Recognition("", "en"), "Hello there.", {}),
            "nothing in common": ("both", english, "Completely different sentence.", {}),
            "wrong script": ("both", english, "До завтра, увидимся.", {}),
            "empty result": ("both", english, "", {}),
            "glossary terms": ("both", english, "See you tomorrow.", {"hotwords": "Voice Bridge"}),
            "error": ("both", english, "", {"error": RuntimeError("bad")}),
            "source not translated": ("en", english, "See you tomorrow.", {}),
        }
        for name, (direction, streamed, heard, options) in cases.items():
            with self.subTest(name), patch("app.live_audio.logger.exception"):
                work, models = refine(direction, streamed, heard, **options)
                self.assertEqual(await work, WHISPER)
                models.recognize.assert_called_once()


class ShortPhraseTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_agreeing_recognizers_skip_whisper(self) -> None:
        cases = {
            "English agrees": (Recognition("Not yet.", "en"), "not yet", True, None),
            "Chinese agrees": (Recognition("可以。", "zh"), "可以", True, None),
            "English differs": (Recognition("Part it.", "en"), "Cut it.", False, None),
            "Chinese differs": (Recognition("确定。", "zh"), "谢谢", False, None),
            "nothing heard": (None, "", False, None),
            "glossary terms": (Recognition("可以。", "zh"), "可以", False, {"hotwords": "可以"}),
        }
        for name, (first, second, accepted, hotwords) in cases.items():
            with self.subTest(name), patch("app.live_audio.short_recognizer") as short:
                short.available.return_value = True
                short.recognize.return_value = first
                other = Recognition(second, first.language if first else "en")
                models = SimpleNamespace(
                    can_recognize_quickly=lambda: True, recognize_quickly=Mock(return_value=other),
                    recognize_stream=Mock(return_value=other), recognize=Mock(return_value=WHISPER),
                    _whisper_hotwords=lambda language: hotwords,
                )
                session = LiveAudioSession(models, EventBroker(), source="microphone",
                                           direction="both", vad_mode=2, silence_ms=500)
                result = await session._refine_segment(
                    SAMPLES[:16_000], None, verification_checked=True, streamed=Recognition("", "en"))
                self.assertEqual(result, first if accepted else WHISPER)
                self.assertEqual(models.recognize.called, not accepted)


class StreamingModelFolderTests(unittest.TestCase):
    def test_replaced_model_folder_maps_to_the_new_model(self) -> None:
        old = f"models/asr/{config.SUPERSEDED_STREAMING_STT}"
        for value, expected in ((old, config.ROOT_DIR / config.STREAMING_STT_DIR),
                                ("/custom/live-model", config.Path("/custom/live-model"))):
            with patch.dict(os.environ, {"STREAMING_STT_MODEL_DIR": value}):
                self.assertEqual(config._streaming_stt_dir(), expected)


if __name__ == "__main__":
    unittest.main()
