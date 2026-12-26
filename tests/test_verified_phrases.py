import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation.audio import FRAME_BYTES, FRAME_SAMPLES
from voice_translation import Recognition


def frame(value):
    wave = (value * np.sin(2 * np.pi * 1000 * np.arange(FRAME_SAMPLES) / 48000)).astype("<i2")
    return np.repeat(wave[:, None], 2, axis=1).tobytes()


class FrameVad:
    def is_speech(self, data, rate):
        return bool(np.any(np.frombuffer(data, dtype=np.int16)))


class VerifiedPhraseTests(unittest.IsolatedAsyncioTestCase):
    def session(self, direction="both", refinement=True):
        models = SimpleNamespace(
            recognize_stream=Mock(return_value=Recognition("Hello.", "en")),
            recognize=Mock(return_value=Recognition("Good morning.", "en")),
            translate=Mock(side_effect=lambda text, source, target: f"{target}:{text}"),
            reset_streams=Mock(),
        )
        broker = EventBroker()
        queue = broker.subscribe()
        session = LiveAudioSession(models, broker, source="microphone", direction=direction,
                                   vad_mode=2, silence_ms=500, speech_output=False,
                                   whisper_refinement=refinement)
        return session, models, queue

    async def test_verified_wins_over_streaming_whisper_and_preview(self):
        session, models, queue = self.session()
        samples = np.ones(16000, dtype=np.float32) * 0.05
        with (patch("app.live_audio.verify_phrase", return_value=Recognition("谢谢。", "zh")),
              patch("app.live_audio.short_recognizer") as preview):
            preview.available.return_value = True
            await session._translate_and_speak(
                "id", Recognition("Hello.", "en"), 0, samples, None, time.perf_counter()
            )
        events = [queue.get_nowait() for _ in range(queue.qsize())]
        self.assertEqual(events[-1]["source"], "谢谢。")
        self.assertEqual(events[-1]["translated"], "en:谢谢。")
        models.recognize.assert_not_called()
        preview.recognize.assert_not_called()
        models.translate.assert_called_once_with("谢谢。", "zh", "en")

    async def test_misses_and_ineligible_directions_use_whisper(self):
        samples = np.ones(16000, dtype=np.float32) * 0.05
        for direction, enabled, result in [("both", True, None),
                                           ("en", True, Recognition("Yes.", "en")),
                                           ("both", False, Recognition("Yes.", "en")),
                                           ("ru-en", True, Recognition("Yes.", "en"))]:
            with self.subTest(direction=direction, enabled=enabled):
                session, models, _ = self.session(direction, enabled)
                with (patch("app.live_audio.verify_phrase", return_value=result) as verifier,
                      patch("app.live_audio.short_recognizer.available", return_value=False)):
                    await session._translate_and_speak(
                        "id", Recognition("Hello.", "en"), 0, samples, None, time.perf_counter()
                    )
                self.assertEqual(models.recognize.call_count, int(enabled))
                if not enabled or direction == "ru-en":
                    verifier.assert_not_called()

    async def test_error_and_long_audio_fall_back(self):
        for size in (16000, 32001):
            session, models, _ = self.session()
            with (patch("app.live_audio.verify_phrase", side_effect=RuntimeError("bad")) as verifier,
                  patch("app.live_audio.short_recognizer.available", return_value=False)):
                await session._translate_and_speak(
                    "id", Recognition("Hello.", "en"), 0,
                    np.ones(size, dtype=np.float32), None, time.perf_counter()
                )
            models.recognize.assert_called_once()
            self.assertEqual(verifier.call_count, int(size <= 32000))

    async def test_private_translation_reused_only_for_exact_endpoint(self):
        for resumed in (False, True):
            with self.subTest(resumed=resumed):
                session, models, queue = self.session()
                session.segmenter._vad = FrameVad()

                def verify(samples):
                    return Recognition("Thank you.", "en") if np.max(samples) < 0.05 else None

                with (patch("app.live_audio.verify_phrase", side_effect=verify),
                      patch("app.live_audio.short_recognizer.available", return_value=False)):
                    await session.push(frame(1000) * 8 + bytes(FRAME_BYTES) * 8)
                    await session._speculative_task
                    self.assertEqual(models.translate.call_count, 1)
                    early = [queue.get_nowait() for _ in range(queue.qsize())]
                    self.assertFalse(any(e.get("translated") for e in early))
                    if resumed:
                        await session.push(frame(2000) * 5)
                    await session.push(bytes(FRAME_BYTES) * 25)
                    await session.close()
                events = [queue.get_nowait() for _ in range(queue.qsize())]
                final = [e for e in events if e["type"] == "transcript"][-1]
                self.assertEqual(final["source"], "Good morning." if resumed else "Thank you.")
                self.assertEqual(models.translate.call_count, 2 if resumed else 1)
                self.assertEqual(models.recognize.call_count, int(resumed))
                if resumed:
                    self.assertFalse(any(e.get("source") == "Thank you." for e in events))

    async def test_changed_hint_does_not_reuse_speculative_translation(self):
        session, models, queue = self.session("zh")
        session.segmenter._vad = FrameVad()
        models.recognize_stream.side_effect = [
            Recognition("Hello there.", "en"), Recognition("你好世界", "zh")
        ]
        with (patch("app.live_audio.verify_phrase", return_value=Recognition("Thank you.", "en")),
              patch("app.live_audio.short_recognizer.available", return_value=False)):
            await session.push(frame(1000) * 8 + bytes(FRAME_BYTES) * 8)
            await session._speculative_task
            await session.push(bytes(FRAME_BYTES) * 25)
            await session.close()
        events = [queue.get_nowait() for _ in range(queue.qsize())]
        self.assertEqual([e for e in events if e["type"] == "transcript"][-1]["source"], "Thank you.")
        self.assertEqual(models.translate.call_count, 2)
        models.recognize.assert_not_called()

    async def test_refine_segment_checks_verifier_before_whisper(self):
        session, models, _ = self.session()
        with patch("app.live_audio.verify_phrase", return_value=Recognition("Yes.", "en")):
            result = await session._refine_segment(np.ones(8000, np.float32), None)
        self.assertEqual(result.text, "Yes.")
        models.recognize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
