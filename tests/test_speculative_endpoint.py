import asyncio
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation.audio import FRAME_BYTES, FRAME_SAMPLES, UtteranceSegmenter
from voice_translation.types import Recognition


def frame(value):
    return np.full((FRAME_SAMPLES, 2), value, dtype="<i2").tobytes()


class FrameVad:
    def is_speech(self, data, rate):
        return bool(np.any(np.frombuffer(data, dtype=np.int16)))


class EndpointTests(unittest.TestCase):
    def segmenter(self):
        segmenter = UtteranceSegmenter(silence_ms=500, speculative=True)
        segmenter._vad = FrameVad()
        segmenter._pre_roll = deque(maxlen=6)
        return segmenter

    def test_prediction_is_valid_when_only_silence_follows(self):
        updates = self.segmenter().push_streaming(frame(1000) * 8 + bytes(FRAME_BYTES) * 25)
        predictions = [u.speculative_segment for u in updates if u.speculative_segment is not None]
        final = next(u for u in updates if u.ended)
        self.assertEqual(len(predictions), 1)
        self.assertTrue(final.speculation_valid)
        self.assertLess(predictions[0].size, final.segment.size)

    def test_resumed_speech_voids_the_prediction(self):
        updates = self.segmenter().push_streaming(
            frame(1000) * 8 + bytes(FRAME_BYTES) * 8 + frame(2000) * 5
        )
        self.assertEqual(sum(u.speculative_segment is not None for u in updates), 1)
        self.assertFalse(any(u.ended for u in updates))
        segmenter = self.segmenter()
        segmenter.push_streaming(frame(1000) * 8 + bytes(FRAME_BYTES) * 8 + frame(2000))
        self.assertFalse(segmenter._speculated)

    def test_short_noise_blip_is_dropped(self):
        updates = self.segmenter().push_streaming(frame(1000) + bytes(FRAME_BYTES) * 25)
        self.assertIsNone(next(u for u in updates if u.ended).segment)

    def test_default_preserves_batching_without_prediction(self):
        segmenter = UtteranceSegmenter(silence_ms=500)
        segmenter._vad = FrameVad()
        updates = segmenter.push_streaming(frame(1000) * 8 + bytes(FRAME_BYTES) * 25)
        self.assertEqual(len(updates), 1)
        self.assertTrue(updates[0].ended)
        self.assertIsNone(updates[0].speculative_segment)


class SessionEndpointTests(unittest.IsolatedAsyncioTestCase):
    @patch("app.live_audio.short_recognizer.available", return_value=False)
    async def test_reuse_only_matching_final_audio(self, _available):
        for resumed in (False, True):
            models = SimpleNamespace(
                recognize_stream=Mock(return_value=Recognition("hello", "en")),
                recognize=Mock(return_value=Recognition("hello", "en")),
                translate=Mock(return_value="你好"),
                reset_streams=Mock(),
            )
            broker = EventBroker()
            queue = broker.subscribe()
            session = LiveAudioSession(models, broker, source="microphone", direction="both",
                                       vad_mode=2, silence_ms=500, speech_output=False)
            session.segmenter._vad = FrameVad()
            await session.push(frame(1000) * 8 + bytes(FRAME_BYTES) * 8)
            await session._speculative_task
            # The early translation stays private until the phrase really ends.
            self.assertEqual(models.translate.call_count, 1)
            early = [queue.get_nowait() for _ in range(queue.qsize())]
            self.assertFalse(any(e["type"] == "transcript" or e.get("translated") for e in early))
            if resumed:
                await session.push(frame(2000) * 5)
            await session.push(bytes(FRAME_BYTES) * 25)
            await session.close()
            self.assertEqual(models.recognize.call_count, 2 if resumed else 1)
            self.assertEqual(models.translate.call_count, 2 if resumed else 1)
            final = [queue.get_nowait() for _ in range(queue.qsize())][-1]
            self.assertEqual((final["type"], final["translated"]), ("transcript", "你好"))


if __name__ == "__main__":
    unittest.main()
