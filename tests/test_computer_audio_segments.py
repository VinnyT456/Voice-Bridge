from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation import audio


def packets(*parts: tuple[float, int]) -> list[bytes]:
    """Build 20 ms packets from (amplitude, frame count) pairs."""
    tone = np.sin(np.arange(audio.FRAME_SAMPLES) * 0.05)
    return [np.repeat((tone * level).astype(np.int16), 2).tobytes()
            for level, count in parts for _ in range(count)]


class LoudnessVad:
    def is_speech(self, data: bytes, rate: int) -> bool:
        return int(np.abs(np.frombuffer(data, np.int16)).max()) > 1000


def segment_seconds(*parts: tuple[float, int], **options) -> list[float]:
    with patch.object(audio, "_create_vad", lambda *args: (LoudnessVad(), 10)):
        segmenter = audio.UtteranceSegmenter(silence_ms=300, speculative=True, **options)
    return [round(segment.size / 16000, 2)
            for packet in packets(*parts) for segment in segmenter.push(packet)]


class ComputerAudioSegmentTests(unittest.TestCase):
    def test_short_phrases_wait_for_a_longer_pause(self) -> None:
        speech = ((8000, 40), (0, 20), (8000, 40), (0, 40))
        self.assertEqual(len(segment_seconds(*speech)), 2)
        self.assertEqual(len(segment_seconds(*speech, continuous=True)), 1)

    def test_long_phrases_end_at_the_pause_that_ends_a_normal_one(self) -> None:
        self.assertEqual(segment_seconds((8000, 400), (0, 14), continuous=True), [])
        self.assertEqual(len(segment_seconds((8000, 400), (0, 15), continuous=True)), 1)

    def test_nonstop_speech_is_cut_at_a_quiet_moment_without_losing_audio(self) -> None:
        # The dip is still speech to the detector, so only the length limit can cut here.
        speech = ((8000, 550), (1500, 8), (8000, 200), (0, 40))
        first, second = segment_seconds(*speech, continuous=True)
        self.assertTrue(11.0 <= first <= 11.2, first)
        self.assertGreaterEqual(first + second, 758 * 0.02)
        self.assertEqual(segment_seconds(*speech)[0], 12.0)

    def test_silero_memory_resets_only_for_computer_audio(self) -> None:
        for reset in (False, True):
            vad = audio.SileroVad(2, reset_when_idle=reset)
            state = np.ones_like(vad._h)
            vad._h = state
            vad._session = SimpleNamespace(run=lambda *args: (np.zeros((1, 1)), state, state))
            silence = packets((0, 1))[0][::2]
            for _ in range(audio.SILERO_IDLE_RESET_WINDOWS * 2):
                vad.is_speech(silence, audio.VOICE_RATE)
                if not vad._h.any():
                    break
            self.assertEqual(not vad._h.any(), reset)


class CaptionOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_event_of_a_phrase_carries_its_start_time(self) -> None:
        broker = EventBroker()
        queue = broker.subscribe()
        session = LiveAudioSession(SimpleNamespace(), broker, source="system", direction="both",
                                   vad_mode=2, silence_ms=300)
        session._started_at["one"] = 12.5
        await session._publish({"type": "transcript_partial", "transcript_id": "one"})
        await session._publish({"type": "transcript", "transcript_id": "one"})
        self.assertEqual([queue.get_nowait()["started_at"] for _ in range(2)], [12.5, 12.5])


if __name__ == "__main__":
    unittest.main()
