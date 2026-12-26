import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation.types import AudioBuffer, Recognition


class VirtualMicrophoneVoiceTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self, synthesize):
        models = SimpleNamespace(translate=lambda text, *args: text + "!", synthesize=synthesize)
        broker = EventBroker()
        self.queue = broker.subscribe()
        session = LiveAudioSession(
            models, broker, source="microphone", direction="both", vad_mode=2, silence_ms=500,
        )
        session.mic_output_device = 3
        session._next_utterance_sequence = 2
        return session

    async def speak(self, session, sequence, text):
        await session._translate_and_speak(text, Recognition(text, "en"), 1, None, sequence, 0)

    def events(self):
        found = []
        while not self.queue.empty():
            found.append(self.queue.get_nowait())
        return found

    async def run_pair(self, synthesize, before_second=None, first_delay=0.0):
        session = self.make_session(synthesize)
        played = []

        def play(audio, device):
            played.append(int(audio.samples[0]))

        async def first():
            await asyncio.sleep(first_delay)
            await self.speak(session, 0, "one")

        with patch("app.live_audio.play_to_virtual_microphone", play):
            if before_second:
                before_second(session)
            await asyncio.wait_for(asyncio.gather(first(), self.speak(session, 1, "two")), 5)
        return played

    @staticmethod
    def voice(text, language):
        return AudioBuffer(np.full(4, 1 if text.startswith("one") else 2, np.float32), 16_000)

    async def test_phrases_play_in_spoken_order(self):
        played = await self.run_pair(self.voice, first_delay=0.1)
        self.assertEqual(played, [1, 2])
        audio = [event for event in self.events() if event["type"] == "transcript_audio"]
        self.assertEqual([event["mic_replaced"] for event in audio], [True, True])

    async def test_failed_voice_does_not_silence_later_phrases(self):
        def synthesize(text, language):
            if text.startswith("one"):
                raise RuntimeError("no voice")
            return self.voice(text, language)

        self.assertEqual(await self.run_pair(synthesize), [2])

    async def test_stop_speaking_does_not_silence_later_phrases(self):
        def stop_first(session):
            session._skip_output_before = 1

        self.assertEqual(await self.run_pair(self.voice, before_second=stop_first), [2])
