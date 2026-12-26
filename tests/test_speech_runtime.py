import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from voice_translation.types import AudioBuffer

from app.events import EventBroker
from app.live_audio import LiveAudioSession
from voice_translation.providers.local_cpu import LocalCPUConfig, LocalCPUModels
from voice_translation.types import Recognition


class StreamingTests(unittest.TestCase):
    def test_sherpa_partial_string_and_final_object(self):
        models = LocalCPUModels(LocalCPUConfig())
        stream = Mock()
        recognizer = Mock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False
        recognizer.get_result.return_value = "hello"
        recognizer.get_result_all.return_value = SimpleNamespace(text="hello world")
        models._get_online_recognizer = Mock(return_value=recognizer)
        partial = models.recognize_stream("speaker", np.zeros(320, np.float32), started=True)
        final = models.recognize_stream("speaker", np.zeros(320, np.float32), ended=True)
        self.assertEqual(partial.text, "hello")
        self.assertEqual(final.text, "hello world")
        self.assertNotIn("speaker", models._online_streams)
        stream.input_finished.assert_called_once()

    def test_warmup_only_loads_requested_direction(self):
        models = LocalCPUModels(LocalCPUConfig())
        models._get_whisper = Mock()
        models._get_online_recognizer = Mock()
        models._get_russian_online_recognizer = Mock()
        models._get_translator = Mock()
        models._get_tts = Mock()
        models.can_synthesize = Mock(return_value=True)
        models.warmup("en-ru")
        self.assertEqual(models._get_translator.call_args_list, [call("en-ru")])
        self.assertEqual(models._get_tts.call_args_list, [call("ru")])
        models._get_russian_online_recognizer.assert_not_called()

    def test_download_stt_reuses_cached_model_without_network(self):
        models = LocalCPUModels(LocalCPUConfig())
        with patch("faster_whisper.utils.download_model", return_value="/cached") as download:
            self.assertEqual(models.download_stt(), "/cached")
        download.assert_called_once_with("small", local_files_only=True)

    def test_auto_language_uses_glossary_hotwords(self):
        models = LocalCPUModels(LocalCPUConfig())
        models.set_glossary([
            {"source_language": "en", "target_language": "zh",
             "source_term": "Voice Bridge", "target_term": "语音桥"},
            {"source_language": "zh", "target_language": "en",
             "source_term": "语音桥", "target_term": "Voice Bridge"},
        ])
        self.assertEqual(models._whisper_hotwords(None), "Voice Bridge, 语音桥")
        self.assertEqual(models._whisper_hotwords("en"), "Voice Bridge")


class LiveTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self, models):
        broker = EventBroker()
        queue = broker.subscribe()
        session = LiveAudioSession(
            models, broker, source="microphone", direction="both",
            vad_mode=2, silence_ms=500,
        )
        return session, queue

    async def test_tts_failure_keeps_final_caption(self):
        def fail_synthesis(*args):
            raise RuntimeError("voice unavailable")

        models = SimpleNamespace(
            translate=lambda *args: "你好",
            synthesize=fail_synthesis,
        )
        session, queue = self.make_session(models)
        await session._translate_and_speak(
            "id", Recognition("hello", "en"), 1, None, None, 0,
        )
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertEqual([event["type"] for event in events][-2:], ["transcript", "warning"])
        self.assertEqual(events[-2]["translated"], "你好")

    async def test_final_caption_is_sent_before_its_voice(self):
        seen = []
        models = SimpleNamespace(translate=lambda *args: "你好")
        session, queue = self.make_session(models)

        def synthesize(*args):
            seen.extend(event["type"] for event in list(queue._queue))
            return AudioBuffer(np.zeros(160, np.float32), 16_000)

        models.synthesize = synthesize
        await session._translate_and_speak("id", Recognition("hello", "en"), 1, None, None, 0)
        self.assertIn("transcript", seen)
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertEqual(events[-1]["type"], "transcript_audio")
        self.assertIn("audio_wav_base64", events[-1])

    async def test_absent_optional_models_are_skipped(self):
        models = SimpleNamespace(
            can_refine=lambda: False,
            can_synthesize=lambda language: False,
            recognize=Mock(side_effect=AssertionError("Whisper should not run")),
            synthesize=Mock(side_effect=AssertionError("TTS should not run")),
            translate=lambda *args: "你好",
        )
        session, queue = self.make_session(models)
        await session._translate_and_speak(
            "id", Recognition("hello", "en"), 1, np.zeros(1600, np.float32), None, 0,
        )
        models.recognize.assert_not_called()
        models.synthesize.assert_not_called()
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertEqual(events[-1]["type"], "transcript")
        self.assertFalse(any(event["type"] == "warning" for event in events))

    async def test_empty_streaming_result_uses_whisper_at_end(self):
        models = SimpleNamespace(
            recognize_stream=lambda *args, **kwargs: Recognition("", "en"),
            recognize=lambda *args, **kwargs: Recognition("hello", "en"),
            translate=lambda *args: "你好",
            synthesize=lambda *args: (_ for _ in ()).throw(RuntimeError("no voice")),
        )
        session, queue = self.make_session(models)
        segment = np.zeros(1600, np.float32)
        update = SimpleNamespace(samples=segment, started=True, ended=True, segment=segment)
        session.segmenter = SimpleNamespace(push_streaming=lambda packet: [update])
        await session.push(b"")
        await self._wait_for_tasks(session)
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertTrue(any(event.get("translated") == "你好" for event in events
                            if event["type"] == "transcript"))

    @staticmethod
    async def _wait_for_tasks(session):
        import asyncio

        await asyncio.gather(*session.final_tasks)


if __name__ == "__main__":
    unittest.main()
