import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from app.events import EventBroker
from app.audio_runtime import AudioRuntime
from app.live_audio import LiveAudioSession
from app.model_setup import ModelSetup
from voice_translation.metrics import PipelineMetrics
from voice_translation.types import AudioBuffer, Recognition


class LiveTuningTests(unittest.IsolatedAsyncioTestCase):
    def session(self, models, **options):
        broker = EventBroker()
        queue = broker.subscribe()
        return LiveAudioSession(models, broker, source="microphone", direction="both",
                                vad_mode=2, silence_ms=500, **options), queue

    async def test_refines_once_then_translates_once_before_voice(self):
        events = []
        models = SimpleNamespace(
            metrics=PipelineMetrics(),
            recognize=Mock(return_value=Recognition("Hello world", "en")),
            translate=Mock(return_value="你好世界"),
            synthesize=Mock(return_value=AudioBuffer(np.zeros(10, np.float32), 16000)),
        )
        session, queue = self.session(models)
        def synthesize(*args):
            events.append(queue.get_nowait())
            events.append(queue.get_nowait())
            return AudioBuffer(np.zeros(10, np.float32), 16000)
        models.synthesize.side_effect = synthesize
        await session._translate_and_speak("id", Recognition("Hello", "en"), 1,
                                           np.zeros(1600, np.float32), None, time.perf_counter())
        models.recognize.assert_called_once()
        models.translate.assert_called_once_with("Hello world", "en", "zh")
        self.assertEqual(events[-1]["translated"], "你好世界")
        self.assertEqual(queue.get_nowait()["type"], "transcript")
        self.assertEqual(models.metrics.snapshot()["stages"]["caption"]["samples"], 1)

    async def test_disabled_features_do_no_work(self):
        models = SimpleNamespace(recognize=Mock(), synthesize=Mock(),
                                 translate=Mock(return_value="你好"))
        session, queue = self.session(models, whisper_refinement=False, speech_output=False)
        await session._translate_and_speak("id", Recognition("hello", "en"), 1,
                                           np.zeros(1600, np.float32), None, time.perf_counter())
        models.recognize.assert_not_called()
        models.synthesize.assert_not_called()
        models.translate.assert_called_once_with("hello", "en", "zh")
        self.assertEqual(queue.get_nowait()["translated"], "你好")
        self.assertEqual(queue.get_nowait()["type"], "transcript")

    async def test_backlog_skips_the_oldest_waiting_phrase(self):
        models = SimpleNamespace(metrics=PipelineMetrics())
        session, queue = self.session(models)
        processed = []

        async def translate(transcript_id, *args):
            processed.append(transcript_id)

        session._translate_and_speak = translate
        turns = [session._admit() for _ in range(6)]
        await asyncio.gather(*(
            session._process_when_free(turn, str(i), Recognition("hi", "en"), 1, None, None)
            for i, turn in enumerate(turns)
        ))
        self.assertEqual(processed, ["0", "1", "3", "4", "5"])
        self.assertEqual(queue.get_nowait()["transcript_id"], "2")
        self.assertEqual(models.metrics.snapshot()["counters"]["dropped_phrases"], 1)

    async def test_slow_virtual_mic_does_not_hold_back_captions(self):
        models = SimpleNamespace(
            metrics=PipelineMetrics(),
            translate=Mock(return_value="你好"),
            synthesize=Mock(return_value=AudioBuffer(np.zeros(10, np.float32), 16000)),
        )
        session, queue = self.session(models, whisper_refinement=False)
        session.mic_output_device = 1
        finish_playback = threading.Event()
        with patch("app.live_audio.play_to_virtual_microphone",
                   side_effect=lambda *args: finish_playback.wait(5)):
            tasks = []
            for index in range(5):
                session._next_utterance_sequence = index + 1
                tasks.append(asyncio.create_task(session._process_when_free(
                    session._admit(), str(index), Recognition("hello there", "en"), 1,
                    None, index, time.perf_counter(),
                )))
            captions = set()
            async with asyncio.timeout(3):
                while len(captions) < 5:
                    event = await queue.get()
                    if event.get("translated"):
                        captions.add(event["transcript_id"])
            finish_playback.set()
            await asyncio.gather(*tasks)

    async def test_stop_speaking_skips_queued_speech_only(self):
        session, _ = self.session(SimpleNamespace())
        session.mic_output_device = 1
        audio = AudioBuffer(np.zeros(10, np.float32), 16000)
        session._next_utterance_sequence = 1
        session.stop_speaking()
        with patch("app.live_audio.play_to_virtual_microphone") as play:
            self.assertEqual(await session._play_in_order(0, audio), "skipped")
            play.assert_not_called()
            session._next_utterance_sequence = 2
            self.assertIsNone(await session._play_in_order(1, audio))
            play.assert_called_once()

    async def test_refinement_failure_uses_streaming(self):
        models = SimpleNamespace(recognize=Mock(side_effect=RuntimeError("failed")),
                                 translate=Mock(return_value="你好"))
        session, _ = self.session(models, speech_output=False)
        await session._translate_and_speak("id", Recognition("hello", "en"), 1,
                                           np.zeros(1600, np.float32), None, time.perf_counter())
        models.translate.assert_called_once_with("hello", "en", "zh")

    async def test_direction_hint_and_bilingual_detection(self):
        models = SimpleNamespace(recognize=Mock(return_value=Recognition("hello", "en")),
                                 translate=Mock(return_value="你好"))
        session, _ = self.session(models, speech_output=False)
        cases = (
            ("both", Recognition("hello world", "en"), None),
            ("zh", Recognition("hello world", "en"), "en"),
            ("en", Recognition("你能听见我吗", "zh"), "zh"),
            ("zh", Recognition("hello", "en"), None),
            ("en", Recognition("谢谢", "zh"), None),
            ("en", Recognition("hello world", "zh"), None),
            ("zh", Recognition("123 456", "en"), None),
        )
        for direction, recognition, expected in cases:
            session.direction = direction
            await session._translate_and_speak("id", recognition, 1,
                                               np.zeros(1600, np.float32), None, time.perf_counter())
            self.assertEqual(models.recognize.call_args.kwargs["language_hint"], expected)

    def test_refinement_language_selection(self):
        session, _ = self.session(SimpleNamespace())
        streaming = Recognition("你好", "zh")
        self.assertEqual(session._select_recognition(streaming, Recognition("Hello", "en")).text,
                         "Hello")
        self.assertIs(session._select_recognition(streaming, Recognition("Bonjour", "fr")), streaming)
        self.assertIs(session._select_recognition(streaming, Recognition("", "zh")), streaming)
        session.direction = "en-ru"
        self.assertIs(session._select_recognition(streaming, Recognition("Привет", "ru")), streaming)

    async def test_no_final_task_when_no_text_or_refinement(self):
        models = SimpleNamespace(recognize_stream=Mock(return_value=Recognition("", "en")),
                                 recognize=Mock(), translate=Mock(), reset_streams=Mock())
        session, _ = self.session(models, whisper_refinement=False)
        segment = np.zeros(1600, np.float32)
        update = SimpleNamespace(samples=segment, started=True, ended=True, segment=segment)
        session.segmenter = SimpleNamespace(push_streaming=lambda packet: [update])
        await session.push(b"")
        self.assertFalse(session.final_tasks)
        models.recognize.assert_not_called()
        models.translate.assert_not_called()

    async def test_untranslatable_refinement_without_stream_keeps_source(self):
        models = SimpleNamespace(recognize=Mock(return_value=Recognition("Привет", "ru")),
                                 translate=Mock())
        broker = EventBroker()
        queue = broker.subscribe()
        session = LiveAudioSession(models, broker, source="microphone", direction="en-ru",
                                   vad_mode=2, silence_ms=500, speech_output=False)
        await session._translate_and_speak("id", Recognition("", "en"), 0,
                                           np.zeros(1600, np.float32), None, time.perf_counter())
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertEqual(events[-1]["source"], "Привет")
        self.assertEqual(events[-1]["translated"], "")
        models.translate.assert_not_called()

    async def test_setup_skips_optional_models_and_warmup(self):
        models = SimpleNamespace(status=lambda: {"streaming_stt": "ready",
                                                  "translation_en_zh": "ready",
                                                  "translation_zh_en": "ready"}, warmup=Mock())
        setup = ModelSetup(models, Mock(), whisper_refinement=False, speech_output=False)
        setup._prepare = Mock(side_effect=AssertionError("No download expected"))
        self.assertIn("both", setup.prepared_directions(models.status()))
        await setup.start("both")
        await setup._task
        setup._prepare.assert_not_called()
        models.warmup.assert_called_once_with("both", whisper_refinement=False, speech_output=False)


class AdvancedSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_updates_persist_without_rewarming_for_beam_changes(self):
        from app import api

        model_values = {"cpu_threads": 4, "whisper_beam_size": 2, "translation_beam_size": 2}
        models = SimpleNamespace(status=lambda: dict(model_values),
                                 set_runtime_settings=Mock(side_effect=lambda **kw: model_values.update(kw)))
        runtime = AudioRuntime(models, vad_mode=2, vad_silence_ms=500)
        setup = SimpleNamespace(status=lambda: {"state": "ready"}, invalidate_warmup=Mock(),
                                set_processing_options=Mock(), warmup_if_ready=AsyncMock())
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            api, models=models, runtime=runtime, model_setup=setup, ROOT_DIR=Path(directory),
            _service_status=Mock(return_value={}),
        ):
            await api.configure_advanced_settings(api.AdvancedSettingsRequest(translation_beam_size=3))
            setup.invalidate_warmup.assert_not_called()
            setup.warmup_if_ready.assert_not_awaited()
            await api.configure_advanced_settings(api.AdvancedSettingsRequest(speech_output=False))
            self.assertEqual(runtime.processing_options, (True, False))
            self.assertEqual(model_values["translation_beam_size"], 3)
            setup.set_processing_options.assert_called_once_with(whisper_refinement=True, speech_output=False)
            env = (Path(directory) / ".env").read_text()
            self.assertIn("TRANSLATION_BEAM_SIZE=3", env)
            self.assertIn("SPEECH_OUTPUT=false", env)
            self.assertNotIn("CPU_THREADS", env)


if __name__ == "__main__":
    unittest.main()
