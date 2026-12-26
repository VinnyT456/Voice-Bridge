import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from voice_translation.providers import LocalCPUConfig, LocalCPUModels
from voice_translation.types import AudioChunk, Speaker


class LocalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.models = LocalCPUModels(LocalCPUConfig())

    def test_beam_changes_keep_weights_and_clear_only_translation_results(self):
        whisper, online, translator, tts = object(), object(), object(), object()
        self.models._whisper = whisper
        self.models._online_recognizer = online
        self.models._translators["en-zh"] = translator
        self.models._tts = tts
        self.models._translation_cache[(0, "en", "zh", "hello")] = "你好"
        self.models.set_runtime_settings(
            cpu_threads=4, whisper_beam_size=3, translation_beam_size=2
        )
        self.assertTrue(self.models._translation_cache)
        self.models.set_runtime_settings(
            cpu_threads=4, whisper_beam_size=3, translation_beam_size=1
        )
        self.assertFalse(self.models._translation_cache)
        self.assertIs(self.models._whisper, whisper)
        self.assertIs(self.models._online_recognizer, online)
        self.assertIs(self.models._translators["en-zh"], translator)
        self.assertIs(self.models._tts, tts)

    def test_russian_voice_never_runs_in_coreml(self):
        # CoreML crashes the whole process when the Piper voice reads a full sentence.
        self.models._requested_tts_provider = lambda: "coreml"
        self.models._tts_paths_exist = self.models._russian_tts_paths_exist = lambda: True
        self.models._build_tts = Mock(return_value=object())
        self.models._get_tts("ru")
        self.models._get_tts("en")
        self.assertEqual([call.args for call in self.models._build_tts.call_args_list],
                         [("cpu", "ru"), ("coreml", "en")])

    def test_russian_recognition_never_runs_in_coreml(self):
        self.models._russian_streaming_stt_model_available = lambda: True
        self.models._device = lambda: "mps"
        with patch("sherpa_onnx.OnlineRecognizer.from_t_one_ctc") as create:
            self.models._get_russian_online_recognizer()
        self.assertEqual(create.call_args.kwargs["provider"], "cpu")

    def test_slow_apple_search_widths_are_replaced(self):
        for device, widths in (("mps", [1, 4, 4, 4]), ("cpu", [1, 2, 3, 4])):
            self.models._resolved_device = device
            used = []
            for width in range(1, 5):
                self.models.config = LocalCPUConfig(translation_beam_size=width)
                used.append(self.models._search_width("translation_beam_size"))
            self.assertEqual(used, widths)

    def test_thread_change_discards_loaded_weights(self):
        self.models._whisper = object()
        self.models.set_runtime_settings(
            cpu_threads=6, whisper_beam_size=2, translation_beam_size=2
        )
        self.assertIsNone(self.models._whisper)

    def test_bilingual_refinement_detects_language_independently(self):
        whisper = Mock()
        whisper.transcribe.return_value = (
            iter([SimpleNamespace(text="你好", avg_logprob=-0.2)]),
            SimpleNamespace(language="zh"),
        )
        self.models._whisper = whisper
        chunk = AudioChunk(np.ones(1600, np.float32), 16000, Speaker("a", "A"))
        result = self.models.recognize(chunk)
        self.assertEqual((result.text, result.language), ("你好", "zh"))
        options = whisper.transcribe.call_args.kwargs
        self.assertIsNone(options["language"])

    def test_confirmed_one_way_hint_is_passed_to_whisper(self):
        whisper = Mock()
        whisper.transcribe.return_value = (iter([]), SimpleNamespace(language="zh"))
        self.models._whisper = whisper
        chunk = AudioChunk(np.ones(1600, np.float32), 16000, Speaker("a", "A"))
        self.models.recognize(chunk, language_hint="zh")
        self.assertEqual(whisper.transcribe.call_args.kwargs["language"], "zh")

    def test_empty_audio_does_not_load_whisper(self):
        self.models._get_whisper = Mock(side_effect=AssertionError("unexpected load"))
        chunk = AudioChunk(np.array([], np.float32), 16000, Speaker("a", "A"))
        self.assertEqual(self.models.recognize(chunk).text, "")

    def test_warmup_can_skip_optional_models(self):
        self.models._get_whisper = Mock()
        self.models._get_online_recognizer = Mock()
        self.models._get_translator = Mock()
        self.models._get_tts = Mock()
        self.models.warmup("both", whisper_refinement=False, speech_output=False)
        self.models._get_whisper.assert_not_called()
        self.models._get_tts.assert_not_called()
        self.assertEqual(self.models._get_translator.call_count, 2)
