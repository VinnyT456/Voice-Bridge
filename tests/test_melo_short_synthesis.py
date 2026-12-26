import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from voice_translation.providers import LocalCPUConfig, LocalCPUModels


class MeloShortSynthesisTests(unittest.TestCase):
    def setUp(self):
        # Without the fast voices, English and Chinese are spoken by Melo.
        self.models = LocalCPUModels(LocalCPUConfig(fast_tts_model_dir=Path("missing")))
        self.tts = Mock()
        self.tts.generate.return_value = SimpleNamespace(
            samples=[0.1, 0.2, 0.3], sample_rate=24000
        )
        self.models._get_tts = Mock(return_value=self.tts)
        self.sherpa = patch.dict(
            "sys.modules",
            {"sherpa_onnx": SimpleNamespace(GenerationConfig=SimpleNamespace)},
        )
        self.sherpa.start()
        self.addCleanup(self.sherpa.stop)

    def test_short_melo_text_gets_pause_and_original_cache_key(self):
        for text, language in [("Yes.", "en"), ("Thank you.", "en"), ("谢谢。", "zh")]:
            with self.subTest(text=text):
                audio = self.models.synthesize(text, language)
                self.assertEqual(self.tts.generate.call_args.args[0], "……" + text)
                self.assertIs(audio, self.models.synthesize(text, language))
                np.testing.assert_allclose(audio.samples, [0.1, 0.2, 0.3])

        self.assertEqual(self.tts.generate.call_count, 3)

    def test_other_text_and_russian_are_unchanged(self):
        for text, language in [
            ("Can you hear me?", "en"),
            ("你能听见我吗？", "zh"),
            ("CPU", "en"),
            ("U S", "en"),
            ("U.S.", "en"),
            ("…Yes.", "en"),
            ("Да.", "ru"),
            ("Yes.", "ru"),
        ]:
            with self.subTest(text=text, language=language):
                self.models.synthesize(text, language)
                self.assertEqual(self.tts.generate.call_args.args[0], text)

    def test_fast_voice_is_used_unless_chinese_text_has_english_words(self):
        self.models._fast_tts_paths_exist = lambda language: True
        self.models._tts_paths_exist = lambda: True
        for language, text, voice in [
            ("en", "Hello.", "fast-en"),
            ("zh", "会议改到4点。", "fast-zh"),
            ("zh", "请打开 Discord。", "melo"),
            ("ru", "Да.", "ru"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.models._voice_for(language, text), voice)
        self.models._tts_paths_exist = lambda: False
        self.assertEqual(self.models._voice_for("zh", "请打开 Discord。"), "fast-zh")

    def test_generated_samples_are_read_once(self):
        class Generated:
            sample_rate = 24000
            reads = 0

            @property
            def samples(self):
                self.reads += 1
                if self.reads > 1:
                    raise AssertionError("samples read twice")
                return [0.1, 0.2]

        generated = Generated()
        self.tts.generate.return_value = generated
        self.models.synthesize("Yes.", "en")
        self.assertEqual(generated.reads, 1)

    def test_cpu_tts_uses_configured_threads_with_cap(self):
        sherpa = SimpleNamespace(
            OfflineTtsConfig=Mock(return_value=Mock(validate=Mock(return_value=True))),
            OfflineTtsModelConfig=Mock(),
            OfflineTtsVitsModelConfig=Mock(),
            OfflineTts=Mock(),
        )
        with patch.dict("sys.modules", {"sherpa_onnx": sherpa}):
            for cpu_threads, workers, provider, expected in [
                (4, 2, "cpu", 4),
                (12, 2, "cpu", 6),
                (16, 2, "cpu", 8),
                (4, 2, "coreml", 2),
            ]:
                with self.subTest(threads=cpu_threads, provider=provider):
                    self.models = LocalCPUModels(LocalCPUConfig(
                        cpu_threads=cpu_threads, pipeline_workers=workers
                    ))
                    self.models._build_tts(provider)
                    self.assertEqual(
                        sherpa.OfflineTtsModelConfig.call_args.kwargs["num_threads"],
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
