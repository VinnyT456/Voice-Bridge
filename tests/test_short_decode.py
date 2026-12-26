import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from voice_translation.providers import LocalCPUConfig, LocalCPUModels
from voice_translation.providers.local_cpu import _short_clip_whisper_class
from voice_translation.types import AudioChunk, Speaker


class FakeWhisper:
    def __init__(self):
        self.feature_extractor = SimpleNamespace(nb_max_frames=3000)
        self.model = SimpleNamespace(
            detect_language=lambda encoded: [[("<|zh|>", 0.9), ("<|en|>", 0.1)]]
        )
        self.encodes = []

    def encode(self, features):
        self.encodes.append(features)
        return object()

    def detect_language(
        self, audio=None, features=None, vad_filter=False, vad_parameters=None,
        language_detection_segments=1, language_detection_threshold=0.5,
    ):
        return "native"

    def generate_segments(self, features, tokenizer, options, log_progress, encoder_output=None):
        return encoder_output

    def transcribe(self, features):
        language = self.detect_language(features=features)
        return self.generate_segments(features, None, None, False), language


def adapter_class():
    whisper = ModuleType("faster_whisper")
    whisper.WhisperModel = FakeWhisper
    audio = ModuleType("faster_whisper.audio")
    audio.pad_or_trim = lambda features: features
    with patch.dict(sys.modules, {"faster_whisper": whisper, "faster_whisper.audio": audio}):
        return _short_clip_whisper_class()


class ShortDecodeTests(unittest.TestCase):
    def test_short_auto_reuses_detection_encoder_and_native_call_does_not(self):
        whisper = adapter_class()()
        features = np.arange(80 * 100, dtype=np.float32).reshape(80, 100)
        encoded, language = whisper.transcribe_short(features)
        self.assertIsNotNone(encoded)
        self.assertEqual(language, ("zh", 0.9, [("zh", 0.9), ("en", 0.1)]))
        self.assertEqual(len(whisper.encodes), 1)
        np.testing.assert_array_equal(whisper.encodes[0], features[:, :-1])
        encoded, language = whisper.transcribe(features)
        self.assertIsNone(encoded)
        self.assertEqual(language, "native")

    def test_long_features_use_native_detection(self):
        whisper = adapter_class()()
        encoded, language = whisper.transcribe_short(np.zeros((80, 3001), np.float32))
        self.assertIsNone(encoded)
        self.assertEqual(language, "native")
        self.assertFalse(whisper.encodes)

    def test_concurrent_calls_keep_encoder_state_separate(self):
        whisper = adapter_class()()
        barrier = threading.Barrier(2)
        original = whisper.encode
        outputs = []

        def encode(features):
            encoded = original(features)
            outputs.append(encoded)
            barrier.wait(timeout=5)
            return encoded

        whisper.encode = encode
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(whisper.transcribe_short, [np.zeros((80, 50))] * 2))
        self.assertEqual({id(result[0]) for result in results}, {id(item) for item in outputs})

    def test_only_live_unhinted_short_clips_use_adapter(self):
        models = LocalCPUModels(LocalCPUConfig())
        models._resolved_device = "cpu"
        whisper = Mock()
        result = (iter([]), SimpleNamespace(language="zh"))
        whisper.transcribe.return_value = result
        whisper.transcribe_short.return_value = result
        models._whisper = whisper
        chunk = AudioChunk(np.ones(1600, np.float32), 16000, Speaker("a", "A"))
        models.set_glossary([{"source_language": "zh", "target_language": "en", "source_term": "你好", "target_term": "hello"}])
        models.recognize_live(chunk)
        options = whisper.transcribe_short.call_args.kwargs
        self.assertIsNone(options["language"])
        self.assertFalse(options["vad_filter"])
        self.assertFalse(options["condition_on_previous_text"])
        self.assertEqual(options["beam_size"], 2)
        self.assertEqual(options["hotwords"], "你好")
        models.recognize_live(chunk, language_hint="zh")
        models.recognize(chunk)
        long_chunk = AudioChunk(np.ones(30 * 16000 + 1, np.float32), 16000, Speaker("a", "A"))
        models.recognize_live(long_chunk)
        self.assertEqual(whisper.transcribe.call_count, 3)
        self.assertEqual(whisper.transcribe_short.call_count, 1)


if __name__ == "__main__":
    unittest.main()
