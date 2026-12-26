import unittest

from voice_translation.providers import LocalCPUConfig, LocalCPUModels


class ChineseGlossaryTests(unittest.TestCase):
    def setUp(self):
        self.models = LocalCPUModels(LocalCPUConfig())
        self.seen = []
        replies = {"请打开": "Please open", "和设置。": "and settings."}

        def translate(text, pair):
            self.seen.append(text)
            return replies.get(text, "Hello.")

        self.models._translate_plain = translate
        self.models.set_glossary([
            {"source_language": "zh", "target_language": "en",
             "source_term": source, "target_term": target}
            for source, target in (("语音桥", "Voice Bridge"), ("麦克风", "microphone"))
        ])

    def test_terms_are_spaced_and_punctuation_between_them_is_ascii(self):
        self.assertEqual(self.models.translate("请打开语音桥，麦克风和设置。", "zh", "en"),
                         "Please open Voice Bridge, microphone and settings.")

    def test_sentence_without_terms_reaches_the_translator_unchanged(self):
        self.models.translate("你好，世界。", "zh", "en")
        self.assertEqual(self.seen, ["你好，世界。"])


if __name__ == "__main__":
    unittest.main()
