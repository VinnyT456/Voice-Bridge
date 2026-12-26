import unittest
from unittest.mock import patch

import numpy as np

from app.phrase_verifier import _templates, verify_phrase


class PhraseVerifierTests(unittest.TestCase):
    def test_abstains_on_invalid_or_silent_audio(self):
        for audio in (np.zeros(16000), np.array([np.nan]), np.ones((2, 16000))):
            self.assertIsNone(verify_phrase(audio))

    def test_bundled_bank_is_valid(self):
        features, labels, cepstra = _templates()
        self.assertEqual(features.shape[1:], (32, 40))
        self.assertEqual(cepstra.shape[1:], (32, 13))
        self.assertEqual(len(features), len(labels))
        self.assertTrue(np.isfinite(features).all())

    def test_decisions_require_agreement_and_margin(self):
        feature = np.zeros((32, 40), dtype=np.float32)

        def decide(levels):
            templates = np.stack([feature + level for level in levels])
            labels = np.array([0, 0, 1, 1])
            from scipy.fft import dct
            cepstra = dct(templates, type=2, norm="ortho", axis=2)[:, :, 1:14]
            with patch("app.phrase_verifier._features", return_value=feature), patch(
                "app.phrase_verifier._templates", return_value=(templates, labels, cepstra)
            ):
                return verify_phrase(np.ones(8000))

        self.assertEqual(decide([0, 0.01, 0.2, 0.3]).text, "Yes.")
        self.assertIsNone(decide([0, 0.1, 0.02, 0.3]))
        self.assertIsNone(decide([0, 0.001, 0.002, 0.003]))

    def test_missing_bank_abstains(self):
        audio = np.sin(np.arange(8000) * 0.2).astype(np.float32)
        with patch("app.phrase_verifier._templates", side_effect=OSError):
            self.assertIsNone(verify_phrase(audio))


if __name__ == "__main__":
    unittest.main()
