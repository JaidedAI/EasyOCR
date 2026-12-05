"""Confidence regressions; run with python -m unittest discover -s unit_test -p test_recognition_confidence.py."""
import unittest

import numpy as np
import torch

from easyocr.recognition import custom_mean, recognizer_predict
from easyocr.utils import CTCLabelConverter


class RecognitionConfidenceTest(unittest.TestCase):
    def test_long_sequences_keep_representable_confidence(self):
        for dtype, length in [(np.float32, 200), (np.float64, 2000)]:
            with self.subTest(dtype=dtype, length=length):
                confidence = custom_mean(np.full(length, 0.5, dtype=dtype))
                expected = 0.5 ** (2 * np.sqrt(length))
                self.assertGreater(confidence, 0)
                np.testing.assert_allclose(confidence, expected, rtol=1e-12, atol=0)

    def test_short_sequences_preserve_scoring_formula(self):
        for dtype in [np.float32, np.float64]:
            for values in [[0.7], [0.7, 0.8, 0.9], [1, 1, 1]]:
                with self.subTest(dtype=dtype, values=values):
                    probabilities = np.array(values, dtype=dtype)
                    expected = probabilities.astype(np.float64).prod() ** (2 / np.sqrt(len(values)))
                    np.testing.assert_allclose(custom_mean(probabilities), expected, rtol=1e-6)

    def test_zero_probability_returns_zero_without_log_warning(self):
        with np.errstate(all='raise'):
            for values in [[0], [0, 0], [0.8, 0, 0.9]]:
                self.assertEqual(custom_mean(np.array(values)), 0)

    def test_predictor_with_only_blanks_keeps_zero_confidence(self):
        class BlankLogits(torch.nn.Module):
            def forward(self, images, text):
                return torch.tensor([[[3.0, 1.0, 1.0]]]).repeat(images.size(0), 10, 1)

        with np.errstate(all='raise'):
            result = recognizer_predict(
                BlankLogits(), CTCLabelConverter('ab'), [torch.zeros(1, 1, 32, 100)],
                batch_max_length=10, ignore_idx=[], char_group_idx={}, device='cpu',
            )
        self.assertEqual(result, [['', 0.0]])

    def test_predictor_confidence_for_long_decoded_text(self):
        class FixedLogits(torch.nn.Module):
            def forward(self, images, text):
                probabilities = torch.tensor([[0.1, 0.5, 0.4], [0.1, 0.4, 0.5]])
                return probabilities.log().repeat(100, 1).unsqueeze(0).repeat(images.size(0), 1, 1)

        result = recognizer_predict(
            FixedLogits(), CTCLabelConverter('ab'), [torch.zeros(1, 1, 32, 2000)],
            batch_max_length=200, ignore_idx=[], char_group_idx={}, device='cpu',
        )
        self.assertEqual(result[0][0], 'ab' * 100)
        np.testing.assert_allclose(result[0][1], 0.5 ** (2 * np.sqrt(200)), rtol=1e-5, atol=0)


if __name__ == '__main__':
    unittest.main()
