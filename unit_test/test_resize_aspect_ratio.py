import unittest

import cv2
import numpy as np

from easyocr.imgproc import resize_aspect_ratio


class ResizeAspectRatioTest(unittest.TestCase):
    def check_resize(self, shape, square_size, mag_ratio, expected_shape):
        image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        original = image.copy()
        resized, ratio, heatmap_size = resize_aspect_ratio(
            image, square_size, cv2.INTER_LINEAR, mag_ratio=mag_ratio
        )
        self.assertEqual(resized.shape, expected_shape)
        self.assertEqual(resized.dtype, np.float32)
        self.assertTrue(np.any(resized))
        self.assertEqual(ratio, min(mag_ratio, square_size / max(shape[:2])))
        self.assertEqual(heatmap_size, (expected_shape[1] // 2, expected_shape[0] // 2))
        np.testing.assert_array_equal(image, original)

    def test_wide_image(self):
        self.check_resize((1, 4096, 3), 2560, 1, (32, 2560, 3))

    def test_tall_image(self):
        self.check_resize((4096, 1, 3), 2560, 1, (2560, 32, 3))

    def test_wide_image_two_rows(self):
        self.check_resize((2, 8192, 3), 2560, 1, (32, 2560, 3))

    def test_tall_image_two_columns(self):
        self.check_resize((8192, 2, 3), 2560, 1, (2560, 32, 3))

    def test_small_positive_magnification(self):
        self.check_resize((5, 10, 3), 2560, 0.05, (32, 32, 3))

    def test_transposed_small_positive_magnification(self):
        self.check_resize((10, 5, 3), 2560, 0.05, (32, 32, 3))

    def test_landscape_control(self):
        self.check_resize((80, 160, 3), 2560, 1.5, (128, 256, 3))

    def test_portrait_control(self):
        self.check_resize((160, 80, 3), 2560, 1.5, (256, 128, 3))

    def test_square_control(self):
        self.check_resize((64, 64, 3), 2560, 1, (64, 64, 3))


if __name__ == '__main__':
    unittest.main()
