import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from easyocr.utils import reformat_input


class TestExifOrientation(unittest.TestCase):
    def test_jpeg_detection_and_recognition_use_display_coordinates(self):
        pixels = np.arange(32 * 48, dtype=np.uint8).reshape(32, 48)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            for orientation in range(1, 9):
                with self.subTest(orientation=orientation):
                    photo = Image.fromarray(pixels)
                    exif = photo.getexif()
                    exif[274] = orientation
                    photo.save(path, exif=exif)
                    with Image.open(path) as jpeg:
                        expected = np.asarray(ImageOps.exif_transpose(jpeg))

                    color, gray = reformat_input(str(path))
                    np.testing.assert_array_equal(color[:, :, 0], expected)
                    np.testing.assert_array_equal(gray, expected)
