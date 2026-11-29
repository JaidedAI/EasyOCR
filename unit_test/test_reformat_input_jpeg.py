import io

import cv2
import numpy as np
import pytest
from PIL import Image

from easyocr.utils import reformat_input


@pytest.mark.parametrize(
    "mode, pixel",
    [
        ("CMYK", (0, 0, 0, 0)),
        ("CMYK", (255, 0, 0, 0)),
        ("CMYK", (0, 255, 0, 80)),
        ("CMYK", (0, 0, 0, 255)),
        ("RGB", (10, 40, 200)),
        ("L", 200),
    ],
)
def test_reformat_input_jpeg_color_modes(mode, pixel):
    buffer = io.BytesIO()
    Image.new(mode, (7, 5), pixel).save(buffer, format="JPEG")
    buffer.seek(0)

    with Image.open(buffer) as image:
        expected_color = np.array(image.convert("RGB"))[:, :, ::-1]
        expected_gray = cv2.cvtColor(expected_color, cv2.COLOR_BGR2GRAY)

        color, gray = reformat_input(image)

    assert color.shape == (5, 7, 3)
    assert gray.shape == (5, 7)
    np.testing.assert_array_equal(color, expected_color)
    np.testing.assert_array_equal(gray, expected_gray)
