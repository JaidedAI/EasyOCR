import unittest

from easyocr.utils import get_paragraph


def recognized_box(left, top, right, bottom, text):
    return [[left, top], [right, top], [right, bottom], [left, bottom]], text, 1.0


class TestParagraphOverlap(unittest.TestCase):
    def test_wider_line_below_title_joins_in_both_input_orders(self):
        title = recognized_box(150, 15, 235, 44, "TITLE")
        body = recognized_box(10, 50, 380, 79, "Wider text below the title")
        bounds = [[10, 15], [380, 15], [380, 79], [10, 79]]
        expected = [[bounds, "TITLE Wider text below the title"]]

        for boxes in ([title, body], [body, title]):
            with self.subTest(first=boxes[0][1]):
                self.assertEqual(get_paragraph(boxes), expected)

    def test_taller_box_can_contain_group_vertically(self):
        word = recognized_box(10, 20, 30, 30, "Short")
        tall_word = recognized_box(32, 0, 80, 60, "Tall")

        self.assertEqual(
            get_paragraph([word, tall_word]),
            [[[[10, 0], [80, 0], [80, 60], [10, 60]], "Short Tall"]],
        )

    def test_boxes_beyond_the_tolerance_stay_separate(self):
        first = recognized_box(10, 20, 30, 30, "First")
        too_far_right = recognized_box(41, 20, 80, 30, "Right")
        too_far_below = recognized_box(10, 36, 30, 46, "Below")

        for second in (too_far_right, too_far_below):
            with self.subTest(second=second[1]):
                self.assertEqual(
                    get_paragraph([first, second]), [list(first[:2]), list(second[:2])]
                )
