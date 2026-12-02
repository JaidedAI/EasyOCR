import itertools
import unittest

from easyocr.utils import group_text_box


def rectangle(left, right, top=0, bottom=10):
    return [left, top, right, top, right, bottom, left, bottom]


class TestGroupTextBoxBounds(unittest.TestCase):
    def test_nested_box_does_not_shrink_the_merged_right_edge(self):
        boxes = [rectangle(0, 100), rectangle(10, 20), rectangle(95, 120)]
        for order in itertools.permutations(boxes):
            with self.subTest(order=order):
                horizontal, free = group_text_box(order, width_ths=0.5, add_margin=0)
                self.assertEqual(horizontal, [[0, 120, 0, 10]])
                self.assertEqual(free, [])

    def test_gap_is_measured_from_the_furthest_right_edge(self):
        boxes = [rectangle(0, 100), rectangle(10, 20), rectangle(103, 120)]
        horizontal, _ = group_text_box(boxes, width_ths=0.5, add_margin=0)
        self.assertEqual(horizontal, [[0, 120, 0, 10]])

    def test_boxes_beyond_the_width_threshold_stay_separate(self):
        boxes = [rectangle(0, 100), rectangle(10, 20), rectangle(106, 120)]
        horizontal, _ = group_text_box(boxes, width_ths=0.5, add_margin=0)
        self.assertEqual(horizontal, [[0, 100, 0, 10], [106, 120, 0, 10]])

    def test_adjacent_boxes_without_nesting_still_merge(self):
        boxes = [rectangle(0, 20), rectangle(23, 40), rectangle(43, 60)]
        horizontal, _ = group_text_box(boxes, width_ths=0.5, add_margin=0)
        self.assertEqual(horizontal, [[0, 60, 0, 10]])

    def test_different_lines_stay_separate(self):
        boxes = [rectangle(0, 100), rectangle(10, 20), rectangle(95, 120, 30, 40)]
        horizontal, _ = group_text_box(boxes, width_ths=0.5, add_margin=0)
        self.assertEqual(horizontal, [[0, 100, 0, 10], [95, 120, 30, 40]])


if __name__ == '__main__':
    unittest.main()
