import unittest

from easyocr.utils import merge_to_free


class TestMergeToFree(unittest.TestCase):
    def test_only_free_boxes(self):
        box = [[1, 1], [5, 2], [4, 5], [0, 4]]
        result = [(box, 'hello', 0.9)]
        self.assertEqual(merge_to_free(result, [box]), result)

    def test_free_boxes_on_both_sides_of_one_row(self):
        left = [[1, 1], [5, 2], [4, 5], [0, 4]]
        center = [[6, 1], [10, 1], [10, 5], [6, 5]]
        right = [[12, 1], [16, 2], [15, 5], [11, 4]]
        result = [(center, 'center', 0.9), (right, 'right', 0.9), (left, 'left', 0.9)]
        merged = merge_to_free(result, [right, left])
        self.assertEqual([r[1] for r in merged], ['left', 'center', 'right'])
