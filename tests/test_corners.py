"""꼭짓점 입력 순서와 45도 동률에 대한 회귀 검사."""

from itertools import permutations
import unittest

import numpy as np

from scanner import order_corners


class CornerOrderTests(unittest.TestCase):
    def assert_all_permutations(self, expected):
        for points in permutations(expected):
            with self.subTest(points=points):
                np.testing.assert_array_equal(order_corners(points), expected)

    def test_diamond_with_equal_coordinate_sums(self):
        self.assert_all_permutations([(10, 0), (20, 10), (10, 20), (0, 10)])

    def test_oblique_landscape_card(self):
        # 왼쪽 아래 모서리의 x+y가 왼쪽 위보다 작아도 카드를 눕힌 방향을 유지한다.
        self.assert_all_permutations([(72, 18), (140, 42), (105, 81), (20, 35)])

    def test_duplicate_and_interior_points(self):
        for invalid in [[(0, 0), (5, 0), (0, 3), (0, 3)],
                        [(0, 0), (5, 0), (0, 5), (1, 1)]]:
            with self.subTest(points=invalid), self.assertRaises(ValueError):
                order_corners(invalid)


if __name__ == '__main__':
    unittest.main()
