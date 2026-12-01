"""원근·측정 불확실성에 따른 출력 크기 회귀 검사."""

import unittest

import cv2
import numpy as np

from scanner import output_size


class RectificationTests(unittest.TestCase):
    frame = (720, 960)

    def project(self, physical_ratio, fov, pitch, yaw):
        # 렌즈 시야각을 바꿔도 두 축의 소실점에서 같은 물리적 비율이 나와야 한다.
        corners = np.float64([[-physical_ratio, -1, 0], [physical_ratio, -1, 0],
                              [physical_ratio, 1, 0], [-physical_ratio, 1, 0]]) / 2
        rx, _ = cv2.Rodrigues(np.deg2rad(np.float64([pitch, 0, 0])))
        ry, _ = cv2.Rodrigues(np.deg2rad(np.float64([0, yaw, 0])))
        camera = corners @ (ry @ rx).T + [0.15, -0.05, 2.4]
        focal = np.hypot(*self.frame) / (2 * np.tan(np.deg2rad(fov / 2)))
        center = (np.array(self.frame[::-1]) - 1) / 2
        return (camera[:, :2] / camera[:, 2:] * focal + center).astype(np.float32)

    def test_front_view_keeps_pixel_geometry(self):
        corners = np.float32([[20, 30], [120, 30], [120, 230], [20, 230]])
        self.assertEqual(output_size(corners, self.frame), (101, 201))

    def test_two_vanishing_points_at_different_focal_lengths(self):
        for fov in (50, 70, 90):
            points = self.project(0.707, fov, pitch=40, yaw=20)
            w, h = output_size(points, self.frame)
            with self.subTest(fov=fov):
                self.assertAlmostEqual(w / h, 0.707, delta=0.012)

    def test_default_wide_camera_reduces_single_axis_compression(self):
        points = self.project(0.707, 80, pitch=0, yaw=55)
        w, h = output_size(points, self.frame)
        self.assertAlmostEqual(w / h, 0.707, delta=0.025)

    def test_thin_extreme_trapezoid_has_bounded_dimensions(self):
        points = np.float32([[475, 2], [485, 2], [958, 715], [2, 715]])
        w, h = output_size(points, self.frame)
        self.assertGreaterEqual(min(w, h), 2)
        self.assertLessEqual(max(w, h), 2 * max(self.frame))
        self.assertLessEqual(w * h, self.frame[0] * self.frame[1])


if __name__ == '__main__':
    unittest.main()
