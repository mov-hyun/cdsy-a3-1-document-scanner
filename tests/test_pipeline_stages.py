"""공개 단계 함수를 단독으로 호출하고 전체 스캔과 대조한다."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

import scanner


class PipelineStageTests(unittest.TestCase):
    def test_preprocessing_and_canny_match_opencv(self):
        image = np.random.default_rng(17).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for blur, low, high in [(5, 50, 150), (3, 20, 80)]:
            with self.subTest(blur=blur, low=low, high=high):
                expected = cv2.GaussianBlur(gray, (blur, blur), 0)
                preprocessed = scanner.preprocess_image(image, blur=blur)
                edges = scanner.detect_edges(preprocessed, low=low, high=high)
                np.testing.assert_array_equal(preprocessed, expected)
                np.testing.assert_array_equal(edges, cv2.Canny(expected, low, high))
                self.assertEqual(preprocessed.dtype, np.uint8)
                self.assertEqual(edges.dtype, np.uint8)

    def test_rectify_reads_ordered_corners_in_original_pixels(self):
        image = np.random.default_rng(42).integers(0, 256, (60, 80, 3), dtype=np.uint8)
        corners = np.float32([[10, 15], [65, 15], [65, 45], [10, 45]])
        warped = scanner.rectify(image, corners)
        np.testing.assert_array_equal(warped, image[15:46, 10:66])

    def test_scan_uses_public_stages_at_their_documented_resolutions(self):
        image = np.zeros((800, 1600, 3), dtype=np.uint8)
        image[160:640, 240:1360] = (195, 225, 245)
        with patch.object(scanner, 'preprocess_image', wraps=scanner.preprocess_image) as preprocess, \
             patch.object(scanner, 'detect_edges', wraps=scanner.detect_edges) as detect, \
             patch.object(scanner, 'rectify', wraps=scanner.rectify) as rectify:
            result = scanner.scan_document(image, blur=3, low=30, high=90)
        for stage in (preprocess, detect, rectify):
            stage.assert_called_once()
        small = cv2.resize(image, (1200, 600), interpolation=cv2.INTER_AREA)
        expected = scanner.preprocess_image(small, blur=3)
        np.testing.assert_array_equal(result.preprocessed, expected)
        np.testing.assert_array_equal(result.edges, scanner.detect_edges(expected, low=30, high=90))
        self.assertIsNotNone(result.corners)
        np.testing.assert_array_equal(result.warped, scanner.rectify(image, result.corners))


if __name__ == '__main__':
    unittest.main()
