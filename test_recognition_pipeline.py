import unittest
from pathlib import Path

import cv2
import numpy as np

from recognition_pipeline import DigitRecognitionPipeline, segment_digits, segment_single_digit


class RecognitionPipelineTests(unittest.TestCase):
    def test_segment_single_digit_returns_normalized_crop(self):
        image = np.full((28, 28), 255, dtype=np.uint8)
        cv2.rectangle(image, (8, 5), (19, 22), 0, -1)

        crops, boxes = segment_single_digit(image)

        self.assertEqual(len(crops), 1)
        self.assertEqual(crops[0].shape, (28, 28))
        self.assertEqual(boxes, [])

    def test_segment_multi_digit_is_sorted_left_to_right(self):
        image = np.full((40, 80), 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 8), (20, 30), 0, -1)
        cv2.rectangle(image, (45, 8), (55, 30), 0, -1)

        crops, boxes = segment_digits(image)

        self.assertEqual(len(crops), 2)
        self.assertEqual([box[0] for box in boxes], sorted(box[0] for box in boxes))

    def test_pipeline_requires_existing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            DigitRecognitionPipeline(Path("missing_checkpoint.pth"))


if __name__ == "__main__":
    unittest.main()
