import unittest

import numpy as np

from services.detector import decode_predictions, letterbox


class DetectorPreprocessingTests(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio(self):
        image = np.zeros((320, 640, 3), dtype=np.uint8)

        padded, scale, pad_left, pad_top = letterbox(image)

        self.assertEqual(padded.shape, (192, 384, 3))
        self.assertAlmostEqual(scale, 0.6)
        self.assertEqual((pad_left, pad_top), (0, 0))

    def test_decode_filters_low_confidence_and_suppresses_duplicate_boxes(self):
        output = np.zeros((1, 8, 4), dtype=np.float32)
        output[0, :4, 0] = [192, 96, 60, 30]
        output[0, 6, 0] = 0.8
        output[0, :4, 1] = [192, 96, 60, 30]
        output[0, 6, 1] = 0.7
        output[0, :4, 2] = [100, 70, 40, 30]
        output[0, 7, 2] = 0.6
        output[0, :4, 3] = [250, 120, 20, 20]
        output[0, 4, 3] = 0.009

        detections = decode_predictions(
            output,
            {0: "D00", 1: "D10", 2: "D20", 3: "D40"},
            class_count=4,
            threshold=0.01,
            image_shape=(320, 640),
            scale=0.6,
            pad_left=0,
            pad_top=0,
        )

        self.assertEqual(
            [item["category"] for item in detections],
            ["Alligator crack", "Pothole"],
        )
        self.assertEqual([item["confidence"] for item in detections], [0.8, 0.6])
        self.assertEqual(
            (detections[0]["x1"], detections[0]["y1"], detections[0]["x2"], detections[0]["y2"]),
            (270, 135, 370, 185),
        )
        self.assertEqual(
            (detections[1]["x1"], detections[1]["y1"], detections[1]["x2"], detections[1]["y2"]),
            (133, 91, 200, 141),
        )


if __name__ == "__main__":
    unittest.main()
