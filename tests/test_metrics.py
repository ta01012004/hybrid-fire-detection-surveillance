from __future__ import annotations

import unittest

from fire_e2e.evaluation import (
    ImageRecord,
    LabeledBox,
    compute_confusion,
    iou,
    per_image_detection_flag,
)


class MetricsTest(unittest.TestCase):
    def test_iou(self) -> None:
        a = (0.0, 0.0, 10.0, 10.0)
        b = (5.0, 5.0, 15.0, 15.0)
        value = iou(a, b)
        self.assertAlmostEqual(value, 25.0 / 175.0, places=6)

    def test_per_image_success(self) -> None:
        record = ImageRecord(
            image_id="x",
            gt_boxes=[LabeledBox("fire", 1.0, (10, 10, 50, 50))],
            pred_boxes=[LabeledBox("fire", 0.9, (12, 12, 48, 48))],
        )
        gi, di = per_image_detection_flag(record, tau_pred=0.3, tau_iou=0.5, target_labels={"fire", "smoke"})
        self.assertEqual(gi, 1)
        self.assertEqual(di, 1)

    def test_confusion(self) -> None:
        records = [
            ImageRecord(
                image_id="tp",
                gt_boxes=[LabeledBox("smoke", 1.0, (10, 10, 40, 40))],
                pred_boxes=[LabeledBox("smoke", 0.8, (12, 12, 42, 42))],
            ),
            ImageRecord(
                image_id="fn",
                gt_boxes=[LabeledBox("fire", 1.0, (10, 10, 40, 40))],
                pred_boxes=[],
            ),
            ImageRecord(
                image_id="fp",
                gt_boxes=[],
                pred_boxes=[LabeledBox("fire", 0.9, (1, 1, 10, 10))],
            ),
            ImageRecord(
                image_id="tn",
                gt_boxes=[],
                pred_boxes=[],
            ),
        ]
        c = compute_confusion(records, tau_pred=0.3, tau_iou=0.5, target_labels={"fire", "smoke"})
        self.assertEqual((c.tp, c.fp, c.fn, c.tn), (1, 1, 1, 1))
        self.assertAlmostEqual(c.precision, 0.5, places=6)
        self.assertAlmostEqual(c.recall, 0.5, places=6)
        self.assertAlmostEqual(c.f1, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
