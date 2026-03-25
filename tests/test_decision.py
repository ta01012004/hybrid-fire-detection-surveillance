from __future__ import annotations

import unittest

from fire_e2e.models import Detection, VLMResult
from fire_e2e.pipeline.decision import (
    compute_tau,
    decide_alert,
    decide_alert_v2,
    select_effective_detections_v2,
)


class DecisionTest(unittest.TestCase):
    def test_compute_tau(self) -> None:
        pos = VLMResult(answer="yes, smoke present", detects_fire_or_smoke=True)
        neg = VLMResult(answer="no", detects_fire_or_smoke=False)
        self.assertEqual(compute_tau(pos, 0.5, 0.3), 0.3)
        self.assertEqual(compute_tau(neg, 0.5, 0.3), 0.5)

    def test_decide_alert(self) -> None:
        vlm = VLMResult(answer="yes fire", detects_fire_or_smoke=True)
        detections = [Detection(label="fire", confidence=0.6, xyxy=(1, 2, 3, 4))]
        d = decide_alert(vlm, detections, tau_pred=0.3)
        self.assertTrue(d.vlm_positive)
        self.assertTrue(d.yolo_positive)
        self.assertTrue(d.validated_alert)

    def test_decide_alert_v2_high_conf_skips_vlm_and_keeps_only_strong_boxes(self) -> None:
        detections = [
            Detection(label="fire", confidence=0.9, xyxy=(1, 2, 3, 4)),
            Detection(label="smoke", confidence=0.2, xyxy=(5, 6, 7, 8)),
        ]
        decision = decide_alert_v2(detections, tau_init=0.55, tau_mod=0.15)
        kept = select_effective_detections_v2(detections, decision, tau_init=0.55, tau_mod=0.15)
        self.assertTrue(decision.validated_alert)
        self.assertFalse(decision.should_query_vlm)
        self.assertEqual(decision.decision_source, "high_conf_yolo")
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].confidence, 0.9)

    def test_decide_alert_v2_ambiguous_waits_for_vlm(self) -> None:
        detections = [Detection(label="smoke", confidence=0.3, xyxy=(1, 2, 3, 4))]
        pending = decide_alert_v2(detections, tau_init=0.55, tau_mod=0.15)
        self.assertFalse(pending.validated_alert)
        self.assertTrue(pending.should_query_vlm)
        self.assertEqual(pending.decision_source, "await_vlm")

        approved = decide_alert_v2(
            detections,
            tau_init=0.55,
            tau_mod=0.15,
            vlm_result=VLMResult(answer="yes", detects_fire_or_smoke=True),
        )
        kept = select_effective_detections_v2(detections, approved, tau_init=0.55, tau_mod=0.15)
        self.assertTrue(approved.validated_alert)
        self.assertEqual(approved.decision_source, "vlm_verified_ambiguous")
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].confidence, 0.3)

    def test_decide_alert_v2_vlm_rejects_ambiguous_and_hides_boxes(self) -> None:
        detections = [Detection(label="smoke", confidence=0.3, xyxy=(1, 2, 3, 4))]
        rejected = decide_alert_v2(
            detections,
            tau_init=0.55,
            tau_mod=0.15,
            vlm_result=VLMResult(answer="no", detects_fire_or_smoke=False),
        )
        kept = select_effective_detections_v2(detections, rejected, tau_init=0.55, tau_mod=0.15)
        self.assertFalse(rejected.validated_alert)
        self.assertEqual(rejected.decision_source, "vlm_rejected_ambiguous")
        self.assertEqual(kept, [])


if __name__ == "__main__":
    unittest.main()
