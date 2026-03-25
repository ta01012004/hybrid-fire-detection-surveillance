from __future__ import annotations

from dataclasses import dataclass

from fire_e2e.models import Detection, VLMResult


@dataclass
class FrameDecision:
    tau_pred: float
    vlm_positive: bool | None
    yolo_positive: bool
    validated_alert: bool
    strong_detection_count: int = 0
    ambiguous_detection_count: int = 0
    should_query_vlm: bool = False
    decision_source: str = "v1"


def validate_threshold_pair(tau_init: float, tau_mod: float) -> None:
    if tau_mod > tau_init:
        raise ValueError(
            f"Invalid thresholds: tau_mod ({tau_mod}) must be <= tau_init ({tau_init})."
        )


def compute_tau(vlm_result: VLMResult, tau_init: float, tau_mod: float) -> float:
    if vlm_result.detects_fire_or_smoke:
        return tau_mod
    return tau_init


def decide_alert(vlm_result: VLMResult, detections: list[Detection], tau_pred: float) -> FrameDecision:
    vlm_positive = vlm_result.detects_fire_or_smoke
    yolo_positive = len(detections) > 0
    validated_alert = vlm_positive and yolo_positive
    return FrameDecision(
        tau_pred=tau_pred,
        vlm_positive=vlm_positive,
        yolo_positive=yolo_positive,
        validated_alert=validated_alert,
    )


def partition_detections_v2(
    detections: list[Detection],
    tau_init: float,
    tau_mod: float,
) -> tuple[list[Detection], list[Detection]]:
    validate_threshold_pair(tau_init=tau_init, tau_mod=tau_mod)
    strong = [det for det in detections if det.confidence >= tau_init]
    ambiguous = [det for det in detections if tau_mod <= det.confidence < tau_init]
    return strong, ambiguous


def decide_alert_v2(
    detections: list[Detection],
    tau_init: float,
    tau_mod: float,
    vlm_result: VLMResult | None = None,
) -> FrameDecision:
    strong, ambiguous = partition_detections_v2(detections, tau_init=tau_init, tau_mod=tau_mod)
    yolo_positive = len(detections) > 0

    if strong:
        return FrameDecision(
            tau_pred=tau_mod,
            vlm_positive=None,
            yolo_positive=yolo_positive,
            validated_alert=True,
            strong_detection_count=len(strong),
            ambiguous_detection_count=len(ambiguous),
            should_query_vlm=False,
            decision_source="high_conf_yolo",
        )

    if not ambiguous:
        return FrameDecision(
            tau_pred=tau_mod,
            vlm_positive=None,
            yolo_positive=yolo_positive,
            validated_alert=False,
            strong_detection_count=0,
            ambiguous_detection_count=0,
            should_query_vlm=False,
            decision_source="no_detection",
        )

    if vlm_result is None:
        return FrameDecision(
            tau_pred=tau_mod,
            vlm_positive=None,
            yolo_positive=yolo_positive,
            validated_alert=False,
            strong_detection_count=0,
            ambiguous_detection_count=len(ambiguous),
            should_query_vlm=True,
            decision_source="await_vlm",
        )

    return FrameDecision(
        tau_pred=tau_mod,
        vlm_positive=vlm_result.detects_fire_or_smoke,
        yolo_positive=yolo_positive,
        validated_alert=vlm_result.detects_fire_or_smoke,
        strong_detection_count=0,
        ambiguous_detection_count=len(ambiguous),
        should_query_vlm=True,
        decision_source="vlm_verified_ambiguous" if vlm_result.detects_fire_or_smoke else "vlm_rejected_ambiguous",
    )


def select_effective_detections_v2(
    detections: list[Detection],
    decision: FrameDecision,
    tau_init: float,
    tau_mod: float,
) -> list[Detection]:
    strong, ambiguous = partition_detections_v2(detections, tau_init=tau_init, tau_mod=tau_mod)
    if decision.decision_source == "high_conf_yolo":
        return strong
    if decision.decision_source == "vlm_verified_ambiguous":
        return ambiguous
    return []
