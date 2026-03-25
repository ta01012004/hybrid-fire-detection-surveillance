from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LabeledBox:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class ImageRecord:
    image_id: str
    gt_boxes: list[LabeledBox]
    pred_boxes: list[LabeledBox]


@dataclass
class Confusion:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return 0.0 if denom == 0 else self.tp / denom

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return 0.0 if denom == 0 else self.tp / denom

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        denom = p + r
        return 0.0 if denom == 0 else (2.0 * p * r) / denom


def iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _is_target(label: str, target_labels: set[str] | None) -> bool:
    if not target_labels:
        return True
    return label.lower() in target_labels


def per_image_detection_flag(
    record: ImageRecord,
    tau_pred: float,
    tau_iou: float,
    target_labels: set[str] | None = None,
) -> tuple[int, int]:
    gt = [b for b in record.gt_boxes if _is_target(b.label, target_labels)]
    pred = [b for b in record.pred_boxes if _is_target(b.label, target_labels) and b.confidence >= tau_pred]

    gi = 1 if len(gt) > 0 else 0

    # For negative images, any positive prediction means "object present" claim.
    if gi == 0:
        di = 1 if len(pred) > 0 else 0
        return gi, di

    matched = False
    for p in pred:
        for g in gt:
            if iou(p.xyxy, g.xyxy) >= tau_iou:
                matched = True
                break
        if matched:
            break

    di = 1 if matched else 0
    return gi, di


def compute_confusion(
    records: list[ImageRecord],
    tau_pred: float,
    tau_iou: float,
    target_labels: set[str] | None = None,
) -> Confusion:
    tp = fp = fn = tn = 0
    for record in records:
        gi, di = per_image_detection_flag(record, tau_pred, tau_iou, target_labels=target_labels)
        if gi == 1 and di == 1:
            tp += 1
        elif gi == 0 and di == 1:
            fp += 1
        elif gi == 1 and di == 0:
            fn += 1
        else:
            tn += 1
    return Confusion(tp=tp, fp=fp, fn=fn, tn=tn)


def precision_recall_curve(
    records: list[ImageRecord],
    tau_iou: float,
    target_labels: set[str] | None = None,
    threshold_step: float = 0.01,
) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    threshold = 0.0
    while threshold <= 1.0000001:
        conf = compute_confusion(records, threshold, tau_iou, target_labels=target_labels)
        points.append((threshold, conf.precision, conf.recall))
        threshold += threshold_step
    return points


def average_precision_from_pr(points: list[tuple[float, float, float]]) -> float:
    if not points:
        return 0.0
    # Sort by recall in ascending order to estimate integral in recall domain.
    sorted_points = sorted(points, key=lambda x: x[2])
    ap = 0.0
    prev_r = 0.0
    for _, p, r in sorted_points:
        delta_r = max(0.0, r - prev_r)
        ap += delta_r * p
        prev_r = r
    return ap
