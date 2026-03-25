from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm

from fire_e2e.evaluation import (
    ImageRecord,
    LabeledBox,
    average_precision_from_pr,
    compute_confusion,
    precision_recall_curve,
)
from fire_e2e.models import YoloDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate per-image binary metrics (Appendix B.2).")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory with evaluation images.")
    parser.add_argument("--labels-dir", type=str, required=True, help="YOLO labels directory.")
    parser.add_argument("--weights", type=str, required=True, help="YOLO weights path.")
    parser.add_argument("--class-names", nargs="+", default=["fire", "smoke"], help="Class name mapping by index.")
    parser.add_argument("--tau-pred", type=float, default=0.3)
    parser.add_argument("--tau-iou", type=float, default=0.5)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--save-json", type=str, default="", help="Optional metrics output json path.")
    return parser.parse_args()


def load_yolo_label_file(
    label_path: Path,
    image_width: int,
    image_height: int,
    class_names: list[str],
) -> list[LabeledBox]:
    if not label_path.exists():
        return []
    out: list[LabeledBox] = []
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_idx = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        x1 = (cx - bw / 2.0) * image_width
        y1 = (cy - bh / 2.0) * image_height
        x2 = (cx + bw / 2.0) * image_width
        y2 = (cy + bh / 2.0) * image_height
        label = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else str(cls_idx)
        out.append(LabeledBox(label=label, confidence=1.0, xyxy=(x1, y1, x2, y2)))
    return out


def collect_records(
    images_dir: Path,
    labels_dir: Path,
    detector: YoloDetector,
    class_names: list[str],
) -> list[ImageRecord]:
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        image_paths.extend(images_dir.glob(ext))
    image_paths = sorted(image_paths)

    records: list[ImageRecord] = []
    for image_path in tqdm(image_paths, desc="Evaluating images"):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        label_path = labels_dir / f"{image_path.stem}.txt"
        gt_boxes = load_yolo_label_file(label_path, w, h, class_names)

        preds = detector.predict(frame, conf=0.001)
        pred_boxes = [
            LabeledBox(label=p.label, confidence=p.confidence, xyxy=p.xyxy)
            for p in preds
        ]
        records.append(ImageRecord(image_id=image_path.name, gt_boxes=gt_boxes, pred_boxes=pred_boxes))
    return records


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    target_labels = {c.lower() for c in args.class_names}

    detector = YoloDetector(args.weights, target_labels=target_labels)
    records = collect_records(images_dir, labels_dir, detector, args.class_names)

    conf = compute_confusion(records, args.tau_pred, args.tau_iou, target_labels=target_labels)
    pr_points = precision_recall_curve(
        records,
        tau_iou=args.tau_iou,
        target_labels=target_labels,
        threshold_step=args.threshold_step,
    )
    ap = average_precision_from_pr(pr_points)

    result = {
        "num_images": len(records),
        "tau_pred": args.tau_pred,
        "tau_iou": args.tau_iou,
        "tp": conf.tp,
        "fp": conf.fp,
        "fn": conf.fn,
        "tn": conf.tn,
        "precision": conf.precision,
        "recall": conf.recall,
        "f1": conf.f1,
        "ap": ap,
    }
    print(json.dumps(result, ensure_ascii=True, indent=2))

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": result, "pr_points": pr_points}, ensure_ascii=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
