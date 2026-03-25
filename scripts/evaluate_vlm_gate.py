from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from fire_e2e.evaluation import ImageRecord, LabeledBox, compute_confusion
from fire_e2e.models import FlorenceVLM, MoondreamVLM, SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import (
    compute_tau,
    decide_alert,
    decide_alert_v2,
    select_effective_detections_v2,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare YOLO-only vs YOLO+VLM gate on an image dataset.")
    parser.add_argument("--images-dir", type=str, required=True)
    parser.add_argument("--labels-dir", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--class-names", nargs="+", default=["fire", "smoke"])
    parser.add_argument("--tau-init", type=float, default=0.55)
    parser.add_argument("--tau-mod", type=float, default=0.40)
    parser.add_argument("--tau-iou", type=float, default=0.5)
    parser.add_argument("--vlm-type", type=str, default="smolvlm", choices=["florence", "moondream", "smolvlm"])
    parser.add_argument("--vlm-model", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Is there fire or smoke visible in this image? Answer yes or no.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--system-name", type=str, default="V1")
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


def build_vlm(args: argparse.Namespace):
    common = {
        "model_name": args.vlm_model,
        "device": args.device,
        "dtype": args.dtype,
        "yes_tokens": ["yes", "fire", "smoke"],
        "local_files_only": args.local_files_only,
    }
    if args.vlm_type == "florence":
        if FlorenceVLM is None:
            raise RuntimeError("FlorenceVLM is unavailable in this environment.")
        return FlorenceVLM(**common)
    if args.vlm_type == "moondream":
        if MoondreamVLM is None:
            raise RuntimeError("MoondreamVLM is unavailable in this environment.")
        return MoondreamVLM(**common)
    if SmolVLM is None:
        raise RuntimeError("SmolVLM is unavailable in this environment.")
    return SmolVLM(**common)


def to_labeled_boxes(detections) -> list[LabeledBox]:
    return [LabeledBox(label=d.label, confidence=d.confidence, xyxy=d.xyxy) for d in detections]


def promote_confidences(
    detections,
    *,
    min_confidence: float,
) -> list[LabeledBox]:
    return [
        LabeledBox(
            label=d.label,
            confidence=max(d.confidence, min_confidence),
            xyxy=d.xyxy,
        )
        for d in detections
    ]


def collect_records(args: argparse.Namespace) -> dict:
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    target_labels = {c.lower() for c in args.class_names}
    detector = YoloDetector(args.weights, target_labels=target_labels)
    vlm = build_vlm(args)

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        image_paths.extend(images_dir.glob(ext))
    image_paths = sorted(image_paths)

    yolo_only_records: list[ImageRecord] = []
    vlm_gate_records: list[ImageRecord] = []
    yolo_times: list[float] = []
    gate_times: list[float] = []
    vlm_positive_count = 0
    vlm_queried_count = 0
    system_name = args.system_name.upper()

    for image_path in tqdm(image_paths, desc="Evaluating VLM gate"):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        label_path = labels_dir / f"{image_path.stem}.txt"
        gt_boxes = load_yolo_label_file(label_path, w, h, args.class_names)

        t0 = time.perf_counter()
        yolo_only_dets = detector.predict(frame, conf=args.tau_init)
        yolo_times.append(time.perf_counter() - t0)
        yolo_only_records.append(
            ImageRecord(
                image_id=image_path.name,
                gt_boxes=gt_boxes,
                pred_boxes=to_labeled_boxes(yolo_only_dets),
            )
        )

        t1 = time.perf_counter()
        if system_name == "V2":
            gated_dets = detector.predict(frame, conf=args.tau_mod)
            decision = decide_alert_v2(
                gated_dets,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
            )
            if decision.should_query_vlm:
                vlm_queried_count += 1
                vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
                decision = decide_alert_v2(
                    gated_dets,
                    tau_init=args.tau_init,
                    tau_mod=args.tau_mod,
                    vlm_result=vlm_result,
                )
            if decision.vlm_positive:
                vlm_positive_count += 1
            final_dets = select_effective_detections_v2(
                gated_dets,
                decision=decision,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
            )
        else:
            vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
            vlm_queried_count += 1
            tau_pred = compute_tau(vlm_result, args.tau_init, args.tau_mod)
            gated_dets = detector.predict(frame, conf=tau_pred)
            decision = decide_alert(vlm_result, gated_dets, tau_pred=tau_pred)
            if decision.vlm_positive:
                vlm_positive_count += 1
            final_dets = gated_dets if decision.validated_alert else []
        gate_times.append(time.perf_counter() - t1)
        pred_boxes = (
            promote_confidences(final_dets, min_confidence=args.tau_init)
            if system_name == "V2"
            else to_labeled_boxes(final_dets)
        )
        vlm_gate_records.append(
            ImageRecord(
                image_id=image_path.name,
                gt_boxes=gt_boxes,
                pred_boxes=pred_boxes,
            )
        )

    yolo_conf = compute_confusion(yolo_only_records, args.tau_init, args.tau_iou, target_labels=target_labels)
    gate_conf = compute_confusion(vlm_gate_records, args.tau_init, args.tau_iou, target_labels=target_labels)

    return {
        "dataset": {
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir),
            "num_images": len(yolo_only_records),
        },
        "settings": {
            "weights": args.weights,
            "vlm_type": args.vlm_type,
            "vlm_model": args.vlm_model,
            "system_name": args.system_name,
            "tau_init": args.tau_init,
            "tau_mod": args.tau_mod,
            "tau_iou": args.tau_iou,
            "prompt": args.prompt,
        },
        "yolo_only": {
            "precision": yolo_conf.precision,
            "recall": yolo_conf.recall,
            "f1": yolo_conf.f1,
            "tp": yolo_conf.tp,
            "fp": yolo_conf.fp,
            "fn": yolo_conf.fn,
            "tn": yolo_conf.tn,
            "avg_latency_ms": (sum(yolo_times) / len(yolo_times) * 1000.0) if yolo_times else 0.0,
        },
        "yolo_vlm_gate": {
            "precision": gate_conf.precision,
            "recall": gate_conf.recall,
            "f1": gate_conf.f1,
            "tp": gate_conf.tp,
            "fp": gate_conf.fp,
            "fn": gate_conf.fn,
            "tn": gate_conf.tn,
            "avg_latency_ms": (sum(gate_times) / len(gate_times) * 1000.0) if gate_times else 0.0,
            "vlm_positive_images": vlm_positive_count,
            "vlm_queried_images": vlm_queried_count,
        },
    }


def main() -> None:
    args = parse_args()
    result = collect_records(args)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
