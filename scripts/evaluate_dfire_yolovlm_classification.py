from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from fire_e2e.models import SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import decide_alert_v2


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO+VLM classification accuracy on D-Fire groups (fire/smoke/both/none)."
    )
    parser.add_argument("--images-dir", type=str, required=True)
    parser.add_argument("--labels-dir", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--tau-init", type=float, default=0.70)
    parser.add_argument("--tau-mod", type=float, default=0.15)
    parser.add_argument("--vlm-model", type=str, default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Is there fire or smoke visible in this image? Answer yes or no.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--save-summary-csv", type=str, default="")
    parser.add_argument("--save-per-image-csv", type=str, default="")
    return parser.parse_args()


def infer_group(label_path: Path) -> str:
    if not label_path.exists():
        return "none"
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return "none"

    classes: set[int] = set()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            classes.add(int(parts[0]))
        except ValueError:
            continue

    if classes == {0}:
        return "fire"
    if classes == {1}:
        return "smoke"
    if classes == {0, 1}:
        return "both"
    return "other"


def accuracy(correct: int, total: int) -> float:
    return 0.0 if total == 0 else correct / total


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)

    image_paths: list[Path] = []
    for ext in IMAGE_EXTS:
        image_paths.extend(images_dir.glob(f"*{ext}"))
    image_paths = sorted(image_paths)

    detector = YoloDetector(args.weights, target_labels={"fire", "smoke"})
    vlm = SmolVLM(
        model_name=args.vlm_model,
        device=args.device,
        dtype=args.dtype,
        yes_tokens=["yes", "fire", "smoke"],
        local_files_only=args.local_files_only,
    )

    groups = ("fire", "smoke", "both", "none")
    stats = {g: {"correct": 0, "total": 0} for g in groups}
    overall_correct = 0
    overall_total = 0
    latency_sum = 0.0
    vlm_positive_images = 0
    vlm_queried_images = 0
    per_image_rows: list[dict[str, object]] = []

    for idx, image_path in enumerate(image_paths, start=1):
        label_path = labels_dir / f"{image_path.stem}.txt"
        group = infer_group(label_path)
        if group not in stats:
            continue

        expected_positive = group != "none"
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue

        t0 = time.perf_counter()
        detections = detector.predict(frame, conf=args.tau_mod)
        decision = decide_alert_v2(
            detections,
            tau_init=args.tau_init,
            tau_mod=args.tau_mod,
        )

        vlm_answer = ""
        queried = 0
        if decision.should_query_vlm:
            queried = 1
            vlm_queried_images += 1
            vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
            decision = decide_alert_v2(
                detections,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
                vlm_result=vlm_result,
            )
            vlm_answer = vlm_result.answer.replace("\n", " ").strip()
        elif decision.decision_source == "high_conf_yolo":
            vlm_answer = "skipped (high-conf YOLO)"
        else:
            vlm_answer = "skipped (no ambiguous box)"
        latency_sum += time.perf_counter() - t0

        predicted_positive = bool(decision.validated_alert)
        correct = int(predicted_positive == expected_positive)
        stats[group]["correct"] += correct
        stats[group]["total"] += 1
        overall_correct += correct
        overall_total += 1
        if decision.vlm_positive:
            vlm_positive_images += 1

        per_image_rows.append(
            {
                "image_name": image_path.name,
                "group": group,
                "expected_positive": int(expected_positive),
                "predicted_positive": int(predicted_positive),
                "correct": correct,
                "raw_low_threshold_boxes": len(detections),
                "vlm_queried": queried,
                "vlm_positive": "" if decision.vlm_positive is None else int(decision.vlm_positive),
                "decision_source": decision.decision_source,
                "vlm_answer": vlm_answer,
            }
        )

        if args.progress_every > 0 and idx % args.progress_every == 0:
            print(f"processed {idx}/{len(image_paths)}", flush=True)

    result = {
        "dataset": {
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir),
            "num_images": overall_total,
        },
        "settings": {
            "weights": args.weights,
            "tau_init": args.tau_init,
            "tau_mod": args.tau_mod,
            "vlm_model": args.vlm_model,
            "metric": "folder-style image classification accuracy on D-Fire groups",
        },
        "yolo_vlm_v2": {
            "label": f"YOLO+VLM V2 @ ({args.tau_mod:.2f}, {args.tau_init:.2f})",
            "overall": {
                "correct": overall_correct,
                "total": overall_total,
                "accuracy": accuracy(overall_correct, overall_total),
                "avg_latency_ms": (latency_sum / overall_total * 1000.0) if overall_total else 0.0,
                "vlm_positive_images": vlm_positive_images,
                "vlm_queried_images": vlm_queried_images,
            },
            "by_group": {
                g: {
                    "correct": stats[g]["correct"],
                    "total": stats[g]["total"],
                    "accuracy": accuracy(stats[g]["correct"], stats[g]["total"]),
                }
                for g in groups
            },
        },
    }

    print(json.dumps(result, ensure_ascii=True, indent=2))

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")

    if args.save_summary_csv:
        out_path = Path(args.save_summary_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        avg_latency_ms = result["yolo_vlm_v2"]["overall"]["avg_latency_ms"]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario", "group", "correct", "total", "accuracy", "avg_latency_ms"])
            for group in groups:
                row = result["yolo_vlm_v2"]["by_group"][group]
                writer.writerow(
                    [
                        result["yolo_vlm_v2"]["label"],
                        group,
                        row["correct"],
                        row["total"],
                        f"{row['accuracy']:.4f}",
                        f"{avg_latency_ms:.1f}",
                    ]
                )
            overall = result["yolo_vlm_v2"]["overall"]
            writer.writerow(
                [
                    result["yolo_vlm_v2"]["label"],
                    "overall",
                    overall["correct"],
                    overall["total"],
                    f"{overall['accuracy']:.4f}",
                    f"{avg_latency_ms:.1f}",
                ]
            )

    if args.save_per_image_csv and per_image_rows:
        out_path = Path(args.save_per_image_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_image_rows)


if __name__ == "__main__":
    main()
