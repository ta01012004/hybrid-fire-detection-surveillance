from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from fire_e2e.models import FlorenceVLM, MoondreamVLM, SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import decide_alert_v2


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate folder-based image classification accuracy for YOLO-only and YOLO+VLM."
    )
    parser.add_argument("--dataset-root", type=str, required=True, help="Root folder containing fire/, smoke/, none/.")
    parser.add_argument("--weights", type=str, required=True, help="YOLO weights path.")
    parser.add_argument("--tau-init", type=float, default=0.70, help="High-confidence YOLO threshold.")
    parser.add_argument("--tau-mod", type=float, default=0.15, help="Low/ambiguous YOLO threshold.")
    parser.add_argument("--vlm-type", type=str, default="smolvlm", choices=["florence", "moondream", "smolvlm"])
    parser.add_argument("--vlm-model", type=str, default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--prompt", type=str, default="Is there fire or smoke visible in this image? Answer yes or no.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--save-summary-csv", type=str, default="")
    parser.add_argument("--save-per-image-csv", type=str, default="")
    return parser.parse_args()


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


def classify_expected_positive(folder_name: str) -> bool:
    return folder_name.lower() != "none"


def collect_images(dataset_root: Path) -> dict[str, list[Path]]:
    groups = {}
    for group in ("fire", "smoke", "none"):
        group_dir = dataset_root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"Missing folder: {group_dir}")
        images = sorted([p for p in group_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        groups[group] = images
    return groups


def init_group_stats() -> dict[str, int]:
    return {"correct": 0, "total": 0}


def accuracy(correct: int, total: int) -> float:
    return 0.0 if total == 0 else correct / total


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    groups = collect_images(dataset_root)

    detector = YoloDetector(args.weights, target_labels={"fire", "smoke"})
    vlm = build_vlm(args)

    scenario_names = {
        "yolo_tau_init": f"YOLO-only @ {args.tau_init:.2f}",
        "yolo_tau_mod": f"YOLO-only @ {args.tau_mod:.2f}",
        "yolo_vlm_v2": f"YOLO+VLM V2 @ ({args.tau_mod:.2f}, {args.tau_init:.2f})",
    }

    per_group: dict[str, dict[str, dict[str, int]]] = {
        key: {group: init_group_stats() for group in groups} for key in scenario_names
    }
    overall_correct = {key: 0 for key in scenario_names}
    overall_total = 0
    latency_sums = {key: 0.0 for key in scenario_names}
    vlm_positive_images = 0
    vlm_queried_images = 0
    per_image_rows: list[dict[str, object]] = []

    for group_name, image_paths in groups.items():
        expected_positive = classify_expected_positive(group_name)
        for image_path in image_paths:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue

            t0 = time.perf_counter()
            dets_init = detector.predict(frame, conf=args.tau_init)
            latency_sums["yolo_tau_init"] += time.perf_counter() - t0
            pred_init = bool(dets_init)

            t1 = time.perf_counter()
            dets_mod = detector.predict(frame, conf=args.tau_mod)
            latency_sums["yolo_tau_mod"] += time.perf_counter() - t1
            pred_mod = bool(dets_mod)

            t2 = time.perf_counter()
            decision = decide_alert_v2(
                dets_mod,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
            )
            vlm_answer = ""
            if decision.should_query_vlm:
                vlm_queried_images += 1
                vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
                decision = decide_alert_v2(
                    dets_mod,
                    tau_init=args.tau_init,
                    tau_mod=args.tau_mod,
                    vlm_result=vlm_result,
                )
                vlm_answer = vlm_result.answer
            elif decision.decision_source == "high_conf_yolo":
                vlm_answer = "skipped (high-conf YOLO)"
            else:
                vlm_answer = "skipped (no ambiguous box)"
            latency_sums["yolo_vlm_v2"] += time.perf_counter() - t2
            pred_v2 = bool(decision.validated_alert)
            if decision.vlm_positive:
                vlm_positive_images += 1

            row_predictions = {
                "yolo_tau_init": pred_init,
                "yolo_tau_mod": pred_mod,
                "yolo_vlm_v2": pred_v2,
            }
            for scenario_key, predicted_positive in row_predictions.items():
                is_correct = predicted_positive == expected_positive
                per_group[scenario_key][group_name]["total"] += 1
                per_group[scenario_key][group_name]["correct"] += int(is_correct)
                overall_correct[scenario_key] += int(is_correct)

            overall_total += 1
            per_image_rows.append(
                {
                    "group": group_name,
                    "image_name": image_path.name,
                    "expected_positive": int(expected_positive),
                    "yolo_tau_init_pred": int(pred_init),
                    "yolo_tau_init_correct": int(pred_init == expected_positive),
                    "yolo_tau_mod_pred": int(pred_mod),
                    "yolo_tau_mod_correct": int(pred_mod == expected_positive),
                    "yolo_vlm_v2_pred": int(pred_v2),
                    "yolo_vlm_v2_correct": int(pred_v2 == expected_positive),
                    "raw_low_threshold_boxes": len(dets_mod),
                    "high_threshold_boxes": len(dets_init),
                    "vlm_queried": int(decision.should_query_vlm),
                    "vlm_positive": "" if decision.vlm_positive is None else int(decision.vlm_positive),
                    "decision_source": decision.decision_source,
                    "vlm_answer": vlm_answer.replace("\n", " ").strip(),
                }
            )

    result = {
        "dataset": {
            "dataset_root": str(dataset_root),
            "num_images": overall_total,
            "groups": {group: len(paths) for group, paths in groups.items()},
        },
        "settings": {
            "weights": args.weights,
            "tau_init": args.tau_init,
            "tau_mod": args.tau_mod,
            "vlm_type": args.vlm_type,
            "vlm_model": args.vlm_model,
            "prompt": args.prompt,
            "metric": "folder-based image classification accuracy",
        },
        "scenarios": {},
    }

    for scenario_key, scenario_label in scenario_names.items():
        group_rows = {}
        for group_name, stats in per_group[scenario_key].items():
            group_rows[group_name] = {
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy": accuracy(stats["correct"], stats["total"]),
            }
        scenario_obj = {
            "label": scenario_label,
            "overall": {
                "correct": overall_correct[scenario_key],
                "total": overall_total,
                "accuracy": accuracy(overall_correct[scenario_key], overall_total),
                "avg_latency_ms": (latency_sums[scenario_key] / overall_total * 1000.0) if overall_total else 0.0,
            },
            "by_group": group_rows,
        }
        if scenario_key == "yolo_vlm_v2":
            scenario_obj["overall"]["vlm_positive_images"] = vlm_positive_images
            scenario_obj["overall"]["vlm_queried_images"] = vlm_queried_images
        result["scenarios"][scenario_key] = scenario_obj

    print(json.dumps(result, ensure_ascii=True, indent=2))

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")

    if args.save_summary_csv:
        out_path = Path(args.save_summary_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario", "group", "correct", "total", "accuracy", "avg_latency_ms"])
            for scenario_key, scenario_obj in result["scenarios"].items():
                avg_latency_ms = scenario_obj["overall"]["avg_latency_ms"]
                for group_name, group_stats in scenario_obj["by_group"].items():
                    writer.writerow(
                        [
                            scenario_obj["label"],
                            group_name,
                            group_stats["correct"],
                            group_stats["total"],
                            f"{group_stats['accuracy']:.4f}",
                            f"{avg_latency_ms:.1f}",
                        ]
                    )
                writer.writerow(
                    [
                        scenario_obj["label"],
                        "overall",
                        scenario_obj["overall"]["correct"],
                        scenario_obj["overall"]["total"],
                        f"{scenario_obj['overall']['accuracy']:.4f}",
                        f"{avg_latency_ms:.1f}",
                    ]
                )

    if args.save_per_image_csv:
        out_path = Path(args.save_per_image_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(per_image_rows[0].keys()) if per_image_rows else []
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_image_rows)


if __name__ == "__main__":
    main()
