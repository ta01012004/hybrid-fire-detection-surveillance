from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import imageio

from fire_e2e.models import SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import (
    compute_tau,
    decide_alert,
    decide_alert_v2,
    select_effective_detections_v2,
)
from fire_e2e.utils.video import maybe_resize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch test all videos in fireclips.")
    parser.add_argument("--videos-dir", type=str, default="fireclips")
    parser.add_argument("--output-dir", type=str, default="outputs/fireclips_batch_compare")
    parser.add_argument("--yolo-weights", type=str, default="weights/yolov8s_fire_smoke.pt")
    parser.add_argument("--vlm-model", type=str, default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--tau-init", type=float, default=0.55)
    parser.add_argument("--tau-mod", type=float, default=0.15)
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--target-fps", type=float, default=4.0)
    parser.add_argument("--min-alert-interval-sec", type=float, default=3.0)
    parser.add_argument("--consecutive-positive-frames", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--system-name", type=str, default="V1")
    return parser.parse_args()


def load_video_frames(video_path: Path, target_fps: float) -> tuple[list[tuple[int, float, object]], float, str]:
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        source_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
        sampled: list[tuple[int, float, object]] = []
        next_t = 0.0
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t = idx / source_fps
            if t + 1e-9 >= next_t:
                sampled.append((idx, t, frame.copy()))
                next_t += 1.0 / target_fps
            idx += 1
        cap.release()
        if sampled:
            return sampled, source_fps, "opencv"

    reader = imageio.get_reader(video_path, format="ffmpeg")
    meta = reader.get_meta_data()
    source_fps = float(meta.get("fps", target_fps))
    sampled = []
    next_t = 0.0
    for idx, frame in enumerate(reader):
        t = idx / source_fps
        if t + 1e-9 >= next_t:
            sampled.append((idx, t, frame[:, :, ::-1].copy()))
            next_t += 1.0 / target_fps
    reader.close()
    if not sampled:
        raise RuntimeError(f"Could not decode any frames from {video_path}")
    return sampled, source_fps, "imageio_ffmpeg"


def run_mode(
    sampled: list[tuple[int, float, object]],
    detector: YoloDetector,
    tau_init: float,
    resize_width: int | None,
    min_alert_interval_sec: float,
    consecutive_positive_frames: int,
    vlm: SmolVLM | None = None,
    tau_mod: float | None = None,
    prompt: str = "Is there fire or smoke visible in this image? Answer yes or no.",
) -> dict:
    alerts = []
    raw_positive_frames = 0
    vlm_positive_frames = 0
    vlm_queried_frames = 0
    validated_positive_frames = 0
    positive_streak = 0
    last_alert_time = -1e9
    total_time = 0.0
    system_name = getattr(run_mode, "_system_name", "V1").upper()

    for src_idx, sec, frame in sampled:
        frame = maybe_resize(frame, resize_width)
        t0 = time.perf_counter()
        if vlm is None:
            tau_pred = tau_init
            detections = detector.predict(frame, conf=tau_pred)
            vlm_positive = False
            vlm_answer = ""
            validated_alert = len(detections) > 0
        else:
            if system_name == "V2":
                tau_pred = tau_mod if tau_mod is not None else tau_init
                detections = detector.predict(frame, conf=tau_pred)
                decision = decide_alert_v2(
                    detections,
                    tau_init=tau_init,
                    tau_mod=tau_pred,
                )
                if decision.should_query_vlm:
                    vlm_queried_frames += 1
                    vlm_result = vlm.infer_fire_or_smoke(frame, prompt)
                    decision = decide_alert_v2(
                        detections,
                        tau_init=tau_init,
                        tau_mod=tau_pred,
                        vlm_result=vlm_result,
                    )
                    vlm_answer = vlm_result.answer
                else:
                    vlm_answer = "skipped (high-conf YOLO)" if decision.decision_source == "high_conf_yolo" else ""
                effective_detections = select_effective_detections_v2(
                    detections,
                    decision=decision,
                    tau_init=tau_init,
                    tau_mod=tau_pred,
                )
            else:
                vlm_result = vlm.infer_fire_or_smoke(frame, prompt)
                vlm_queried_frames += 1
                tau_pred = compute_tau(vlm_result, tau_init, tau_mod if tau_mod is not None else tau_init)
                detections = detector.predict(frame, conf=tau_pred)
                decision = decide_alert(vlm_result, detections, tau_pred=tau_pred)
                vlm_answer = vlm_result.answer
                effective_detections = detections
            vlm_positive = bool(decision.vlm_positive)
            validated_alert = decision.validated_alert
            if vlm_positive:
                vlm_positive_frames += 1
        total_time += time.perf_counter() - t0

        if detections:
            raw_positive_frames += 1

        if validated_alert:
            validated_positive_frames += 1
            positive_streak += 1
        else:
            positive_streak = 0

        confirmed = validated_alert and positive_streak >= consecutive_positive_frames
        if confirmed and (sec - last_alert_time) >= min_alert_interval_sec:
            alerts.append(
                {
                    "source_frame_index": src_idx,
                    "time_sec": sec,
                    "tau_pred": tau_pred,
                    "detection_count": len(effective_detections),
                    "vlm_positive": vlm_positive,
                    "vlm_answer": vlm_answer,
                }
            )
            last_alert_time = sec

    frames_seen = len(sampled)
    return {
        "frames_seen": frames_seen,
        "raw_positive_frames": raw_positive_frames,
        "vlm_positive_frames": vlm_positive_frames if vlm is not None else None,
        "vlm_queried_frames": vlm_queried_frames if vlm is not None else None,
        "validated_positive_frames": validated_positive_frames,
        "alerts_triggered": len(alerts),
        "first_alert_sec": alerts[0]["time_sec"] if alerts else None,
        "first_alert_frame": alerts[0]["source_frame_index"] if alerts else None,
        "avg_processing_latency_ms_per_frame": (total_time / frames_seen * 1000.0) if frames_seen else 0.0,
        "processing_fps": (frames_seen / total_time) if total_time > 0 else None,
        "alerts": alerts,
    }


def write_markdown(rows: list[dict], out_path: Path, args: argparse.Namespace) -> None:
    lines = [
        "# Fireclips Batch Comparison",
        "",
        f"- YOLO model: `{args.yolo_weights}`",
        f"- VLM model: `{args.vlm_model}`",
        f"- Effective FPS: `{args.target_fps}`",
        f"- Resize width: `{args.resize_width}`",
        f"- tau_init: `{args.tau_init}`",
        f"- tau_mod: `{args.tau_mod}`",
        "",
        "| Video | Mode | YOLO Model | VLM Model | Decoder | Frames Seen | Raw Positive Frames | VLM Positive Frames | Validated Positive Frames | Alerts | First Alert (s) | Avg Latency (ms/frame) | Processing FPS |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['video_name']} | {row['mode']} | {row['yolo_model_name']} | {row['vlm_model_name']} | "
            f"{row['decoder']} | {row['frames_seen']} | {row['raw_positive_frames']} | "
            f"{row['vlm_positive_frames']} | {row['validated_positive_frames']} | {row['alerts_triggered']} | "
            f"{row['first_alert_sec']} | {row['avg_processing_latency_ms_per_frame']:.2f} | {row['processing_fps']:.2f} |"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_mode._system_name = args.system_name
    videos_dir = Path(args.videos_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = YoloDetector(str(Path(args.yolo_weights).resolve()), target_labels={"fire", "smoke"})
    vlm = SmolVLM(
        model_name=args.vlm_model,
        device=args.device,
        dtype=args.dtype,
        yes_tokens=["yes", "fire", "smoke"],
        local_files_only=False,
    )

    video_paths = sorted([p for p in videos_dir.iterdir() if p.is_file()])
    all_results: dict[str, dict] = {}
    rows: list[dict] = []
    failures: list[dict[str, str]] = []

    def flush_outputs() -> None:
        (output_dir / "batch_results.json").write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        csv_path = output_dir / "fireclips_batch_results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "video_name",
                    "mode",
                    "yolo_model_name",
                    "vlm_model_name",
                    "decoder",
                    "frames_seen",
                    "raw_positive_frames",
                    "vlm_positive_frames",
                    "validated_positive_frames",
                    "alerts_triggered",
                    "first_alert_sec",
                    "avg_processing_latency_ms_per_frame",
                    "processing_fps",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        write_markdown(rows, output_dir / "fireclips_batch_results.md", args)
        (output_dir / "failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for idx, video_path in enumerate(video_paths, start=1):
        print(f"[{idx}/{len(video_paths)}] Processing {video_path.name}", flush=True)
        try:
            sampled, source_fps, decoder = load_video_frames(video_path, args.target_fps)
            yolo_only = run_mode(
                sampled=sampled,
                detector=detector,
                tau_init=args.tau_init,
                resize_width=args.resize_width,
                min_alert_interval_sec=args.min_alert_interval_sec,
                consecutive_positive_frames=args.consecutive_positive_frames,
            )
            yolo_vlm = run_mode(
                sampled=sampled,
                detector=detector,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
                resize_width=args.resize_width,
                min_alert_interval_sec=args.min_alert_interval_sec,
                consecutive_positive_frames=args.consecutive_positive_frames,
                vlm=vlm,
            )

            per_video = {
                "video_name": video_path.name,
                "video_path": str(video_path),
                "source_fps": source_fps,
                "effective_fps": args.target_fps,
                "resize_width": args.resize_width,
                "decoder": decoder,
                "yolo_model_name": Path(args.yolo_weights).name,
                "vlm_model_name": Path(args.vlm_model).name if "/" not in args.vlm_model else args.vlm_model.split("/")[-1],
                "yolo_only": yolo_only,
                "yolo_smolvlm": yolo_vlm,
            }
            all_results[video_path.name] = per_video

            for mode_name, result in (("YOLO-only", yolo_only), ("YOLO + SmolVLM", yolo_vlm)):
                rows.append(
                    {
                        "video_name": video_path.name,
                        "mode": mode_name,
                        "yolo_model_name": Path(args.yolo_weights).name,
                        "vlm_model_name": "-" if mode_name == "YOLO-only" else args.vlm_model,
                        "decoder": decoder,
                        "frames_seen": result["frames_seen"],
                        "raw_positive_frames": result["raw_positive_frames"],
                        "vlm_positive_frames": "-" if result["vlm_positive_frames"] is None else result["vlm_positive_frames"],
                        "validated_positive_frames": result["validated_positive_frames"],
                        "alerts_triggered": result["alerts_triggered"],
                        "first_alert_sec": "-" if result["first_alert_sec"] is None else round(result["first_alert_sec"], 3),
                        "avg_processing_latency_ms_per_frame": result["avg_processing_latency_ms_per_frame"],
                        "processing_fps": result["processing_fps"] or 0.0,
                    }
                )
            flush_outputs()
        except Exception as exc:  # noqa: BLE001
            failures.append({"video_name": video_path.name, "error": str(exc)})
            flush_outputs()
            print(f"Failed on {video_path.name}: {exc}", flush=True)

    summary = {
        "num_videos": len(video_paths),
        "output_dir": str(output_dir),
        "csv": str(output_dir / "fireclips_batch_results.csv"),
        "markdown": str(output_dir / "fireclips_batch_results.md"),
        "failures": failures,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
