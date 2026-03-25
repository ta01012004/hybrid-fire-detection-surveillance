from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import imageio
import numpy as np

from fire_e2e.models import SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import (
    compute_tau,
    decide_alert,
    decide_alert_v2,
    select_effective_detections_v2,
)
from fire_e2e.utils.video import build_video_writer, draw_detections, maybe_resize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a side-by-side YOLO-only vs YOLO+VLM comparison video.")
    parser.add_argument("--video", type=str, required=True, help="Input video path.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for outputs.")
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
    parser.add_argument("--system-name", type=str, default="V2")
    parser.add_argument("--export-individual-videos", action="store_true")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Is there fire or smoke visible in this image? Answer yes or no.",
    )
    return parser.parse_args()


def load_video_frames(video_path: Path, target_fps: float) -> tuple[list[tuple[int, float, np.ndarray]], float, str]:
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        source_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
        sampled: list[tuple[int, float, np.ndarray]] = []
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
            return sampled, float(source_fps), "opencv"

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


def render_header(width: int, system_name: str, video_name: str, source_fps: float, effective_fps: float) -> np.ndarray:
    header = np.zeros((82, width, 3), dtype=np.uint8)
    header[:] = (28, 28, 28)
    cv2.putText(
        header,
        f"{system_name} realtime comparison: {video_name}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "Left: YOLO only    Right: YOLO + SmolVLM",
        (18, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (120, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return header


def render_panel_title(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (12, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    return out


def render_v2_state_panel(
    width: int,
    *,
    title: str,
    subtitle: str,
    system_name: str,
    tau_pred: float,
    yolo_positive: bool,
    validated_frame: bool,
    alert_emitted: bool,
    cooldown_remaining_sec: float,
    decision_source: str = "",
    vlm_positive: bool | None = None,
    vlm_answer: str = "",
) -> np.ndarray:
    panel_h = 154
    out = np.zeros((panel_h, width, 3), dtype=np.uint8)
    out[:] = (18, 18, 18)
    cv2.line(out, (0, 0), (width, 0), (70, 70, 70), 2)
    cv2.putText(out, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

    if alert_emitted:
        headline = "ALERT EMITTED"
        headline_color = (0, 0, 255)
    elif validated_frame:
        headline = "FRAME VALIDATED"
        headline_color = (0, 215, 255)
    else:
        headline = "NO ALERT"
        headline_color = (0, 200, 0)

    lines = [
        f"{system_name} | tau={tau_pred:.2f}",
        f"YOLO detected: {int(yolo_positive)}",
    ]
    if vlm_positive is not None:
        lines.append(f"VLM positive: {int(vlm_positive)}")
    lines.extend(
        [
            f"Validated frame: {int(validated_frame)}",
            f"Alert emitted: {int(alert_emitted)}",
            f"Decision: {decision_source}",
            f"Cooldown left: {max(0.0, cooldown_remaining_sec):.1f}s",
        ]
    )

    cv2.putText(out, headline, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.62, headline_color, 2, cv2.LINE_AA)
    for idx, line in enumerate(lines):
        y = 104 + idx * 18
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    if vlm_positive is not None:
        answer = vlm_answer.replace("\n", " ").strip()
        if len(answer) > 70:
            answer = answer[:67] + "..."
        cv2.putText(out, f"VLM answer: {answer}", (12, panel_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 255), 1, cv2.LINE_AA)

    return out


def summarize(result: dict, elapsed_sec: float) -> dict:
    frames_seen = result["frames_seen"]
    return {
        "frames_seen": frames_seen,
        "raw_positive_frames": result["raw_positive_frames"],
        "vlm_positive_frames": result["vlm_positive_frames"],
        "vlm_queried_frames": result.get("vlm_queried_frames"),
        "validated_positive_frames": result["validated_positive_frames"],
        "alerts_triggered": result["alerts_triggered"],
        "first_alert_sec": result["first_alert_sec"],
        "avg_processing_latency_ms_per_frame": (elapsed_sec / frames_seen * 1000.0) if frames_seen else 0.0,
        "processing_fps": (frames_seen / elapsed_sec) if elapsed_sec > 0 else 0.0,
        "alerts": result["alerts"],
    }


def run() -> None:
    args = parse_args()
    video_path = Path(args.video).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sampled, source_fps, decoder = load_video_frames(video_path, args.target_fps)

    detector = YoloDetector(str(Path(args.yolo_weights).resolve()), target_labels={"fire", "smoke"})
    vlm = SmolVLM(
        model_name=args.vlm_model,
        device=args.device,
        dtype=args.dtype,
        yes_tokens=["yes", "fire", "smoke"],
        local_files_only=False,
    )

    yolo_stats = {
        "frames_seen": len(sampled),
        "raw_positive_frames": 0,
        "vlm_positive_frames": None,
        "validated_positive_frames": 0,
        "alerts_triggered": 0,
        "first_alert_sec": None,
        "alerts": [],
    }
    vlm_stats = {
        "frames_seen": len(sampled),
        "raw_positive_frames": 0,
        "vlm_positive_frames": 0,
        "vlm_queried_frames": 0,
        "validated_positive_frames": 0,
        "alerts_triggered": 0,
        "first_alert_sec": None,
        "alerts": [],
    }

    yolo_streak = 0
    yolo_last_alert_time = -1e9
    vlm_streak = 0
    vlm_last_alert_time = -1e9
    yolo_elapsed = 0.0
    vlm_elapsed = 0.0
    writer = None
    yolo_writer = None
    vlm_writer = None
    header = None
    logic_version = args.system_name.upper()

    for src_idx, sec, frame in sampled:
        frame = maybe_resize(frame, args.resize_width)

        t0 = time.perf_counter()
        yolo_detections = detector.predict(frame, conf=args.tau_init)
        yolo_elapsed += time.perf_counter() - t0

        yolo_validated = len(yolo_detections) > 0
        if yolo_detections:
            yolo_stats["raw_positive_frames"] += 1
        if yolo_validated:
            yolo_stats["validated_positive_frames"] += 1
            yolo_streak += 1
        else:
            yolo_streak = 0
        yolo_confirmed = yolo_validated and yolo_streak >= args.consecutive_positive_frames
        yolo_cooldown_remaining = max(0.0, args.min_alert_interval_sec - (sec - yolo_last_alert_time))
        yolo_alert_emitted = False
        if yolo_confirmed and yolo_cooldown_remaining <= 1e-9:
            yolo_stats["alerts"].append(
                {
                    "source_frame_index": src_idx,
                    "time_sec": sec,
                    "tau_pred": args.tau_init,
                    "detection_count": len(yolo_detections),
                }
            )
            yolo_last_alert_time = sec
            yolo_stats["alerts_triggered"] += 1
            yolo_alert_emitted = True
            if yolo_stats["first_alert_sec"] is None:
                yolo_stats["first_alert_sec"] = sec

        t1 = time.perf_counter()
        if logic_version == "V2":
            vlm_detections = detector.predict(frame, conf=args.tau_mod)
            decision = decide_alert_v2(
                vlm_detections,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
            )
            vlm_answer = ""
            if decision.should_query_vlm:
                vlm_stats["vlm_queried_frames"] += 1
                vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
                vlm_answer = vlm_result.answer
                decision = decide_alert_v2(
                    vlm_detections,
                    tau_init=args.tau_init,
                    tau_mod=args.tau_mod,
                    vlm_result=vlm_result,
                )
            elif decision.decision_source == "high_conf_yolo":
                vlm_answer = "skipped (high-conf YOLO)"
            else:
                vlm_answer = "skipped (no ambiguous box)"
            tau_pred = decision.tau_pred
            effective_vlm_detections = select_effective_detections_v2(
                vlm_detections,
                decision=decision,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
            )
        else:
            vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
            vlm_answer = vlm_result.answer
            tau_pred = compute_tau(vlm_result, args.tau_init, args.tau_mod)
            vlm_detections = detector.predict(frame, conf=tau_pred)
            decision = decide_alert(vlm_result, vlm_detections, tau_pred=tau_pred)
            vlm_stats["vlm_queried_frames"] += 1
            effective_vlm_detections = vlm_detections
        vlm_elapsed += time.perf_counter() - t1

        if decision.vlm_positive:
            vlm_stats["vlm_positive_frames"] += 1
        if vlm_detections:
            vlm_stats["raw_positive_frames"] += 1
        if decision.validated_alert:
            vlm_stats["validated_positive_frames"] += 1
            vlm_streak += 1
        else:
            vlm_streak = 0
        vlm_confirmed = decision.validated_alert and vlm_streak >= args.consecutive_positive_frames
        vlm_cooldown_remaining = max(0.0, args.min_alert_interval_sec - (sec - vlm_last_alert_time))
        vlm_alert_emitted = False
        if vlm_confirmed and vlm_cooldown_remaining <= 1e-9:
            vlm_stats["alerts"].append(
                {
                    "source_frame_index": src_idx,
                    "time_sec": sec,
                    "tau_pred": tau_pred,
                    "detection_count": len(effective_vlm_detections),
                    "vlm_positive": decision.vlm_positive,
                    "vlm_answer": vlm_answer,
                    "decision_source": decision.decision_source,
                }
            )
            vlm_last_alert_time = sec
            vlm_stats["alerts_triggered"] += 1
            vlm_alert_emitted = True
            if vlm_stats["first_alert_sec"] is None:
                vlm_stats["first_alert_sec"] = sec

        yolo_vis = draw_detections(frame, yolo_detections, draw_scores=True)
        yolo_panel = render_v2_state_panel(
            yolo_vis.shape[1],
            title=f"YOLO only ({args.system_name})",
            subtitle=f"t={sec:.2f}s  raw={yolo_stats['raw_positive_frames']}  alerts={yolo_stats['alerts_triggered']}",
            system_name=args.system_name,
            tau_pred=args.tau_init,
            yolo_positive=bool(yolo_detections),
            validated_frame=yolo_confirmed,
            alert_emitted=yolo_alert_emitted,
            cooldown_remaining_sec=yolo_cooldown_remaining,
            decision_source="yolo_only",
        )
        yolo_vis = cv2.vconcat([yolo_vis, yolo_panel])

        vlm_vis = draw_detections(frame, effective_vlm_detections, draw_scores=True)
        vlm_panel = render_v2_state_panel(
            vlm_vis.shape[1],
            title=f"YOLO + SmolVLM ({args.system_name})",
            subtitle=f"t={sec:.2f}s  raw={vlm_stats['raw_positive_frames']}  vlm={vlm_stats['vlm_positive_frames']}  alerts={vlm_stats['alerts_triggered']}",
            system_name=args.system_name,
            tau_pred=tau_pred,
            yolo_positive=bool(effective_vlm_detections),
            validated_frame=vlm_confirmed,
            alert_emitted=vlm_alert_emitted,
            cooldown_remaining_sec=vlm_cooldown_remaining,
            decision_source=decision.decision_source,
            vlm_positive=decision.vlm_positive,
            vlm_answer=vlm_answer,
        )
        vlm_vis = cv2.vconcat([vlm_vis, vlm_panel])

        combined = cv2.hconcat([yolo_vis, vlm_vis])
        if header is None:
            header = render_header(combined.shape[1], args.system_name, video_path.name, source_fps, args.target_fps)
        canvas = cv2.vconcat([header, combined])

        if writer is None:
            writer = build_video_writer(str(output_dir / "comparison.mp4"), args.target_fps, canvas.shape)
        writer.write(canvas)
        if args.export_individual_videos:
            if yolo_writer is None:
                yolo_writer = build_video_writer(str(output_dir / "yolo_only.mp4"), args.target_fps, yolo_vis.shape)
            if vlm_writer is None:
                vlm_writer = build_video_writer(str(output_dir / "yolo_smolvlm.mp4"), args.target_fps, vlm_vis.shape)
            yolo_writer.write(yolo_vis)
            vlm_writer.write(vlm_vis)

    if writer is not None:
        writer.release()
    if yolo_writer is not None:
        yolo_writer.release()
    if vlm_writer is not None:
        vlm_writer.release()

    result = {
        "system_name": args.system_name,
        "video_name": video_path.name,
        "video_path": str(video_path),
        "decoder": decoder,
        "source_fps": source_fps,
        "effective_fps": args.target_fps,
        "yolo_only": summarize(yolo_stats, yolo_elapsed),
        "yolo_smolvlm": summarize(vlm_stats, vlm_elapsed),
    }
    (output_dir / "comparison_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
