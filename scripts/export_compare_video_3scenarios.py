from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import imageio
import numpy as np

from fire_e2e.models import SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import decide_alert_v2, select_effective_detections_v2
from fire_e2e.utils.video import build_video_writer, draw_detections, maybe_resize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a three-scenario comparison video.")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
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
    parser.add_argument(
        "--prompt",
        type=str,
        default="Is there fire or smoke visible in this image? Answer yes or no.",
    )
    return parser.parse_args()


def format_tau_label(value: float) -> str:
    text = f"{value:.2f}"
    text = text.rstrip("0").rstrip(".")
    return text if "." in text else f"{text}.0"


def format_tau_key(value: float) -> str:
    return f"{value:.2f}".replace(".", "_")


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


def render_header(width: int, video_name: str, tau_init: float, tau_mod: float) -> np.ndarray:
    header = np.zeros((84, width, 3), dtype=np.uint8)
    header[:] = (28, 28, 28)
    cv2.putText(header, f"Three-scenario comparison: {video_name}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        header,
        (
            f"Scenario 1: YOLO {format_tau_label(tau_init)}   |   "
            f"Scenario 2: YOLO {format_tau_label(tau_mod)}   |   "
            f"Scenario 3: YOLO {format_tau_label(tau_mod)} + VLM gate"
        ),
        (18, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (120, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return header


def render_state_panel(
    width: int,
    *,
    title: str,
    subtitle: str,
    tau_pred: float,
    yolo_positive: bool,
    validated_frame: bool,
    alert_emitted: bool,
    cooldown_remaining_sec: float,
    decision_source: str,
    vlm_positive: bool | None = None,
    vlm_answer: str = "",
) -> np.ndarray:
    panel_h = 154
    out = np.zeros((panel_h, width, 3), dtype=np.uint8)
    out[:] = (18, 18, 18)
    cv2.line(out, (0, 0), (width, 0), (70, 70, 70), 2)
    cv2.putText(out, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1, cv2.LINE_AA)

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
        f"tau={tau_pred:.2f}",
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

    cv2.putText(out, headline, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, headline_color, 2, cv2.LINE_AA)
    for idx, line in enumerate(lines):
        y = 104 + idx * 18
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)

    if vlm_positive is not None:
        answer = vlm_answer.replace("\n", " ").strip()
        if len(answer) > 65:
            answer = answer[:62] + "..."
        cv2.putText(out, f"VLM answer: {answer}", (12, panel_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)
    return out


def init_stats(frames_seen: int, with_vlm: bool) -> dict:
    return {
        "frames_seen": frames_seen,
        "raw_positive_frames": 0,
        "vlm_positive_frames": 0 if with_vlm else None,
        "vlm_queried_frames": 0 if with_vlm else None,
        "validated_positive_frames": 0,
        "alerts_triggered": 0,
        "first_alert_sec": None,
        "alerts": [],
    }


def finalize_stats(stats: dict, elapsed_sec: float) -> dict:
    frames_seen = stats["frames_seen"]
    return {
        "frames_seen": frames_seen,
        "raw_positive_frames": stats["raw_positive_frames"],
        "vlm_positive_frames": stats["vlm_positive_frames"],
        "vlm_queried_frames": stats["vlm_queried_frames"],
        "validated_positive_frames": stats["validated_positive_frames"],
        "alerts_triggered": stats["alerts_triggered"],
        "first_alert_sec": stats["first_alert_sec"],
        "avg_processing_latency_ms_per_frame": (elapsed_sec / frames_seen * 1000.0) if frames_seen else 0.0,
        "processing_fps": (frames_seen / elapsed_sec) if elapsed_sec > 0 else 0.0,
        "alerts": stats["alerts"],
    }


def main() -> None:
    args = parse_args()
    video_path = Path(args.video).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tau_init_label = format_tau_label(args.tau_init)
    tau_mod_label = format_tau_label(args.tau_mod)
    tau_init_key = format_tau_key(args.tau_init)
    tau_mod_key = format_tau_key(args.tau_mod)
    sampled, source_fps, decoder = load_video_frames(video_path, args.target_fps)
    detector = YoloDetector(str(Path(args.yolo_weights).resolve()), target_labels={"fire", "smoke"})
    vlm = SmolVLM(
        model_name=args.vlm_model,
        device=args.device,
        dtype=args.dtype,
        yes_tokens=["yes", "fire", "smoke"],
        local_files_only=False,
    )

    stats_s1 = init_stats(len(sampled), with_vlm=False)
    stats_s2 = init_stats(len(sampled), with_vlm=False)
    stats_s3 = init_stats(len(sampled), with_vlm=True)
    streaks = {"s1": 0, "s2": 0, "s3": 0}
    last_alert = {"s1": -1e9, "s2": -1e9, "s3": -1e9}
    elapsed = {"s1": 0.0, "s2": 0.0, "s3": 0.0}
    writer = None
    header = None

    for src_idx, sec, frame in sampled:
        frame = maybe_resize(frame, args.resize_width)

        t0 = time.perf_counter()
        det_s1 = detector.predict(frame, conf=args.tau_init)
        elapsed["s1"] += time.perf_counter() - t0

        t1 = time.perf_counter()
        det_s2 = detector.predict(frame, conf=args.tau_mod)
        elapsed["s2"] += time.perf_counter() - t1

        t2 = time.perf_counter()
        det_s3_raw = detector.predict(frame, conf=args.tau_mod)
        decision_s3 = decide_alert_v2(det_s3_raw, tau_init=args.tau_init, tau_mod=args.tau_mod)
        vlm_answer = ""
        if decision_s3.should_query_vlm:
            stats_s3["vlm_queried_frames"] += 1
            vlm_result = vlm.infer_fire_or_smoke(frame, args.prompt)
            vlm_answer = vlm_result.answer
            decision_s3 = decide_alert_v2(
                det_s3_raw,
                tau_init=args.tau_init,
                tau_mod=args.tau_mod,
                vlm_result=vlm_result,
            )
        elif decision_s3.decision_source == "high_conf_yolo":
            vlm_answer = "skipped (high-conf YOLO)"
        else:
            vlm_answer = "skipped (no ambiguous box)"
        det_s3 = select_effective_detections_v2(
            det_s3_raw,
            decision=decision_s3,
            tau_init=args.tau_init,
            tau_mod=args.tau_mod,
        )
        elapsed["s3"] += time.perf_counter() - t2

        scenarios = [
            ("s1", stats_s1, det_s1, bool(det_s1), args.tau_init, None, "", f"baseline_tau_{tau_init_key}"),
            ("s2", stats_s2, det_s2, bool(det_s2), args.tau_mod, None, "", f"baseline_tau_{tau_mod_key}"),
            (
                "s3",
                stats_s3,
                det_s3,
                decision_s3.validated_alert,
                args.tau_mod,
                decision_s3.vlm_positive,
                vlm_answer,
                decision_s3.decision_source,
            ),
        ]

        panels: list[np.ndarray] = []
        for key, stats, detections, validated_frame, tau_pred, vlm_positive, answer, decision_source in scenarios:
            raw_detected = detections if key != "s3" else det_s3_raw
            if raw_detected:
                stats["raw_positive_frames"] += 1
            if vlm_positive:
                stats["vlm_positive_frames"] += 1
            if validated_frame:
                stats["validated_positive_frames"] += 1
                streaks[key] += 1
            else:
                streaks[key] = 0

            confirmed = validated_frame and streaks[key] >= args.consecutive_positive_frames
            cooldown_remaining = max(0.0, args.min_alert_interval_sec - (sec - last_alert[key]))
            alert_emitted = False
            if confirmed and cooldown_remaining <= 1e-9:
                stats["alerts"].append(
                    {
                        "source_frame_index": src_idx,
                        "time_sec": sec,
                        "tau_pred": tau_pred,
                        "detection_count": len(detections),
                        "vlm_positive": vlm_positive,
                        "vlm_answer": answer,
                        "decision_source": decision_source,
                    }
                )
                last_alert[key] = sec
                stats["alerts_triggered"] += 1
                alert_emitted = True
                if stats["first_alert_sec"] is None:
                    stats["first_alert_sec"] = sec

            vis = draw_detections(frame, detections, draw_scores=True)
            if key == "s1":
                title = f"Scenario 1: YOLO {tau_init_label}"
                subtitle = f"t={sec:.2f}s  raw={stats['raw_positive_frames']}  alerts={stats['alerts_triggered']}"
            elif key == "s2":
                title = f"Scenario 2: YOLO {tau_mod_label}"
                subtitle = f"t={sec:.2f}s  raw={stats['raw_positive_frames']}  alerts={stats['alerts_triggered']}"
            else:
                title = f"Scenario 3: YOLO {tau_mod_label} + VLM"
                subtitle = (
                    f"t={sec:.2f}s  raw={stats['raw_positive_frames']}  "
                    f"vlm={stats['vlm_positive_frames']}  alerts={stats['alerts_triggered']}"
                )
            panel = render_state_panel(
                vis.shape[1],
                title=title,
                subtitle=subtitle,
                tau_pred=tau_pred,
                yolo_positive=bool(detections),
                validated_frame=confirmed,
                alert_emitted=alert_emitted,
                cooldown_remaining_sec=cooldown_remaining,
                decision_source=decision_source,
                vlm_positive=vlm_positive,
                vlm_answer=answer,
            )
            panels.append(cv2.vconcat([vis, panel]))

        combined = cv2.hconcat(panels)
        if header is None:
            header = render_header(combined.shape[1], video_path.name, args.tau_init, args.tau_mod)
        canvas = cv2.vconcat([header, combined])
        if writer is None:
            writer = build_video_writer(str(output_dir / "comparison_3scenarios.mp4"), args.target_fps, canvas.shape)
        writer.write(canvas)

    if writer is not None:
        writer.release()

    result = {
        "video_name": video_path.name,
        "video_path": str(video_path),
        "decoder": decoder,
        "source_fps": source_fps,
        "effective_fps": args.target_fps,
        f"scenario_1_yolo_tau_{tau_init_key}": finalize_stats(stats_s1, elapsed["s1"]),
        f"scenario_2_yolo_tau_{tau_mod_key}": finalize_stats(stats_s2, elapsed["s2"]),
        "scenario_3_yolo_vlm_v2": finalize_stats(stats_s3, elapsed["s3"]),
    }
    (output_dir / "comparison_3scenarios_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()




