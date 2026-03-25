from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from fire_e2e.config import AppConfig
from fire_e2e.models import FlorenceVLM, MoondreamVLM, SmolVLM, YoloDetector
from fire_e2e.pipeline.decision import (
    compute_tau,
    decide_alert,
    decide_alert_v2,
    select_effective_detections_v2,
)
from fire_e2e.utils import AlertSink
from fire_e2e.utils.video import (
    build_video_writer,
    draw_detections,
    maybe_resize,
    open_capture,
    put_status_text,
)


@dataclass
class RunStats:
    frames_seen: int
    alerts_triggered: int
    elapsed_sec: float


def _is_image_input(source: int | str) -> bool:
    if not isinstance(source, str):
        return False
    ext = Path(source).suffix.lower()
    return ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_realtime_pipeline(cfg: AppConfig) -> RunStats:
    if YoloDetector is None or FlorenceVLM is None:
        raise RuntimeError(
            "Model dependencies are missing. Install requirements and ensure ultralytics/transformers/torch are available."
        )

    detector = YoloDetector(
        weights_path=cfg.models.yolo_weights,
        target_labels=cfg.models.yolo_classes,
    )

    # Select VLM based on vlm_type in config (default: florence)
    vlm_type = getattr(cfg.models, "vlm_type", "florence").lower()
    if vlm_type == "moondream":
        if MoondreamVLM is None:
            raise RuntimeError(
                "MoondreamVLM not available. Install: pip install transformers torch pillow."
            )
        vlm = MoondreamVLM(
            model_name=cfg.models.florence_model,  # reuse same config key
            device=cfg.models.device,
            dtype=cfg.models.dtype,
            yes_tokens=cfg.vlm.yes_tokens,
            local_files_only=cfg.models.local_files_only,
        )
    elif vlm_type == "smolvlm":
        if SmolVLM is None:
            raise RuntimeError(
                "SmolVLM not available. Install: pip install transformers torch pillow."
            )
        vlm = SmolVLM(
            model_name=cfg.models.florence_model,
            device=cfg.models.device,
            dtype=cfg.models.dtype,
            yes_tokens=cfg.vlm.yes_tokens,
            local_files_only=cfg.models.local_files_only,
        )
    else:
        if FlorenceVLM is None:
            raise RuntimeError(
                "FlorenceVLM not available. Install requirements and ensure transformers/torch are installed."
            )
        vlm = FlorenceVLM(
            model_name=cfg.models.florence_model,
            device=cfg.models.device,
            dtype=cfg.models.dtype,
            yes_tokens=cfg.vlm.yes_tokens,
            local_files_only=cfg.models.local_files_only,
        )
    alert_sink = AlertSink(
        log_path=cfg.alert.output_log,
        save_frames=cfg.alert.save_alert_frames,
        frames_dir=cfg.alert.alert_frames_dir,
    )

    video_writer = None

    frame_idx = 0
    alerts = 0
    last_alert_time = 0.0
    positive_streak = 0
    t0 = time.time()
    system_name = getattr(cfg.runtime, "system_name", "V1").upper()

    def process_frame(frame):
        nonlocal frame_idx, alerts, last_alert_time, video_writer, positive_streak
        frame = maybe_resize(frame, cfg.source.resize_width)
        vlm_answer = ""

        if system_name == "V2":
            detections = detector.predict(frame, conf=cfg.thresholds.tau_mod)
            decision = decide_alert_v2(
                detections,
                tau_init=cfg.thresholds.tau_init,
                tau_mod=cfg.thresholds.tau_mod,
            )
            if decision.should_query_vlm:
                vlm_result = vlm.infer_fire_or_smoke(frame, cfg.vlm.prompt)
                vlm_answer = vlm_result.answer
                decision = decide_alert_v2(
                    detections,
                    tau_init=cfg.thresholds.tau_init,
                    tau_mod=cfg.thresholds.tau_mod,
                    vlm_result=vlm_result,
                )
            elif decision.decision_source == "high_conf_yolo":
                vlm_answer = "skipped (high-conf YOLO)"
            tau_pred = decision.tau_pred
            effective_detections = select_effective_detections_v2(
                detections,
                decision=decision,
                tau_init=cfg.thresholds.tau_init,
                tau_mod=cfg.thresholds.tau_mod,
            )
        else:
            vlm_result = vlm.infer_fire_or_smoke(frame, cfg.vlm.prompt)
            vlm_answer = vlm_result.answer
            tau_pred = compute_tau(vlm_result, cfg.thresholds.tau_init, cfg.thresholds.tau_mod)
            detections = detector.predict(frame, conf=tau_pred)
            decision = decide_alert(vlm_result, detections, tau_pred=tau_pred)
            effective_detections = detections

        if decision.validated_alert:
            positive_streak += 1
        else:
            positive_streak = 0

        confirmed_alert = decision.validated_alert and (
            positive_streak >= max(1, cfg.thresholds.consecutive_positive_frames)
        )

        now = time.time()
        if confirmed_alert and (now - last_alert_time) >= cfg.thresholds.min_alert_interval_sec:
            alert_sink.emit(
                frame_index=frame_idx,
                tau_pred=tau_pred,
                vlm_answer=vlm_answer,
                detections=effective_detections,
                frame_bgr=frame,
            )
            alerts += 1
            last_alert_time = now

        vis = draw_detections(frame, effective_detections, draw_scores=cfg.display.draw_scores)
        vis = put_status_text(
            vis,
            tau_pred=tau_pred,
            vlm_answer=vlm_answer,
            vlm_positive=bool(decision.vlm_positive),
            alert=confirmed_alert,
        )

        return vis

    if _is_image_input(cfg.source.input):
        frame = cv2.imread(str(cfg.source.input))
        if frame is None:
            raise RuntimeError(f"Cannot read image source: {cfg.source.input}")
        vis = process_frame(frame)
        if cfg.runtime.record_output:
            Path(cfg.runtime.output_video).parent.mkdir(parents=True, exist_ok=True)
            out_img = str(Path(cfg.runtime.output_video).with_suffix(".jpg"))
            cv2.imwrite(out_img, vis)
        if cfg.display.show_window:
            cv2.imshow(cfg.display.window_name, vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        frame_idx = 1
    else:
        cap = open_capture(cfg.source.input)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {cfg.source.input}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0
        write_fps = fps / float(cfg.source.frame_skip + 1)
        if write_fps <= 0:
            write_fps = fps

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if cfg.source.frame_skip > 0 and (frame_idx % (cfg.source.frame_skip + 1)) != 0:
                    frame_idx += 1
                    continue

                vis = process_frame(frame)

                if cfg.runtime.record_output:
                    if video_writer is None:
                        video_writer = build_video_writer(cfg.runtime.output_video, write_fps, vis.shape)
                    video_writer.write(vis)

                if cfg.display.show_window:
                    cv2.imshow(cfg.display.window_name, vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1
                if cfg.runtime.max_frames > 0 and frame_idx >= cfg.runtime.max_frames:
                    break
        finally:
            cap.release()
            if video_writer is not None:
                video_writer.release()
            if cfg.display.show_window:
                cv2.destroyAllWindows()

    return RunStats(
        frames_seen=frame_idx,
        alerts_triggered=alerts,
        elapsed_sec=time.time() - t0,
    )
