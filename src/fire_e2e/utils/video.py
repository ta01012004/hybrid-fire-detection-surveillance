from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from fire_e2e.models import Detection


def open_capture(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    return cv2.VideoCapture(source)


def maybe_resize(frame: np.ndarray, width: int | None) -> np.ndarray:
    if width is None:
        return frame
    h, w = frame.shape[:2]
    if w == width:
        return frame
    scale = width / float(w)
    out_h = int(round(h * scale))
    return cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_LINEAR)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    draw_scores: bool = True,
) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(out, p1, p2, (0, 0, 255), 2)
        label = det.label
        if draw_scores:
            label = f"{label}:{det.confidence:.2f}"
        cv2.putText(
            out,
            label,
            (p1[0], max(15, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def put_status_text(
    frame: np.ndarray,
    tau_pred: float,
    vlm_answer: str,
    vlm_positive: bool,
    alert: bool,
) -> np.ndarray:
    out = frame.copy()
    color = (0, 255, 0) if not alert else (0, 0, 255)
    status = "ALERT" if alert else "NORMAL"
    cv2.putText(out, f"Status: {status}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.putText(out, f"tau_pred={tau_pred:.2f}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(
        out,
        f"vlm_positive={int(vlm_positive)} answer={vlm_answer[:90]}",
        (12, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return out


def build_video_writer(path: str, fps: float, frame_shape: tuple[int, int, int]) -> cv2.VideoWriter:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frame_shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))
