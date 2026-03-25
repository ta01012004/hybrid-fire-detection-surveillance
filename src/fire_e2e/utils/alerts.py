from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from fire_e2e.models import Detection


@dataclass
class AlertEvent:
    frame_index: int
    timestamp: float
    tau_pred: float
    vlm_answer: str
    detections: list[dict]


class AlertSink:
    def __init__(self, log_path: str, save_frames: bool, frames_dir: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        self.frames_dir = Path(frames_dir)
        if self.save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        frame_index: int,
        tau_pred: float,
        vlm_answer: str,
        detections: list[Detection],
        frame_bgr: np.ndarray,
    ) -> None:
        event = AlertEvent(
            frame_index=frame_index,
            timestamp=time.time(),
            tau_pred=tau_pred,
            vlm_answer=vlm_answer,
            detections=[asdict(det) for det in detections],
        )
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event), ensure_ascii=True) + "\n")

        if self.save_frames:
            out_path = self.frames_dir / f"alert_{frame_index:08d}.jpg"
            cv2.imwrite(str(out_path), frame_bgr)
