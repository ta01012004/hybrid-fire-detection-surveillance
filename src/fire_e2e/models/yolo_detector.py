from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from ultralytics import YOLO

from .types import Detection


class YoloDetector:
    def __init__(self, weights_path: str, target_labels: Iterable[str] | None = None):
        resolved = self._resolve_weights_path(weights_path)
        self.model = YOLO(str(resolved))
        self.target_labels = {s.lower() for s in (target_labels or [])}

    @staticmethod
    def _resolve_weights_path(weights_path: str) -> Path:
        p = Path(weights_path).expanduser()
        if p.exists():
            return p.resolve()

        # Common fallback when config points to yolov8s_fire_smoke.pt
        # but only the downloaded pretrained yolov8n.pt is present.
        if p.name == "yolov8s_fire_smoke.pt":
            alt = p.with_name("yolov8n.pt")
            if alt.exists():
                return alt.resolve()

        raise FileNotFoundError(
            f"YOLO weights not found: {p}. "
            f"Expected file at this path or fallback file: {p.with_name('yolov8n.pt')}"
        )

    def predict(self, frame_bgr: np.ndarray, conf: float) -> list[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            conf=conf,
            verbose=False,
            save=False,
        )
        if not results:
            return []

        names = results[0].names
        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: list[Detection] = []
        for i in range(len(boxes)):
            cls_idx = int(boxes.cls[i].item())
            label = str(names.get(cls_idx, str(cls_idx))).lower()
            if self.target_labels and label not in self.target_labels:
                continue

            conf_score = float(boxes.conf[i].item())
            xyxy_array = boxes.xyxy[i].tolist()
            xyxy = (
                float(xyxy_array[0]),
                float(xyxy_array[1]),
                float(xyxy_array[2]),
                float(xyxy_array[3]),
            )
            detections.append(Detection(label=label, confidence=conf_score, xyxy=xyxy))
        return detections
