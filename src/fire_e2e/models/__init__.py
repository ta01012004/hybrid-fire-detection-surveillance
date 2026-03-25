from dataclasses import dataclass

from .types import Detection

try:  # Optional at import time for lightweight unit tests.
    from .florence_vlm import FlorenceVLM, VLMResult
except Exception:  # pragma: no cover - fallback for environments without heavy deps
    FlorenceVLM = None  # type: ignore[assignment]

    @dataclass
    class VLMResult:  # type: ignore[no-redef]
        answer: str
        detects_fire_or_smoke: bool

try:  # Optional at import time for lightweight unit tests.
    from .moondream_vlm import MoondreamVLM
except Exception:  # pragma: no cover - fallback for environments without heavy deps
    MoondreamVLM = None  # type: ignore[assignment]

try:  # Optional at import time for lightweight unit tests.
    from .smolvlm_vlm import SmolVLM
except Exception:  # pragma: no cover - fallback for environments without heavy deps
    SmolVLM = None  # type: ignore[assignment]

try:  # Optional at import time for lightweight unit tests.
    from .yolo_detector import YoloDetector
except Exception:  # pragma: no cover - fallback for environments without heavy deps
    YoloDetector = None  # type: ignore[assignment]

__all__ = ["FlorenceVLM", "MoondreamVLM", "SmolVLM", "VLMResult", "Detection", "YoloDetector"]
