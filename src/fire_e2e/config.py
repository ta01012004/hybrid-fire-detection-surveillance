from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SourceConfig:
    input: int | str
    frame_skip: int = 0
    resize_width: int | None = None


@dataclass
class ModelsConfig:
    yolo_weights: str
    yolo_classes: list[str]
    florence_model: str
    vlm_type: str = "florence"   # "florence" | "moondream"
    device: str = "cuda"
    dtype: str = "float16"
    local_files_only: bool = False


@dataclass
class ThresholdsConfig:
    tau_init: float = 0.5
    tau_mod: float = 0.3
    iou_threshold: float = 0.5
    min_alert_interval_sec: int = 10
    consecutive_positive_frames: int = 1


@dataclass
class VLMConfig:
    prompt: str
    yes_tokens: list[str]


@dataclass
class AlertConfig:
    output_log: str
    save_alert_frames: bool = True
    alert_frames_dir: str = "outputs/alerts"


@dataclass
class DisplayConfig:
    show_window: bool = True
    window_name: str = "Fire E2E Detection"
    draw_scores: bool = True


@dataclass
class RuntimeConfig:
    system_name: str = "V1"
    output_video: str = "outputs/inference.mp4"
    record_output: bool = True
    max_frames: int = -1


@dataclass
class AppConfig:
    source: SourceConfig
    models: ModelsConfig
    thresholds: ThresholdsConfig
    vlm: VLMConfig
    alert: AlertConfig
    display: DisplayConfig
    runtime: RuntimeConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _is_url(s: str) -> bool:
    return s.startswith("rtsp://") or s.startswith("http://") or s.startswith("https://")


def _resolve_path_like(value: str, base_dir: Path) -> str:
    p = Path(value)
    if p.is_absolute():
        return str(p)
    candidates = [
        base_dir / p,
        Path.cwd() / p,
        base_dir.parent / p,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())
    return str((Path.cwd() / p).resolve())


def _validate_threshold_pair(tau_init: float, tau_mod: float) -> None:
    if tau_mod > tau_init:
        raise ValueError(
            f"Invalid thresholds: tau_mod ({tau_mod}) must be <= tau_init ({tau_init})."
        )


def load_config(path: str | Path) -> AppConfig:
    cfg_path = Path(path).resolve()
    base_dir = cfg_path.parent
    raw = _read_yaml(cfg_path)

    # Resolve filesystem paths relative to config location for stable execution
    # regardless of current working directory.
    src_input = raw["source"].get("input")
    if isinstance(src_input, str) and not src_input.isdigit() and not _is_url(src_input):
        raw["source"]["input"] = _resolve_path_like(src_input, base_dir)

    raw["models"]["yolo_weights"] = _resolve_path_like(raw["models"]["yolo_weights"], base_dir)
    raw["alert"]["output_log"] = _resolve_path_like(raw["alert"]["output_log"], base_dir)
    raw["alert"]["alert_frames_dir"] = _resolve_path_like(raw["alert"]["alert_frames_dir"], base_dir)
    raw["runtime"]["output_video"] = _resolve_path_like(raw["runtime"]["output_video"], base_dir)

    thresholds = ThresholdsConfig(**raw["thresholds"])
    _validate_threshold_pair(tau_init=thresholds.tau_init, tau_mod=thresholds.tau_mod)

    return AppConfig(
        source=SourceConfig(**raw["source"]),
        models=ModelsConfig(**raw["models"]),
        thresholds=thresholds,
        vlm=VLMConfig(**raw["vlm"]),
        alert=AlertConfig(**raw["alert"]),
        display=DisplayConfig(**raw["display"]),
        runtime=RuntimeConfig(**raw["runtime"]),
    )
