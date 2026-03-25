from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fire_e2e.config import load_config


class ConfigValidationTest(unittest.TestCase):
    def test_load_config_rejects_tau_mod_greater_than_tau_init(self) -> None:
        config_text = """
source:
  input: 0
models:
  yolo_weights: "weights/yolov8s_fire_smoke.pt"
  yolo_classes: ["fire", "smoke"]
  florence_model: "microsoft/Florence-2-base"
thresholds:
  tau_init: 0.3
  tau_mod: 0.55
vlm:
  prompt: "Is there smoke or fire in this frame? Answer yes or no."
  yes_tokens: ["yes", "smoke", "fire"]
alert:
  output_log: "outputs/alerts.jsonl"
  alert_frames_dir: "outputs/alerts"
display:
  show_window: false
runtime:
  record_output: false
  output_video: "outputs/test.mp4"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "bad.yaml"
            cfg_path.write_text(config_text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(cfg_path)


if __name__ == "__main__":
    unittest.main()
