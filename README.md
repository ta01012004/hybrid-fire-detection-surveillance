# Hybrid Fire Detection for Surveillance

Hybrid fire/smoke detection pipeline for CCTV surveillance using a fast YOLO detector and a VLM verification stage.

## Overview

This repository contains the core implementation used in our capstone project on early fire detection in surveillance environments.

The system follows a two-stage design:

- Stage 1: a lightweight YOLO detector scans each frame and proposes fire/smoke candidates.
- Stage 2: a VLM checks ambiguous cases to reduce false alarms.
- Decision logic: a dual-threshold gate decides when to alert immediately and when to request semantic verification.

The current codebase supports:

- YOLO-based training and realtime inference
- VLM backends including SmolVLM, Florence2, and Moondream
- binary image-level evaluation
- YOLO-only vs YOLO+VLM comparison scripts
- synthetic fire/smoke data generation utilities

## Project Highlights

- Designed for practical CCTV deployment under limited hardware
- Supports the V2 gate:
  YOLO scans at `tau_mod`, high-confidence detections alert directly, and ambiguous detections are verified by the VLM
- Includes experiment scripts for image datasets and real-world video clips
- Includes the final capstone report in PDF form

## Lightweight Visual Examples

Qualitative examples used during analysis:

![Triptych qualitative example](assets/preview/vlm_helpful_triptych.png)

Hard-negative example where background noise can confuse a pure detector:

![Hard negative example](assets/preview/hard_negative_example.png)

## Repository Structure

- `src/fire_e2e/`: core package
- `src/fire_e2e/pipeline/`: realtime decision logic and end-to-end loop
- `src/fire_e2e/models/`: YOLO and VLM wrappers
- `src/fire_e2e/evaluation/`: metrics and evaluation helpers
- `scripts/`: training, inference, evaluation, and export scripts
- `configs/`: ready-to-use YAML configs
- `tests/`: unit tests for config, decision logic, and metrics
- `docs/`: lightweight experiment notes and markdown reports

## Quick Start

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install .
```

Run realtime inference:

```bash
python scripts/infer_realtime.py --config configs/default_v2.yaml
```

Train YOLO:

```bash
python scripts/train_yolo.py \
  --data configs/yolo_data_example.yaml \
  --model yolov8s.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
```

Evaluate binary metrics:

```bash
python scripts/evaluate_binary.py \
  --images-dir data/fire_smoke/images/test \
  --labels-dir data/fire_smoke/labels/test \
  --weights weights/yolov8s_fire_smoke.pt \
  --class-names fire smoke \
  --tau-pred 0.3 \
  --tau-iou 0.5
```

## Main Models Used in Experiments

- Detector: YOLO11n and YOLOv8-style checkpoints
- VLM: `HuggingFaceTB/SmolVLM-500M-Instruct`

## Included Report

The final capstone report is included here:

- `NguyenTienMinh_PhamTuanAnh_NguyenVuPhungAnh_BC_final_DACN.pdf`

## Notes

- Large datasets, trained weights, runtime outputs, and local experiment artifacts are intentionally excluded from GitHub.
- This public repository focuses on the most important reproducible parts of the project: code, configs, tests, docs, and the final report.
