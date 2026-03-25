# Fire E2E: YOLO + Florence2

This project implements the end-to-end fire/smoke detection framework described in `kim25a.pdf`.

## What is implemented

- Domain training pipeline for YOLO fire/smoke detection
- Realtime inference pipeline integrating YOLO and Florence2 VLM with dynamic threshold logic
- Per-image binary metric evaluation (Appendix B.2 style)
- Synthetic fire/smoke data generation pipeline (Appendix A.1 style) with:
  - vehicle localization
  - random irregular mask synthesis
  - SD inpainting + ControlNet edge conditioning
  - Poisson blending
- Alert sink that logs and stores alert frames

## Project layout

- `src/fire_e2e/config.py`: config schema + yaml loader
- `src/fire_e2e/models/`: YOLO and Florence2 wrappers
- `src/fire_e2e/pipeline/e2e.py`: Algorithm C.4 realtime loop
- `src/fire_e2e/evaluation/metrics.py`: IoU, per-image binary TP/FP/FN/TN, PR, AP
- `src/fire_e2e/data/synthetic_generator.py`: synthetic data pipeline
- `scripts/train_yolo.py`: train YOLO
- `scripts/infer_realtime.py`: run realtime E2E
- `scripts/evaluate_binary.py`: evaluate binary metrics
- `scripts/generate_synthetic.py`: generate synthetic dataset

## Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
# If your project path contains non-ASCII characters (e.g. "mới"),
# editable install can fail on Windows due to setuptools encoding.
# Use normal install instead:
pip install .
```

## 1) Train YOLO

Prepare YOLO dataset YAML similar to `configs/yolo_data_example.yaml`.

```bash
python scripts/train_yolo.py \
  --data configs/yolo_data_example.yaml \
  --model yolov8s.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
```

## 2) Realtime inference (YOLO + Florence2)

Edit `configs/default.yaml`:
- `source.input`: webcam index, video path, or RTSP URL
- `models.yolo_weights`: trained checkpoint path
- `models.florence_model`: Florence2 model id
- `runtime.system_name`: `V1` for the original full-frame VLM gate, `V2` for the new logic:
  YOLO scans at `tau_mod`, high-confidence boxes alert immediately, and only ambiguous boxes wake the VLM

Run:

```bash
python scripts/infer_realtime.py --config configs/default.yaml
```

To use the new algorithm directly:

```bash
python scripts/infer_realtime.py --config configs/default_v2.yaml
```

Press `q` to stop if display window is enabled.

## 3) Evaluate per-image binary metrics

Use dataset images + YOLO labels (`.txt`) and your trained YOLO weights:

```bash
python scripts/evaluate_binary.py \
  --images-dir data/fire_smoke/images/test \
  --labels-dir data/fire_smoke/labels/test \
  --weights weights/yolov8s_fire_smoke.pt \
  --class-names fire smoke \
  --tau-pred 0.3 \
  --tau-iou 0.5 \
  --save-json outputs/eval_binary.json
```

## 4) Generate synthetic fire/smoke images

```bash
python scripts/generate_synthetic.py \
  --input-dir data/parking_clean \
  --output-dir data/parking_synth \
  --prompt "car on fire with thick smoke, realistic CCTV scene" \
  --inpaint-model-id runwayml/stable-diffusion-inpainting \
  --controlnet-model-id lllyasviel/sd-controlnet-canny \
  --detector-weights yolov8s.pt
```

Outputs:
- synthesized images at `output-dir`
- masks at `output-dir/masks`
- generation status at `output-dir/manifest.json`

## Notes

- Florence2 and SD pipelines are heavy; use GPU for realtime or larger batches.
- The implementation follows the paper algorithm and metric definitions, but final production setup still needs calibration for each CCTV site.
- For deployment, add queueing/retry/notification channels (email/SMS/webhook) around the alert sink.
- `scripts/export_compare_video.py`, `scripts/batch_test_fireclips.py`, and `scripts/evaluate_vlm_gate.py`
  also support `V1` and `V2` through the `system_name` setting or CLI flag.
