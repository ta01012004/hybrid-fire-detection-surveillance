# Experiment Summary

## 1. Hardware

- GPU: `NVIDIA GeForce RTX 3050 Ti Laptop GPU`
- VRAM: `4096 MiB`
- Driver: `537.70`

## 2. Dataset Information

### 2.1 Image Training Dataset

- Name: `Roboflow DFS Fire v3`
- Source: `https://universe.roboflow.com/cv-atyqk/dfs-fire/dataset/3`
- License: `Public Domain`
- Classes: `fire`, `smoke`
- Train images: `6117` (`237,373,808 bytes`)
- Valid images: `1734` (`65,140,285 bytes`)
- Test images: `884` (`39,665,444 bytes`)

### 2.2 Video Evaluation Sets

- `fireclips`: `13` videos, total size `29,878,368 bytes`
- `smokeclips`: `20` videos processed successfully, total size `82,453,262 bytes`
- Note: `Smoke_Manavgat_Raw.avi` failed to decode in batch run and was skipped.

## 3. Selected Models

- Main YOLO baseline: `weights/yolov8s_fire_smoke.pt`
- Weaker YOLO alternative: `runs/train/yolo11n_roboflow_full_e50/weights/best.pt`
- VLM options tested: `microsoft/Florence-2-base`, `HuggingFaceTB/SmolVLM-500M-Instruct`
- Best VLM kept for later video tests: `HuggingFaceTB/SmolVLM-500M-Instruct`

## 4. Solutions Compared

- `YOLO-only`: YOLO detects fire/smoke directly and triggers alerts from YOLO detections.
- `YOLO + VLM gate`: VLM first inspects the frame semantically, adjusts the YOLO confidence threshold, then final alert is accepted only if both VLM and YOLO are positive.

## 5. Threshold Setup and How It Works

- `tau_init`: default YOLO confidence threshold.
- `tau_mod`: modified YOLO confidence threshold used only when VLM says the frame contains fire/smoke.
- `tau_pred`: actual threshold used by YOLO on a given frame.

```python
if vlm_result.detects_fire_or_smoke:
    tau_pred = tau_mod
else:
    tau_pred = tau_init

validated_alert = vlm_positive and yolo_positive
```

- Standard configs: `tau_init = 0.55`, `tau_mod = 0.40`
- PanFire rescue config: `tau_init = 0.55`, `tau_mod = 0.15`, `consecutive_positive_frames = 1`

## 6. Training and Test Setup

- Training model: `YOLO11n`
- Base checkpoint: `weights/yolo11n.pt`
- Epochs: `50`
- Image size: `640`
- Batch size: `8`
- Device: `GPU 0`
- Video test FPS: mostly `4 fps`
- Video resize width: mostly `640`
- `min_alert_interval_sec = 3.0`
- `consecutive_positive_frames = 1` or `2` depending on the experiment

## 7. Evaluation Metrics

- Image dataset: `Precision`, `Recall`, `mAP50`, `mAP50-95`, `Detection Latency`
- Video: `frames_seen`, `raw_positive_frames`, `vlm_positive_frames`, `validated_positive_frames`, `alerts_triggered`, `first_alert_sec`, `avg_processing_latency_ms_per_frame`, `processing_fps`

## 8. Real Results on Image Dataset

| Experiment | Train | Valid | Test | Epochs | Precision | Recall | mAP50 | mAP50-95 | Detection Latency (ms) | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| yolo11n_subset_1of3_e50 | 2039 | 578 | 294 | 50 | 0.5587 | 0.4611 | 0.4723 | 0.2338 | 7.53 | runs/train/yolo11n_roboflow_subset_1of3_e50/weights/best.pt |
| yolo11n_full_e50 | 6117 | 1734 | 884 | 50 | 0.6098 | 0.4988 | 0.5323 | 0.2780 | 5.43 | runs/train/yolo11n_roboflow_full_e50/weights/best.pt |

### 8.1 Image-level Gate Comparison on Dataset Test Split

| Mode | VLM | Precision | Recall | F1 | TP | FP | FN | TN | Avg Latency (ms) | VLM Positive Images |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo_trained_baseline | - | 0.9978 | 0.5918 | 0.7430 | 464 | 1 | 320 | 99 | 25.03 | - |
| yolo_plus_florence_gate | microsoft/Florence-2-base | 1.0000 | 0.2143 | 0.3529 | 168 | 0 | 616 | 100 | 319.41 | 269 |
| yolo_plus_smolvlm_gate | HuggingFaceTB/SmolVLM-500M-Instruct | 1.0000 | 0.5714 | 0.7273 | 448 | 0 | 336 | 100 | 651.25 | 759 |

## 9. Real Results on User Videos

### 9.1 40m_PanFire_20060824.avi

| Config | frames_seen | raw_positive_frames | vlm_positive_frames | validated_positive_frames | alerts_triggered | first_alert_sec | latency_ms/frame | processing_fps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Best relaxed PanFire setup | 19 | 1 | 3 | 1 | 1 | 2.769 | 1448.85 | 0.69 |
| PanFire sweep tau_mod_0_3 | 19 | 1 | 3 | 1 | 1 | 2.7694361027694363 | 804.06 | 1.24 |
| PanFire sweep tau_mod_0_25 | 19 | 1 | 3 | 1 | 1 | 2.7694361027694363 | 511.98 | 1.95 |
| PanFire sweep tau_mod_0_2 | 19 | 1 | 3 | 1 | 1 | 2.7694361027694363 | 502.12 | 1.99 |
| PanFire sweep tau_mod_0_15 | 19 | 2 | 3 | 2 | 1 | 2.2689356022689355 | 569.12 | 1.76 |

### 9.2 controlled2.avi

| Mode | frames_seen | raw_positive_frames | vlm_positive_frames | validated_positive_frames | alerts_triggered | first_alert_sec | latency_ms/frame | processing_fps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO-only | 66 | 66 | - | 66 | 6 | 0.0 | 359.17 | 2.78 |
| YOLO + SmolVLM | 66 | 66 | 66 | 66 | 6 | 0.0 | 1317.15 | 0.76 |

### 9.3 Batch Result Files

- `outputs/fireclips_batch_compare/fireclips_batch_results.csv`
- `outputs/smokeclips_batch_compare/fireclips_batch_results.csv`

## 10. Overall Conclusions

- On the labeled image dataset, `YOLO-only` remained the best overall accuracy/speed tradeoff.
- `SmolVLM` was the best VLM among the tested options, but it still added a large latency cost.
- On easy fire videos, VLM often added little value.
- On difficult or ambiguous videos, VLM could either suppress likely false alarms or help the system rescue detections by lowering YOLO threshold.
- The current threshold mechanism is binary, not confidence-calibrated. VLM only switches YOLO between `tau_init` and `tau_mod`.