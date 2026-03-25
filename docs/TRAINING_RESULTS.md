# Training Results

## YOLO11n on Roboflow DFS Fire v3

| Experiment | Dataset size | Epochs | Precision | Recall | mAP50 | mAP50-95 | Detection Latency (ms/image) | Checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| YOLO11n subset 1/3 | train 2039 / valid 578 / test 294 | 50 | 0.5587 | 0.4611 | 0.4723 | 0.2338 | 7.5265 | `runs/train/yolo11n_roboflow_subset_1of3_e50/weights/best.pt` |
| YOLO11n full dataset | train 6117 / valid 1734 / test 884 | 50 | 0.6098 | 0.4988 | 0.5323 | 0.2780 | 5.4289 | `runs/train/yolo11n_roboflow_full_e50/weights/best.pt` |

## Notes

- `Detection Latency` is calculated as `inference_ms + postprocess_ms` on the test split.
- Subset 1/3 metrics source:
  - `runs/train/yolo11n_roboflow_subset_1of3_e50/test_metrics.json`
- Full dataset metrics source:
  - `runs/train/yolo11n_roboflow_full_e50/test_metrics.json`

## Improvement from subset 1/3 to full dataset

| Metric | Subset 1/3 | Full dataset | Delta |
| --- | ---: | ---: | ---: |
| Precision | 0.5587 | 0.6098 | +0.0511 |
| Recall | 0.4611 | 0.4988 | +0.0377 |
| mAP50 | 0.4723 | 0.5323 | +0.0600 |
| mAP50-95 | 0.2338 | 0.2780 | +0.0442 |
| Detection Latency (ms/image) | 7.5265 | 5.4289 | -2.0976 |
