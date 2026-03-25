# YOLO Trained Baseline vs YOLO + VLM Gate

Metric family:
- `image-level / alert-style evaluation`
- This is different from Ultralytics bbox detection metrics like `mAP50`.

Dataset:
- `data/raw/roboflow_dfs_fire_v3/test`
- 884 images

YOLO checkpoint:
- `runs/train/yolo11n_roboflow_full_e50/weights/best.pt`

Thresholds:
- `tau_init = 0.55`
- `tau_mod = 0.40`
- `tau_iou = 0.50`

## Results

| Mode | VLM | Precision | Recall | F1 | TP | FP | FN | TN | Avg Latency (ms/image) | VLM Positive Images |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO trained baseline | - | 0.9978 | 0.5918 | 0.7430 | 464 | 1 | 320 | 99 | 25.03 | - |
| YOLO + Florence gate | `microsoft/Florence-2-base` | 1.0000 | 0.2143 | 0.3529 | 168 | 0 | 616 | 100 | 319.41 | 269 |
| YOLO + SmolVLM gate | `HuggingFaceTB/SmolVLM-500M-Instruct` | 1.0000 | 0.5714 | 0.7273 | 448 | 0 | 336 | 100 | 651.25 | 759 |

## Readout

- `YOLO trained baseline` is still the strongest practical option on this test split.
- After fixing the Florence wrapper, `YOLO + Florence` is no longer an always-positive pass-through, but it filters far too aggressively:
  - `FP: 1 -> 0`
  - `Recall: 0.5918 -> 0.2143`
  - `FN: 320 -> 616`
- `YOLO + SmolVLM` is much less destructive than Florence:
  - `FP: 1 -> 0`
  - `Recall: 0.5918 -> 0.5714`
  - `FN: 320 -> 336`
- Latency impact remains significant:
  - `25.03 ms/image` for `YOLO-only`
  - `319.41 ms/image` for `YOLO + Florence`
  - `651.25 ms/image` for `YOLO + SmolVLM`

## Recommendation

On this dataset and this hardware:

- `YOLO trained baseline` is still the best overall choice.
- If you must use a VLM gate, `SmolVLM` is clearly better than `Florence` right now.
- `Florence` is currently too conservative for this gate setting and causes a large recall collapse.

## Raw files

- `runs/train/yolo11n_roboflow_full_e50/vlm_gate_eval_florence_fixed.json`
- `runs/train/yolo11n_roboflow_full_e50/vlm_gate_eval_smolvlm_rerun.json`
