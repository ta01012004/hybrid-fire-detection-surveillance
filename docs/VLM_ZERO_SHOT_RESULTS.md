# VLM Zero-Shot Results

## Video benchmark

Video:
- `thu video data/thu video data/Recording 2026-03-09 105040.mp4`

Shared settings:
- `frame_skip = 2`
- `resize_width = 640`
- `max_frames = 120`
- YOLO gate enabled with fire/smoke detector

| VLM | Config | Frames seen | Alerts triggered | Elapsed sec | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Florence strict | `configs/video_test_one_strict.yaml` | 121 | 3 | 12.24 | Fastest and most conservative on this clip |
| Moondream2 | `configs/moondream_test.yaml` | 121 | 40 | 247.60 | Slow and many positives |
| SmolVLM-500M-Instruct | `configs/smolvlm_test.yaml` | 121 | 20 | 102.07 | Better than Moondream on speed and false positives, still much slower than Florence |

## SmolVLM outputs

- Annotated video:
  - `outputs/smolvlm_test/annotated.mp4`
- Alert log:
  - `outputs/smolvlm_test/alerts.jsonl`
- Alert frames:
  - `outputs/smolvlm_test/alerts/`

## Takeaway

- `SmolVLM-500M-Instruct` works as a zero-shot VLM in the current pipeline.
- On this test clip it is:
  - faster than `Moondream2`
  - less trigger-happy than `Moondream2`
  - still much slower than the Florence strict setup
  - still produces more alerts than the Florence strict setup
