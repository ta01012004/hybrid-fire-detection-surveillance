# Fire E2E System Pipeline

## 1. Muc tieu he thong

He thong nay duoc xay de phat hien `fire` va `smoke` theo 2 huong chinh:

1. `Offline training/evaluation`
   - Train YOLO tren bo du lieu fire/smoke
   - Danh gia detector theo image-level binary metrics
2. `Realtime end-to-end inference`
   - Doc webcam / video / RTSP
   - Dung VLM de danh gia frame co kha nang co fire/smoke hay khong
   - Dung YOLO de localize object
   - Chi phat alert khi ca hai nhanh cung dong y

Ngoai ra repo con co mot pipeline tao du lieu tong hop de bo sung fire/smoke vao anh sach.

## 2. Tong quan kien truc

![Mo ta chi tiet kien truc he thong](C:/Users/PhamTuanAnh/.gemini/antigravity/brain/62bf1f5e-51f5-42fc-99d9-5a92b4ce44e2/detailed_system_architecture_1773516444406.png)

```mermaid
flowchart LR
    A["Source\nwebcam / video / image / RTSP"] --> B["Config loader"]
    B --> C["Frame preprocessing\nresize / skip frame"]
    C --> D["VLM branch\nFlorence or Moondream"]
    C --> E["YOLO branch\nobject detection"]
    D --> F["Dynamic threshold\ncompute_tau"]
    F --> E
    D --> G["Decision gate"]
    E --> G
    G --> H["Positive streak + cooldown"]
    H --> I["AlertSink\njsonl + frame jpg"]
    E --> J["Visualization\nboxes + status text"]
    D --> J
    J --> K["Display window / mp4 output"]
    H --> L["RunStats\nframes_seen / alerts_triggered / elapsed_sec"]
```

## 3. Cau truc module

### 3.1 Config layer

File chinh:
- [config.py](/E:/Captone mới/src/fire_e2e/config.py)

`load_config()` lam 3 viec:

1. Doc YAML thanh dict
2. Resolve cac path tuong doi theo vi tri file config
3. Map sang dataclass `AppConfig`

He thong co cac nhom config sau:

- `SourceConfig`
  - `input`: webcam index, duong dan file, hoac URL
  - `frame_skip`: bo qua frame de giam tai
  - `resize_width`: resize theo chieu rong truoc khi infer
- `ModelsConfig`
  - `yolo_weights`
  - `yolo_classes`
  - `florence_model`
  - `vlm_type`: `florence` hoac `moondream`
  - `device`, `dtype`, `local_files_only`
- `ThresholdsConfig`
  - `tau_init`: nguong YOLO mac dinh
  - `tau_mod`: nguong YOLO khi VLM tra ve positive
  - `iou_threshold`
  - `min_alert_interval_sec`
  - `consecutive_positive_frames`
- `VLMConfig`
  - `prompt`
  - `yes_tokens`
- `AlertConfig`
  - `output_log`
  - `save_alert_frames`
  - `alert_frames_dir`
- `DisplayConfig`
  - `show_window`
  - `window_name`
  - `draw_scores`
- `RuntimeConfig`
  - `output_video`
  - `record_output`
  - `max_frames`

Config mau realtime:
- [default.yaml](/E:/Captone mới/configs/default.yaml)

## 4. Nhanh model

### 4.1 YOLO detector

File:
- [yolo_detector.py](/E:/Captone mới/src/fire_e2e/models/yolo_detector.py)

Vai tro:
- Load checkpoint Ultralytics YOLO
- Chay predict tren tung frame
- Loc theo `target_labels`
- Tra ve danh sach `Detection(label, confidence, xyxy)`

Chi tiet quan trong:

- `YoloDetector._resolve_weights_path()` co fallback dac biet:
  - Neu config tro toi `yolov8s_fire_smoke.pt` nhung file do khong ton tai
  - Va `yolov8n.pt` ton tai
  - Thi no tu dong dung `yolov8n.pt`
- `predict()` goi `model.predict(source=frame_bgr, conf=conf, verbose=False, save=False)`
- Moi detection duoc doi sang label lower-case de de so khop class

Kieu du lieu detection:
- [types.py](/E:/Captone mới/src/fire_e2e/models/types.py)

### 4.2 Florence VLM

File:
- [florence_vlm.py](/E:/Captone mới/src/fire_e2e/models/florence_vlm.py)

Vai tro:
- Dung model `AutoProcessor` + `AutoModelForCausalLM`
- Hoi frame bang prompt text
- Bien ket qua thanh binary signal `detects_fire_or_smoke`

Co che:

1. Chuyen frame BGR sang `PIL.Image`
2. Dua vao processor voi `text=prompt`
3. Generate toi da `8` token moi
4. Decode cau tra loi
5. Normalize cau tra loi
6. Bat binary answer theo quy tac:
   - token dau la `yes` => positive
   - token dau la `no` => negative
   - co `yes` ma khong co `no` => positive
   - co `no` ma khong co `yes` => negative

Output:
- `VLMResult(answer, detects_fire_or_smoke)`

### 4.3 Moondream VLM

File:
- [moondream_vlm.py](/E:/Captone mới/src/fire_e2e/models/moondream_vlm.py)

Vai tro:
- Drop-in replacement cho Florence trong pipeline realtime
- Giu cung interface `infer_fire_or_smoke(frame_bgr, prompt)`

Co che:

1. Chuyen frame sang `PIL.Image`
2. `encode_image(image)`
3. `answer_question(enc, prompt, tokenizer)`
4. Parse binary answer giong Florence

Khac biet:
- Dung `AutoTokenizer` + `AutoModelForCausalLM`
- Khong dung `AutoProcessor`
- Revision mac dinh duoc ghim trong class

## 5. Pipeline realtime end-to-end

File trung tam:
- [e2e.py](/E:/Captone mới/src/fire_e2e/pipeline/e2e.py)

Entry script:
- [infer_realtime.py](/E:/Captone mới/scripts/infer_realtime.py)

### 5.1 Khoi tao

`run_realtime_pipeline(cfg)` thuc hien:

1. Kiem tra dependency model
2. Khoi tao `YoloDetector`
3. Chon VLM theo `cfg.models.vlm_type`
   - `moondream` => `MoondreamVLM`
   - nguoc lai => `FlorenceVLM`
4. Tao `AlertSink`
5. Khoi tao bien runtime:
   - `frame_idx`
   - `alerts`
   - `last_alert_time`
   - `positive_streak`
   - `t0`

### 5.2 Xu ly mot frame

Ham noi `process_frame(frame)` la trung tam logic.

Trinh tu:

1. `maybe_resize(frame, cfg.source.resize_width)`
2. `vlm.infer_fire_or_smoke(frame, cfg.vlm.prompt)`
3. `compute_tau(vlm_result, tau_init, tau_mod)`
4. `detector.predict(frame, conf=tau_pred)`
5. `decide_alert(vlm_result, detections, tau_pred)`
6. Cap nhat `positive_streak`
7. Tinh `confirmed_alert`
8. Neu qua cooldown thi ghi alert
9. Ve bbox + status text len frame

### 5.3 Decision logic

File:
- [decision.py](/E:/Captone mới/src/fire_e2e/pipeline/decision.py)

Logic hien tai rat don gian va ro rang:

- `compute_tau()`
  - Neu VLM positive => dung `tau_mod`
  - Neu VLM negative => dung `tau_init`

- `decide_alert()`
  - `vlm_positive = vlm_result.detects_fire_or_smoke`
  - `yolo_positive = len(detections) > 0`
  - `validated_alert = vlm_positive and yolo_positive`

Tuc la frame chi duoc xem la positive khi:
- VLM noi co fire/smoke
- va YOLO co it nhat 1 box hop le

### 5.4 Positive streak va cooldown

Trong [e2e.py](/E:/Captone mới/src/fire_e2e/pipeline/e2e.py), `validated_alert` chua du de emit alert ngay.

He thong ap them 2 lop bao ve:

1. `consecutive_positive_frames`
   - chi alert khi so frame positive lien tiep dat nguong
2. `min_alert_interval_sec`
   - giua 2 alert lien tiep phai cach nhau mot khoang thoi gian toi thieu

Dieu nay giup:
- giam spam alert
- giam false positive don le

### 5.5 Ho tro image va video

Pipeline tach thanh 2 mode:

#### Image mode

Dieu kien:
- `source.input` la duong dan va extension thuoc `jpg/jpeg/png/bmp/webp`

Xu ly:
- doc bang `cv2.imread`
- chay `process_frame()` mot lan
- neu `record_output=true` thi luu anh annotate bang `output_video` doi duoi thanh `.jpg`

#### Video / webcam / RTSP mode

Xu ly:

1. `open_capture(cfg.source.input)`
2. lay FPS
3. tinh `write_fps = fps / (frame_skip + 1)`
4. loop tung frame
5. neu `frame_skip > 0` thi bo qua frame trung gian
6. chay `process_frame()`
7. neu `record_output=true` thi tao `VideoWriter` va ghi `annotated.mp4`
8. neu `show_window=true` thi hien thi frame va nhan `q` de thoat
9. dung khi het stream hoac dat `max_frames`

### 5.6 RunStats

Ket thuc pipeline, ham tra ve:

- `frames_seen`
- `alerts_triggered`
- `elapsed_sec`

Luu y:
- bo 3 so nay hien tai chi duoc in ra terminal trong [infer_realtime.py](/E:/Captone mới/scripts/infer_realtime.py)
- chua duoc ghi thanh mot file summary rieng

## 6. Visualization va video IO

File:
- [video.py](/E:/Captone mới/src/fire_e2e/utils/video.py)

Ham chinh:

- `open_capture()`
  - mo webcam, file hoac stream
- `maybe_resize()`
  - resize theo width, giu ti le
- `draw_detections()`
  - ve bbox do
  - ve nhan va confidence
- `put_status_text()`
  - ve `Status: ALERT/NORMAL`
  - ve `tau_pred`
  - ve `vlm_positive` va mot phan cau tra loi VLM
- `build_video_writer()`
  - tao thu muc cha
  - ghi `mp4v`

## 7. Alert subsystem

File:
- [alerts.py](/E:/Captone mới/src/fire_e2e/utils/alerts.py)

Thanh phan:

- `AlertEvent`
  - `frame_index`
  - `timestamp`
  - `tau_pred`
  - `vlm_answer`
  - `detections`

- `AlertSink`
  - dam bao folder output ton tai
  - ghi moi alert thanh 1 dong JSON vao `.jsonl`
  - neu bat `save_frames` thi luu them frame goc `.jpg`

Output thuong gap:

- `outputs/.../alerts.jsonl`
- `outputs/.../alerts/alert_00000042.jpg`
- `outputs/.../annotated.mp4`

## 8. Evaluation pipeline

File chinh:
- [evaluate_binary.py](/E:/Captone mới/scripts/evaluate_binary.py)
- [metrics.py](/E:/Captone mới/src/fire_e2e/evaluation/metrics.py)

### 8.1 Muc tieu danh gia

Day khong phai metric COCO detection day du. He thong nay dang danh gia theo `per-image binary detection`.

Y nghia:
- Anh co it nhat 1 object muc tieu hay khong
- Model co phat hien duoc object muc tieu trong anh hay khong

### 8.2 Luong danh gia

```mermaid
flowchart TD
    A[Doc anh va label YOLO\nimages-dir, labels-dir] --> B[Parse GT bbox]
    B --> C[YoloDetector.predict\nconf=0.001 de lay du doan tho]
    C --> D[Ap tau_pred & tau_iou\nSo khop voi GT]
    D --> E[Tinh confusion\nTP, FP, FN, TN]
    E --> F[Tinh thong ke\nPrecision, Recall, F1]
    F --> G[Quet threshold tu 0->1\nTao PR curve va AP]
```

1. Doc anh tu `images-dir`
2. Doc label YOLO tu `labels-dir`
3. Parse GT bbox
4. Chay `YoloDetector.predict(frame, conf=0.001)` de lay du doan tho
5. Ap `tau_pred` o buoc metric, khong ap khi infer detector
6. So khop GT/PRED theo `tau_iou`
7. Tinh confusion:
   - `tp`, `fp`, `fn`, `tn`
8. Tinh:
   - `precision`
   - `recall`
   - `f1`
9. Quet threshold tu `0 -> 1` theo `threshold_step`
10. Tao PR curve va AP

### 8.3 Dinh nghia per-image flag

Ham:
- `per_image_detection_flag()`

Quy tac:

- Neu anh negative:
  - chi can co du doan positive bat ky => `di=1`
- Neu anh positive:
  - phai co it nhat 1 prediction qua `tau_pred`
  - va IoU voi it nhat 1 GT >= `tau_iou`
  - khi do moi tinh la `di=1`

### 8.4 Dau ra

Script in JSON summary ra terminal.

Neu co `--save-json` thi luu:
- `summary`
- `pr_points`

## 9. Synthetic data pipeline

File:
- [synthetic_generator.py](/E:/Captone mới/src/fire_e2e/data/synthetic_generator.py)
- [generate_synthetic.py](/E:/Captone mới/scripts/generate_synthetic.py)

Muc tieu:
- Chen fire/smoke vao anh sach de tao du lieu tong hop

### 9.1 Luong xu ly

```mermaid
flowchart TD
    A[Anh parking sach] --> B[YOLO detect vehicle\ncar, truck, bus, motorcycle]
    B --> C[Chon ngau nhien 1 xe\nTao mask khong deu trong bbox]
    C --> D[Tao edge hint bang Canny]
    D --> E[SD Inpaint + ControlNet\nTao anh fire/smoke]
    E --> F[cv2.seamlessClone\nPoisson blending vao anh goc]
    F --> G[Output anh synth,\nmask va manifest.json]
```

1. Dung YOLO detect vehicle:
   - class muc tieu: `car`, `truck`, `bus`, `motorcycle`
2. Chon ngau nhien 1 xe
3. Tao mask khong deu trong bbox xe
4. Tao edge hint bang `Canny`
5. Chay `StableDiffusionControlNetInpaintPipeline`
6. Lay anh sinh ra
7. Tron lai voi anh goc bang `cv2.seamlessClone` (Poisson blending)

### 9.2 Output

Script tao:

- anh synth tai `output-dir`
- mask tai `output-dir/masks`
- `manifest.json` ghi trang thai tung anh

### 9.3 Khi nao dung

Phan nay dung cho:
- mo rong train set
- tao fire/smoke scenes tu parking images sach

Khong nam trong luong realtime infer mac dinh.

## 10. Training pipeline

Script goc:
- [train_yolo.py](/E:/Captone mới/scripts/train_yolo.py)

Script nay la wrapper mong quanh:
- `YOLO(args.model)`
- `model.train(...)`

Tham so chinh:

- `--data`
- `--model`
- `--epochs`
- `--imgsz`
- `--batch`
- `--project`
- `--name`
- `--device`

### 10.1 Training YOLO11n tren Roboflow dataset

File bo sung da tao trong repo:
- [train_yolo11n_roboflow.ps1](/E:/Captone mới/scripts/train_yolo11n_roboflow.ps1)

Vai tro:

1. Kiem tra `.venv`, dataset YAML va checkpoint
2. Goi `train_yolo.py` voi:
   - model = `weights/yolo11n.pt`
   - data = `data/raw/roboflow_dfs_fire_v3/data.yaml`
3. Sau khi train xong:
   - tim `weights/best.pt`
   - chay `model.val(..., split='test')`

Dataset dang dung:
- [data.yaml](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/data.yaml)

Quy mo dataset:
- train: 6117 anh
- valid: 1734 anh
- test: 884 anh
- classes: `fire`, `smoke`

### 10.2 Script gop 2 dataset

File bo sung:
- [prepare_fire_datasets.py](/E:/Captone mới/scripts/prepare_fire_datasets.py)
- [train_yolo11n_combined.ps1](/E:/Captone mới/scripts/train_yolo11n_combined.ps1)

Vai tro:

- Gop Roboflow export (YOLO format) va DFS dataset (VOC XML)
- Chuyen tat ca ve mot bo YOLO dataset hop nhat
- Sau do train `YOLO11n`

Trong luc nay, repo da san sang cho luong nay, nhung viec tai DFS goc phu thuoc vao link ngoai.

## 11. Current runtime paths va output

Thu muc output hay gap:

- [outputs](/E:/Captone mới/outputs)
- [runs/train](/E:/Captone mới/runs/train)

Loai output:

- `annotated.mp4`: video da ve box va status
- `alerts.jsonl`: log alert theo dong
- `alerts/*.jpg`: frame canh bao
- `runs/train/.../weights/best.pt`: checkpoint tot nhat
- `results.csv`, `results.png`, `confusion_matrix.png`: bao cao train/eval

## 12. Diem manh cua thiet ke hien tai

1. Tach ro `config`, `models`, `decision`, `utils`, `scripts`
2. Realtime pipeline de doc va de thay doi
3. Co the doi VLM bang config (`florence` / `moondream`)
4. Alert subsystem don gian, thuc dung
5. Co ca train, eval, infer va synthetic generation trong cung mot repo
6. Da co luong train `YOLO11n` cho dataset fire/smoke thuc te

## 13. Gioi han hien tai

1. Decision logic hien tai la `AND` rat cung:
   - VLM positive
   - YOLO positive
   - moi alert
2. `iou_threshold` co trong config nhung chua duoc dung trong realtime pipeline
3. `yes_tokens` duoc truyen vao VLM constructors nhung hien tai Florence/Moondream dang parse answer bang quy tac rieng, chua dung truc tiep danh sach nay
4. `RunStats` chua duoc luu thanh file summary
5. Realtime evaluation chua co:
   - `first_alert_frame`
   - `first_alert_sec`
   - `has_alert`
   - `detection_delay`
6. Windows path co dau co the gay loi cho mot so package ben ngoai

## 14. Luong thuc thi de hinh dung nhanh

### 14.1 Realtime video

```text
config yaml
-> load_config()
-> init YOLO
-> init Florence/Moondream
-> open video
-> for each frame:
   -> resize
   -> VLM yes/no
   -> compute tau
   -> YOLO detect
   -> AND gate
   -> streak + cooldown
   -> emit alert
   -> render overlay
-> write mp4
-> print RunStats
```

### 14.2 Training

```text
dataset yaml
-> train_yolo.py
-> Ultralytics YOLO.train()
-> runs/train/<name>/
   -> weights/best.pt
   -> results.csv
   -> results.png
```

### 14.3 Evaluation

```text
images + yolo labels + weights
-> evaluate_binary.py
-> detector.predict()
-> compute_confusion()
-> precision/recall/f1/ap
-> optional json output
```

### 14.4 Synthetic generation

```text
clean image
-> vehicle detection
-> random mask
-> canny hint
-> SD inpaint + ControlNet
-> poisson blend
-> synth image + mask + manifest
```

## 15. File map quan trong

- [README.md](/E:/Captone mới/README.md)
- [config.py](/E:/Captone mới/src/fire_e2e/config.py)
- [e2e.py](/E:/Captone mới/src/fire_e2e/pipeline/e2e.py)
- [decision.py](/E:/Captone mới/src/fire_e2e/pipeline/decision.py)
- [yolo_detector.py](/E:/Captone mới/src/fire_e2e/models/yolo_detector.py)
- [florence_vlm.py](/E:/Captone mới/src/fire_e2e/models/florence_vlm.py)
- [moondream_vlm.py](/E:/Captone mới/src/fire_e2e/models/moondream_vlm.py)
- [alerts.py](/E:/Captone mới/src/fire_e2e/utils/alerts.py)
- [video.py](/E:/Captone mới/src/fire_e2e/utils/video.py)
- [metrics.py](/E:/Captone mới/src/fire_e2e/evaluation/metrics.py)
- [synthetic_generator.py](/E:/Captone mới/src/fire_e2e/data/synthetic_generator.py)
- [infer_realtime.py](/E:/Captone mới/scripts/infer_realtime.py)
- [evaluate_binary.py](/E:/Captone mới/scripts/evaluate_binary.py)
- [generate_synthetic.py](/E:/Captone mới/scripts/generate_synthetic.py)
- [train_yolo.py](/E:/Captone mới/scripts/train_yolo.py)
- [train_yolo11n_roboflow.ps1](/E:/Captone mới/scripts/train_yolo11n_roboflow.ps1)

## 16. De xuat doc tiep theo

Neu muon day he thong len muc de benchmark/deploy hon, 3 nang cap uu tien nhat la:

1. Ghi `RunStats` ra file `run_stats.json`
2. Them metric video-level:
   - `has_alert`
   - `first_alert_frame`
   - `first_alert_sec`
   - `detection_delay_sec`
3. Tach decision gate thanh 1 module de thu:
   - OR gate
   - weighted fusion
   - rule theo scene/site
