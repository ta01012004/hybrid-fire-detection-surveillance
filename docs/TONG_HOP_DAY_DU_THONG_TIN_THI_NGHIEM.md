# Tổng Hợp Đầy Đủ Thông Tin Thí Nghiệm

## 1. Mục đích tài liệu

File này tổng hợp ngắn gọn nhưng đầy đủ các thông tin chính của quá trình thí nghiệm:

- bộ dữ liệu ảnh dùng để train/test
- các bộ video dùng để kiểm tra thực tế
- số mẫu, số nhãn, số lớp
- mô hình đã chọn
- các cấu hình đã dùng
- metric đánh giá
- kết quả thực tế trên ảnh và video
- ý nghĩa của từng cột/thuật ngữ hay gây nhầm

## 2. Bộ dữ liệu ảnh dùng để train/test

### 2.1 Tên bộ dữ liệu

- Tên: `Roboflow DFS Fire v3`
- Nguồn: [Roboflow DFS Fire v3](https://universe.roboflow.com/cv-atyqk/dfs-fire/dataset/3)
- License: `Public Domain`

### 2.2 Số lớp nhãn

- Số lớp: `2`
- Tên nhãn:
  - `fire`
  - `smoke`

### 2.3 Số lượng ảnh

- Train: `6117` ảnh
- Validation: `1734` ảnh
- Test: `884` ảnh

### 2.4 Dung lượng ảnh

- Train images: `237,373,808 bytes`
- Valid images: `65,140,285 bytes`
- Test images: `39,665,444 bytes`

### 2.5 File dữ liệu gốc

- Cấu hình dataset:
  - [`E:\Captone mới\data\raw\roboflow_dfs_fire_v3\data.yaml`](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/data.yaml)
- Ảnh train:
  - [`E:\Captone mới\data\raw\roboflow_dfs_fire_v3\train\images`](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/train/images)
- Ảnh valid:
  - [`E:\Captone mới\data\raw\roboflow_dfs_fire_v3\valid\images`](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/valid/images)
- Ảnh test:
  - [`E:\Captone mới\data\raw\roboflow_dfs_fire_v3\test\images`](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/test/images)
- Nhãn test:
  - [`E:\Captone mới\data\raw\roboflow_dfs_fire_v3\test\labels`](/E:/Captone mới/data/raw/roboflow_dfs_fire_v3/test/labels)

### 2.6 Bộ dữ liệu này mô tả gì

Đây là bộ ảnh object detection cho bài toán phát hiện:

- `lửa`
- `khói`

Mỗi ảnh có thể:

- không có đối tượng
- có `fire`
- có `smoke`
- hoặc có cả `fire` và `smoke`

Nhãn được lưu theo kiểu YOLO bounding box.

## 3. Bộ video dùng để kiểm tra thực tế

### 3.1 fireclips

- Thư mục:
  - [`E:\Captone mới\fireclips`](/E:/Captone mới/fireclips)
- Số video: `13`
- Tổng dung lượng: `29,878,368 bytes`

Tên video gồm:

- `40m_PanFire_20060824.avi`
- `barbeq.avi`
- `controlled1.avi`
- `controlled2.avi`
- `controlled3.avi`
- `fBackYardFire.avi`
- `fire1.avi`
- `forest1.avi`
- `forest2.avi`
- `forest3.avi`
- `forest4.avi`
- `forest5.avi`
- `ForestFire1.avi`

### 3.2 smokeclips

- Thư mục:
  - [`E:\Captone mới\smokeclips`](/E:/Captone mới/smokeclips)
- Số video xử lý thành công: `20`
- Tổng dung lượng: `82,453,262 bytes`

Lưu ý:

- `Smoke_Manavgat_Raw.avi` bị lỗi decode trong batch run nên đã bỏ qua.

### 3.3 Các video này mô tả gì

Hai thư mục video được dùng để đánh giá hệ thống trong điều kiện gần thực tế hơn ảnh tĩnh:

- `fireclips`: thiên về các cảnh có lửa
- `smokeclips`: thiên về các cảnh có khói hoặc dễ nhầm với khói

Một số video trong `smokeclips` còn chứa cảnh dễ gây nhầm như:

- đèn xe
- ánh sáng mạnh
- môi trường đêm
- khói nhà máy
- khói xa / mờ

## 4. Các mô hình đã lựa chọn

### 4.1 YOLO baseline chính

- Model: `yolov8s_fire_smoke.pt`
- File:
  - [`E:\Captone mới\weights\yolov8s_fire_smoke.pt`](/E:/Captone mới/weights/yolov8s_fire_smoke.pt)

Đây là mô hình YOLO gốc của project, dùng làm baseline chính trong phần test video.

### 4.2 YOLO nhỏ hơn

- Model: `YOLO11n`
- Checkpoint đã train:
  - [`E:\Captone mới\runs\train\yolo11n_roboflow_full_e50\weights\best.pt`](/E:/Captone mới/runs/train/yolo11n_roboflow_full_e50/weights/best.pt)

Đây là mô hình nhỏ hơn, nhẹ hơn, được dùng để so sánh với YOLO gốc.

### 4.3 VLM đã thử

- `microsoft/Florence-2-base`
- `HuggingFaceTB/SmolVLM-500M-Instruct`
- trước đó có cả `Moondream`, nhưng phần test cuối cùng chủ yếu giữ lại `SmolVLM`

### 4.4 VLM được chọn để test video

- `SmolVLM-500M-Instruct`

Lý do:

- kết quả ổn hơn Florence trong các lần test zero-shot gần đây
- phù hợp hơn để làm semantic gate

## 5. Các solution được so sánh

### 5.1 YOLO-only

YOLO tự detect `fire/smoke` và ra quyết định alert.

Logic đơn giản:

```text
final_alert = yolo_positive
```

### 5.2 YOLO + VLM

VLM xem frame trước, sau đó ảnh hưởng đến ngưỡng YOLO và quyết định alert cuối.

Logic:

```text
final_alert = vlm_positive AND yolo_positive
```

## 6. Thông số setup training

### 6.1 File train

- Script train:
  - [`E:\Captone mới\scripts\train_yolo.py`](/E:/Captone mới/scripts/train_yolo.py)
- Script PowerShell train YOLO11n:
  - [`E:\Captone mới\scripts\train_yolo11n_roboflow.ps1`](/E:/Captone mới/scripts/train_yolo11n_roboflow.ps1)

### 6.2 Cấu hình train chính

- Base model: `weights/yolo11n.pt`
- Dataset: `data/raw/roboflow_dfs_fire_v3/data.yaml`
- Epochs: `50`
- Image size: `640`
- Batch size: `8`
- Device: `0`
- Workers: `4`
- Patience: `25`

## 7. Thông số setup test video

### 7.1 FPS lúc test

Trong các batch test video gần nhất:

- `effective_fps = 4`

Nghĩa là:

- mình chỉ lấy mẫu `4 frame/giây` từ video để infer

### 7.2 Resolution lúc test

- `resize_width = 640`

Nghĩa là:

- mỗi frame video được resize về chiều rộng `640 px`
- chiều cao được scale theo tỷ lệ gốc

### 7.3 Ghi chú riêng cho PanFire

Riêng với `40m_PanFire_20060824.avi`:

- video gốc rất nhỏ, khoảng `320x240`
- nên khi test mình upscale lên `640` để YOLO có cơ hội thấy rõ hơn

### 7.4 Thông số alert

- `min_alert_interval_sec = 3.0`
- `consecutive_positive_frames = 1` hoặc `2` tùy thí nghiệm

## 8. Giải thích chi tiết về ngưỡng

### 8.1 tau_init

- Là ngưỡng confidence mặc định của YOLO
- Ví dụ thường dùng: `0.55`

### 8.2 tau_mod

- Là ngưỡng confidence thấp hơn
- Chỉ được dùng khi VLM nói frame có `fire/smoke`
- Ví dụ đã dùng:
  - `0.40`
  - `0.15`

### 8.3 tau_pred

- Là ngưỡng YOLO thực tế được dùng trên từng frame

Code hiện tại:

```python
if vlm_result.detects_fire_or_smoke:
    tau_pred = tau_mod
else:
    tau_pred = tau_init
```

Tức là:

- nếu `VLM positive` thì YOLO dùng `tau_mod`
- nếu `VLM negative` thì YOLO dùng `tau_init`

### 8.4 VLM chỉnh ngưỡng như thế nào

VLM hiện chưa trả ra một xác suất mềm kiểu `0.83` hay `0.27`.

Nó chỉ trả ra nhị phân:

- `positive`
- hoặc `negative`

Sau đó hệ thống map cứng:

- `VLM positive -> tau_pred = tau_mod`
- `VLM negative -> tau_pred = tau_init`

Nghĩa là VLM hiện tại chỉ làm 2 việc:

1. quyết định dùng ngưỡng YOLO chặt hay lỏng
2. phủ quyết alert cuối nếu nó nói `negative`

### 8.5 Alert cuối được tính như nào

Code hiện tại:

```python
validated_alert = vlm_positive and yolo_positive
```

Nghĩa là:

- YOLO có box thôi chưa đủ
- VLM cũng phải đồng ý thì alert mới được giữ

## 9. Metric đánh giá

### 9.1 Trên bộ ảnh dataset

- `Precision`
- `Recall`
- `mAP50`
- `mAP50-95`
- `Detection latency (ms/image)`

### 9.2 Trên video

- `frames_seen`
- `raw_positive_frames`
- `vlm_positive_frames`
- `validated_positive_frames`
- `alerts_triggered`
- `first_alert_sec`
- `first_alert_frame`
- `avg_processing_latency_ms_per_frame`
- `processing_fps`

## 10. Giải thích các cột hay gây nhầm

### 10.1 frames_seen

- số frame thực sự được đem đi infer

### 10.2 raw_positive_frames

- số frame mà YOLO có ít nhất một detection

### 10.3 vlm_positive_frames

- số frame mà VLM trả lời là có `fire/smoke`

### 10.4 validated_positive_frames

- số frame qua được logic cuối cùng của fusion
- tức là frame có:
  - `VLM positive`
  - và `YOLO positive`

### 10.5 alerts_triggered

- số lần hệ thống thực sự phát cảnh báo

### 10.6 first_alert_sec

- thời điểm xuất hiện alert đầu tiên trong video

### 10.7 avg_processing_latency_ms_per_frame

- thời gian xử lý trung bình cho 1 frame

### 10.8 processing_fps

- tốc độ xử lý thực tế của hệ thống
- công thức:

```text
processing_fps = số frame đã xử lý / tổng thời gian xử lý
```

Lưu ý:

- `processing_fps` khác với `effective_fps`
- `effective_fps = 4` là tốc độ lấy mẫu video để test
- `processing_fps` là tốc độ thật mà model chạy được

Ví dụ:

- `effective_fps = 4`
- nhưng `processing_fps = 0.7`

thì nghĩa là:

- mình đưa vào 4 frame mỗi giây để test
- nhưng hệ thống thực tế còn chưa xử lý nổi 1 frame mỗi giây

## 11. Kết quả thật trên ảnh của dataset

File gốc:

- [`E:\Captone mới\docs\training_results.csv`](/E:/Captone mới/docs/training_results.csv)
- [`E:\Captone mới\docs\yolo_vlm_gate_comparison.csv`](/E:/Captone mới/docs/yolo_vlm_gate_comparison.csv)

### 11.1 Kết quả YOLO11n train 50 epoch

- `Precision = 0.6098`
- `Recall = 0.4988`
- `mAP50 = 0.5323`
- `mAP50-95 = 0.2780`
- `Detection latency = 5.43 ms/image`

### 11.2 So sánh image-level trên test split

- `YOLO-only`
  - `Precision = 0.9978`
  - `Recall = 0.5918`
  - `F1 = 0.7430`
- `YOLO + SmolVLM`
  - `Precision = 1.0000`
  - `Recall = 0.5714`
  - `F1 = 0.7273`
- `YOLO + Florence`
  - `Precision = 1.0000`
  - `Recall = 0.2143`
  - `F1 = 0.3529`

Kết luận ngắn:

- trên bộ test ảnh, `YOLO-only` vẫn là lựa chọn tốt nhất về tổng thể
- `SmolVLM` là VLM đỡ tệ hơn Florence
- nhưng vẫn làm hệ thống chậm hơn nhiều

## 12. Kết quả thật trên video bạn gửi

### 12.1 40m_PanFire_20060824.avi

File kết quả:

- [`E:\Captone mới\outputs\video_compare_40m_panfire_4fps_best_relaxed\result.json`](/E:/Captone mới/outputs/video_compare_40m_panfire_4fps_best_relaxed/result.json)
- [`E:\Captone mới\outputs\video_compare_40m_panfire_4fps_threshold_sweep\summary.json`](/E:/Captone mới/outputs/video_compare_40m_panfire_4fps_threshold_sweep/summary.json)

Kết quả đáng chú ý:

- với cấu hình thường, cả `YOLO-only` và `YOLO + SmolVLM` ban đầu đều có thể ra `0 alert`
- sau khi nới cấu hình:
  - `YOLO gốc + SmolVLM`
  - `resize 640`
  - `consecutive_positive_frames = 1`
  - `tau_mod = 0.40`

hệ thống ra:

- `frames_seen = 19`
- `raw_positive_frames = 1`
- `vlm_positive_frames = 3`
- `validated_positive_frames = 1`
- `alerts_triggered = 1`
- `first_alert_sec = 2.769`

Khi sweep `tau_mod`:

- `tau_mod = 0.15` là mức cho tín hiệu tốt nhất trên clip này
- lúc đó:
  - `raw_positive_frames = 2`
  - `validated_positive_frames = 2`
  - `alerts_triggered = 1`
  - `first_alert_sec = 2.269`

### 12.2 controlled2.avi

File kết quả:

- [`E:\Captone mới\outputs\video_test_controlled2_4fps\summary.json`](/E:/Captone mới/outputs/video_test_controlled2_4fps/summary.json)

Kết quả:

- `YOLO-only`
  - `frames_seen = 66`
  - `raw_positive_frames = 66`
  - `alerts_triggered = 6`
  - `first_alert_sec = 0.0`
- `YOLO + SmolVLM`
  - `frames_seen = 66`
  - `raw_positive_frames = 66`
  - `vlm_positive_frames = 66`
  - `validated_positive_frames = 66`
  - `alerts_triggered = 6`
  - `first_alert_sec = 0.0`

Kết luận:

- đây là clip dễ
- VLM không cải thiện số alert
- nhưng làm tốc độ chậm đi rất nhiều

## 13. Kết quả batch trên fireclips

File tổng:

- [`E:\Captone mới\outputs\fireclips_batch_compare\fireclips_batch_results.csv`](/E:/Captone mới/outputs/fireclips_batch_compare/fireclips_batch_results.csv)
- [`E:\Captone mới\outputs\fireclips_batch_compare\fireclips_batch_results.md`](/E:/Captone mới/outputs/fireclips_batch_compare/fireclips_batch_results.md)

Nhận xét nổi bật:

- `controlled1`, `controlled2`, `forest1..5`, `ForestFire1`
  - `YOLO-only` và `YOLO + SmolVLM` cho số alert gần giống nhau
  - VLM chủ yếu làm chậm hệ thống
- `controlled3.avi`
  - `YOLO-only = 2 alerts`
  - `YOLO + SmolVLM = 5 alerts`
- `fBackYardFire.avi`
  - `YOLO-only = 40 alerts`
  - `YOLO + SmolVLM = 22 alerts`
- `fire1.avi`
  - `YOLO-only = 10 alerts`
  - `YOLO + SmolVLM = 12 alerts`
  - alert đầu cũng sớm hơn

## 14. Kết quả batch trên smokeclips

File tổng:

- [`E:\Captone mới\outputs\smokeclips_batch_compare\fireclips_batch_results.csv`](/E:/Captone mới/outputs/smokeclips_batch_compare/fireclips_batch_results.csv)
- [`E:\Captone mới\outputs\smokeclips_batch_compare\fireclips_batch_results.md`](/E:/Captone mới/outputs/smokeclips_batch_compare/fireclips_batch_results.md)

Nhận xét nổi bật:

- `CarLights1.avi`
  - `YOLO-only = 3 alerts`
  - `YOLO + SmolVLM = 0 alerts`
- `CarLights2.avi`
  - `YOLO-only = 5 alerts`
  - `YOLO + SmolVLM = 0 alerts`
- `Factory_Smoke_Output.avi`
  - `YOLO-only = 0 alerts`
  - `YOLO + SmolVLM = 3 alerts`
- `Pelco_Colakli.avi`
  - `YOLO-only = 0 alerts`
  - `YOLO + SmolVLM = 27 alerts`
- `ShorterIsyamNight.avi`
  - `YOLO-only = 11 alerts`
  - `YOLO + SmolVLM = 1 alert`
- `Smoke_Manavgat_Output.avi`
  - `YOLO-only = 7 alerts`
  - `YOLO + SmolVLM = 20 alerts`

Điều này cho thấy:

- ở bộ smokeclips, VLM có lúc giúp gạt false alarm
- nhưng cũng có lúc làm hệ thống nhạy hơn nhiều
- nên tác động của fusion phụ thuộc rất mạnh vào từng loại video

## 15. Kết luận tổng thể

- Trên bộ ảnh có nhãn, `YOLO-only` vẫn là lựa chọn tốt nhất về tổng thể.
- `SmolVLM` là VLM tốt nhất trong các model đã thử, nhưng vẫn rất chậm.
- Trên video dễ, VLM thường không giúp nhiều.
- Trên video khó hoặc cảnh dễ nhầm:
  - VLM có thể cứu detection bằng cách hạ ngưỡng YOLO
  - hoặc gạt bớt false alarm
- Cơ chế ngưỡng hiện tại còn đơn giản:
  - chưa dùng confidence mềm của VLM
  - chỉ chuyển cứng giữa `tau_init` và `tau_mod`

## 16. Các file quan trọng

- Tổng hợp đầy đủ:
  - [`E:\Captone mới\docs\EXPERIMENT_SUMMARY_FULL.md`](/E:/Captone mới/docs/EXPERIMENT_SUMMARY_FULL.md)
- Setup ngưỡng test video:
  - [`E:\Captone mới\docs\VIDEO_TEST_THRESHOLD_SETUP.md`](/E:/Captone mới/docs/VIDEO_TEST_THRESHOLD_SETUP.md)
- File Word setup ngưỡng:
  - [`E:\Captone mới\docs\THIET_LAP_NGUONG_TEST_VIDEO.docx`](/E:/Captone mới/docs/THIET_LAP_NGUONG_TEST_VIDEO.docx)
