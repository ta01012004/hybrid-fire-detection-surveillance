# Thiết Lập Ngưỡng Khi Test Video

## Resolution Dùng Để Test Video

- Resolution khi test video: `resize_width = 640`
- Nghĩa là:
  - mỗi frame video được resize về chiều rộng `640 px`
  - chiều cao được scale theo đúng tỷ lệ gốc của ảnh

## Logic Của Các Ngưỡng

- `tau_init`: ngưỡng confidence mặc định của YOLO
- `tau_mod`: ngưỡng confidence thấp hơn, chỉ dùng khi VLM đánh giá frame là có `fire/smoke`
- `tau_pred`: ngưỡng YOLO thực tế được dùng trên từng frame
- `final alert = VLM positive AND YOLO positive`: cảnh báo cuối chỉ được chấp nhận khi cả VLM và YOLO cùng dương tính

## Cách Hoạt Động

1. VLM xem frame trước.
2. Nếu VLM nói frame có `fire/smoke`, YOLO sẽ dùng `tau_mod`.
3. Nếu VLM nói frame không có `fire/smoke`, YOLO sẽ giữ `tau_init`.
4. Cảnh báo cuối chỉ được bật khi:
   - VLM dương tính
   - và YOLO có ít nhất một detection

## Các Giá Trị Đã Dùng Trong Thực Nghiệm

- Cấu hình video chuẩn:
  - `tau_init = 0.55`
  - `tau_mod = 0.40`
- Cấu hình PanFire đã nới lỏng:
  - `tau_init = 0.55`
  - `tau_mod = 0.15`
  - `consecutive_positive_frames = 1`

## Công Thức Trong Code

```python
if vlm_result.detects_fire_or_smoke:
    tau_pred = tau_mod
else:
    tau_pred = tau_init

validated_alert = vlm_positive and yolo_positive
```
