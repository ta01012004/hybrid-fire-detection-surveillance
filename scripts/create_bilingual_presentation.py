from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from pptx import Presentation


SOURCE_PPTX = Path(r"E:\Capstone1.pptx")
OUTPUT_DIR = Path(r"E:\CAPTONEW\output\ppt")


EN_TEXT = {
    1: {
        0: "DESIGN OF AN AI-BASED FIRE DETECTION SYSTEM FOR SURVEILLANCE ENVIRONMENTS",
        2: "Project Team",
        4: "Supervisor",
        5: "MSc. Vu Hoang Dieu",
        7: "03/22/2026",
    },
    2: {
        0: "PROBLEM STATEMENT",
        7: "Why CCTV-Based Fire Detection Matters",
        9: "Fire incidents in factories, parking lots, warehouses, and tunnels can escalate within minutes.",
        10: "Traditional smoke and heat sensors require physical contact, so early visual cues may be missed.",
        11: "Ventilation, airflow, and smoke stratification can delay alarm activation in large spaces.",
        12: "Existing CCTV networks create a practical opportunity for low-cost, early fire detection.",
        13: "03/22/2026",
    },
    3: {
        0: "EXISTING SOLUTIONS",
        4: "03/22/2026",
    },
    4: {
        0: "DESIGN CONSTRAINTS",
        2: "Real-Time Performance",
        3: "End-to-end latency <= 1000 ms; target throughput >= 15 FPS.",
        5: "High Reliability",
        6: "Target F1-score >= 85%; false alarms <= 5%.",
        8: "Affordable Deployment",
        9: "Target deployment cost <= $500.",
        11: "Hardware Limit",
        12: "Target device: NVIDIA RTX 3050 Ti with 4 GB VRAM.",
        15: "03/22/2026",
    },
    5: {
        0: "PROPOSED SOLUTION",
        1: "A hybrid pipeline where YOLO detects candidates and a VLM verifies ambiguous cases.",
        4: "03/22/2026",
    },
    6: {
        0: "DUAL-THRESHOLD STRATEGY",
        4: "03/22/2026",
    },
    7: {
        0: "REAL-WORLD TESTING",
        2: "Static Dataset",
        3: "Roboflow DFS Fire v3 - 8,735 images for offline benchmarking.",
        5: "Fire Clips (Dynamic)",
        6: "13 videos used to measure true-positive sensitivity in realistic scenes.",
        8: "Smoke Clips (Hard Negatives)",
        9: "20 videos with headlights, steam, reflections, and lighting noise for false-alarm analysis.",
        16: "03/22/2026",
    },
    8: {
        0: "RESULTS",
        3: "03/22/2026",
    },
    9: {
        0: "QUALITATIVE RESULTS",
        7: "03/22/2026",
    },
    10: {
        0: "LIMITATIONS AND FUTURE WORK",
        4: "Ambiguous Noise",
        5: "Busy night roads or bright reflections can trigger frequent VLM calls and reduce FPS.",
        8: "Object Tracking",
        9: "Use ByteTrack or DeepSORT to suppress moving light sources before VLM verification.",
        12: "VLM Quantization",
        13: "Apply INT8 or INT4 quantization to lower VRAM usage and inference cost.",
        16: "Probabilistic Fusion",
        17: "Replace hard rules with confidence fusion for smoother and more stable decision making.",
        19: "03/22/2026",
    },
    11: {
        0: "THANK YOU",
        3: "03/22/2026",
    },
}


EN_TABLES = {
    3: [
        ["Feature / Metric", "Traditional Sensors (e.g., Hochiki)", "Thermal Cameras (e.g., Hikvision HeatPro)", "Commercial VFD (e.g., Bosch AVIOTEC)"],
        ["Detection Method", "Physical smoke / heat contact", "Infrared heat signature", "Proprietary video analytics"],
        ["Response Time", "Slow", "Very fast", "Fast"],
        ["Hardware Cost", "Low", "Very high", "High"],
        ["False Alarm Control", "Weak in complex spaces", "Medium", "High"],
        ["Scalability", "High", "Low", "Low"],
    ],
    8: [
        ["Group", "YOLO-only (0.70)", "YOLO-only (0.15)", "YOLO + VLM (Hybrid)"],
        ["Fire", "0.1223", "0.5245", "0.4157"],
        ["Smoke", "0.3227", "0.7318", "0.5091"],
        ["Both", "0.5598", "0.9374", "0.8950"],
        ["None / Background", "0.9456", "0.6519", "0.9167"],
        ["OVERALL", "0.6068", "0.6802", "0.7534"],
    ],
}


VI_TEXT = {
    1: {
        0: "THIẾT KẾ HỆ THỐNG PHÁT HIỆN CHÁY DỰA TRÊN AI CHO MÔI TRƯỜNG GIÁM SÁT",
        2: "Nhóm thực hiện",
        4: "Giảng viên hướng dẫn",
        5: "ThS. Vu Hoang Dieu",
        7: "22/03/2026",
    },
    2: {
        0: "PHÁT BIỂU BÀI TOÁN",
        7: "Vì sao cần phát hiện cháy bằng camera",
        9: "Sự cố cháy tại nhà xưởng, bãi đỗ xe, kho hàng hay đường hầm có thể leo thang rất nhanh.",
        10: "Cảm biến khói và nhiệt cần tiếp xúc vật lý nên có thể bỏ lỡ dấu hiệu sớm trong ảnh.",
        11: "Thông gió, dòng khí và hiện tượng tầng khói có thể làm chậm báo động trong không gian lớn.",
        12: "Hệ thống CCTV đã được lắp đặt rộng rãi, tạo cơ hội phát hiện sớm với chi phí hợp lý.",
        13: "22/03/2026",
    },
    3: {
        0: "CÁC GIẢI PHÁP HIỆN CÓ",
        4: "22/03/2026",
    },
    4: {
        0: "RÀNG BUỘC THIẾT KẾ",
        2: "Thời gian thực",
        3: "Độ trễ đầu-cuối <= 1000 ms; tốc độ mục tiêu >= 15 FPS.",
        5: "Độ tin cậy cao",
        6: "Mục tiêu F1-score >= 85%; báo động giả <= 5%.",
        8: "Chi phí hợp lý",
        9: "Mục tiêu chi phí triển khai <= 500 USD.",
        11: "Giới hạn phần cứng",
        12: "Thiết bị mục tiêu: NVIDIA RTX 3050 Ti với 4 GB VRAM.",
        15: "22/03/2026",
    },
    5: {
        0: "GIẢI PHÁP ĐỀ XUẤT",
        1: "Pipeline lai, trong đó YOLO đề xuất ứng viên và VLM xác minh các trường hợp mơ hồ.",
        4: "22/03/2026",
    },
    6: {
        0: "CHIẾN LƯỢC HAI NGƯỠNG",
        4: "22/03/2026",
    },
    7: {
        0: "ĐÁNH GIÁ THỰC TẾ",
        2: "Tập dữ liệu tĩnh",
        3: "Roboflow DFS Fire v3 - 8.735 ảnh để benchmark ngoại tuyến.",
        5: "Fire Clips (động)",
        6: "13 video để đo độ nhạy true-positive trong tình huống thực.",
        8: "Smoke Clips (hard negative)",
        9: "20 video có đèn xe, hơi nước, phản xạ và nhiễu ánh sáng để đánh giá báo động giả.",
        16: "22/03/2026",
    },
    8: {
        0: "KẾT QUẢ",
        3: "22/03/2026",
    },
    9: {
        0: "KẾT QUẢ ĐỊNH TÍNH",
        7: "22/03/2026",
    },
    10: {
        0: "HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN",
        4: "Nhiễu mơ hồ",
        5: "Cảnh đường đêm hay phản xạ mạnh có thể khiến VLM bị gọi liên tục và làm giảm FPS.",
        8: "Theo vết đối tượng",
        9: "Tích hợp ByteTrack hoặc DeepSORT để lọc các nguồn sáng di chuyển trước khi gọi VLM.",
        12: "Lượng tử hóa VLM",
        13: "Áp dụng INT8 hoặc INT4 để giảm VRAM và chi phí suy luận.",
        16: "Kết hợp xác suất",
        17: "Thay quy tắc cứng bằng cơ chế hợp nhất độ tin cậy để quyết định mềm hơn, ổn định hơn.",
        19: "22/03/2026",
    },
    11: {
        0: "XIN CẢM ƠN",
        3: "22/03/2026",
    },
}


VI_TABLES = {
    3: [
        ["Tiêu chí", "Cảm biến truyền thống (ví dụ: Hochiki)", "Camera nhiệt (ví dụ: Hikvision HeatPro)", "VFD thương mại (ví dụ: Bosch AVIOTEC)"],
        ["Cơ chế phát hiện", "Tiếp xúc khói / nhiệt", "Dấu hiệu nhiệt hồng ngoại", "Phân tích video độc quyền"],
        ["Tốc độ đáp ứng", "Chậm", "Rất nhanh", "Nhanh"],
        ["Chi phí phần cứng", "Thấp", "Rất cao", "Cao"],
        ["Kiểm soát báo động giả", "Yếu trong không gian phức tạp", "Trung bình", "Cao"],
        ["Khả năng mở rộng", "Cao", "Thấp", "Thấp"],
    ],
    8: [
        ["Nhóm", "YOLO-only (0.70)", "YOLO-only (0.15)", "YOLO + VLM (Hybrid)"],
        ["Fire", "0.1223", "0.5245", "0.4157"],
        ["Smoke", "0.3227", "0.7318", "0.5091"],
        ["Both", "0.5598", "0.9374", "0.8950"],
        ["None / nền", "0.9456", "0.6519", "0.9167"],
        ["TỔNG", "0.6068", "0.6802", "0.7534"],
    ],
}


def update_shape_text(slide, updates: dict[int, str]) -> None:
    for shape_idx, text in updates.items():
        if shape_idx >= len(slide.shapes):
            continue
        slide.shapes[shape_idx].text = text


def update_tables(slide, tables: list[list[str]]) -> None:
    table_shape = None
    for shape in slide.shapes:
        if shape.has_table:
            table_shape = shape
            break
    if table_shape is None:
        return
    table = table_shape.table
    for r, row in enumerate(tables):
        for c, value in enumerate(row):
            table.cell(r, c).text = value


def build_deck(text_map: dict[int, dict[int, str]], table_map: dict[int, list[list[str]]], output_path: Path) -> None:
    prs = Presentation(str(SOURCE_PPTX))
    for slide_no, updates in text_map.items():
        slide = prs.slides[slide_no - 1]
        update_shape_text(slide, updates)
    for slide_no, table_rows in table_map.items():
        slide = prs.slides[slide_no - 1]
        update_tables(slide, table_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_deck(
        EN_TEXT,
        EN_TABLES,
        OUTPUT_DIR / "Capstone1_English_12min.pptx",
    )
    build_deck(
        VI_TEXT,
        VI_TABLES,
        OUTPUT_DIR / "Capstone1_TiengViet_12phut.pptx",
    )


if __name__ == "__main__":
    main()
