from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.4f}"


def fmt_ms(value: float) -> str:
    return f"{value:.2f}"


def add_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(16)


def add_meta(doc: Document, lines: list[str]) -> None:
    for line in lines:
        p = doc.add_paragraph()
        p.style = "Normal"
        p.add_run(line)


def add_result_table(doc: Document, heading: str, rows: list[dict]) -> None:
    doc.add_paragraph().add_run(heading).bold = True
    table = doc.add_table(rows=1, cols=11)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    headers = [
        "Mode",
        "VLM",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "FP",
        "FN",
        "TN",
        "Latency (ms/image)",
        "VLM Positive Images",
    ]
    for cell, header in zip(table.rows[0].cells, headers):
        cell.text = header

    for row in rows:
        cells = table.add_row().cells
        cells[0].text = row["mode"]
        cells[1].text = row["vlm"]
        cells[2].text = fmt(row["precision"])
        cells[3].text = fmt(row["recall"])
        cells[4].text = fmt(row["f1"])
        cells[5].text = str(row["tp"])
        cells[6].text = str(row["fp"])
        cells[7].text = str(row["fn"])
        cells[8].text = str(row["tn"])
        cells[9].text = fmt_ms(row["latency_ms"])
        cells[10].text = row["vlm_positive_images"]


def build_rows(yolo_only: dict, florence: dict, smol: dict) -> list[dict]:
    return [
        {
            "mode": "YOLO-only",
            "vlm": "-",
            "precision": yolo_only["precision"],
            "recall": yolo_only["recall"],
            "f1": yolo_only["f1"],
            "tp": yolo_only["tp"],
            "fp": yolo_only["fp"],
            "fn": yolo_only["fn"],
            "tn": yolo_only["tn"],
            "latency_ms": yolo_only["avg_latency_ms"],
            "vlm_positive_images": "-",
        },
        {
            "mode": "YOLO + Florence",
            "vlm": florence["settings"]["vlm_model"],
            "precision": florence["yolo_vlm_gate"]["precision"],
            "recall": florence["yolo_vlm_gate"]["recall"],
            "f1": florence["yolo_vlm_gate"]["f1"],
            "tp": florence["yolo_vlm_gate"]["tp"],
            "fp": florence["yolo_vlm_gate"]["fp"],
            "fn": florence["yolo_vlm_gate"]["fn"],
            "tn": florence["yolo_vlm_gate"]["tn"],
            "latency_ms": florence["yolo_vlm_gate"]["avg_latency_ms"],
            "vlm_positive_images": str(florence["yolo_vlm_gate"]["vlm_positive_images"]),
        },
        {
            "mode": "YOLO + SmolVLM",
            "vlm": smol["settings"]["vlm_model"],
            "precision": smol["yolo_vlm_gate"]["precision"],
            "recall": smol["yolo_vlm_gate"]["recall"],
            "f1": smol["yolo_vlm_gate"]["f1"],
            "tp": smol["yolo_vlm_gate"]["tp"],
            "fp": smol["yolo_vlm_gate"]["fp"],
            "fn": smol["yolo_vlm_gate"]["fn"],
            "tn": smol["yolo_vlm_gate"]["tn"],
            "latency_ms": smol["yolo_vlm_gate"]["avg_latency_ms"],
            "vlm_positive_images": str(smol["yolo_vlm_gate"]["vlm_positive_images"]),
        },
    ]


def main() -> None:
    trained_florence = load_json(ROOT / "runs" / "train" / "yolo11n_roboflow_full_e50" / "vlm_gate_eval_florence_fixed.json")
    trained_smol = load_json(ROOT / "runs" / "train" / "yolo11n_roboflow_full_e50" / "vlm_gate_eval_smolvlm_rerun.json")
    original_florence = load_json(ROOT / "runs" / "train" / "yolov8s_fire_smoke_original" / "vlm_gate_eval_florence_fixed.json")
    original_smol = load_json(ROOT / "runs" / "train" / "yolov8s_fire_smoke_original" / "vlm_gate_eval_smolvlm.json")

    trained_rows = build_rows(trained_smol["yolo_only"], trained_florence, trained_smol)
    original_rows = build_rows(original_smol["yolo_only"], original_florence, original_smol)

    doc = Document()
    add_title(doc, "Bang So Sanh YOLO va YOLO + VLM")
    add_meta(
        doc,
        [
            "Metric family: image-level / alert-style evaluation",
            "Dataset: data/raw/roboflow_dfs_fire_v3/test",
            "So anh test: 884",
        ],
    )

    add_result_table(doc, "1. YOLO11n da train (50 epochs) va 2 VLM", trained_rows)
    doc.add_paragraph()
    add_result_table(doc, "2. YOLO ban dau cua project va 2 VLM", original_rows)

    doc.add_paragraph()
    doc.add_paragraph("Nhan xet nhanh:")
    doc.add_paragraph("- YOLO-only van la lua chon thuc dung nhat tren bo test nay.")
    doc.add_paragraph("- SmolVLM gate giu recall tot hon Florence, nhung latency cao hon rat nhieu.")
    doc.add_paragraph("- Florence gate hien tai rat bao thu, nen lam giam recall manh.")

    out_path = ROOT / "docs" / "YOLO_VLM_RESULTS_TABLE.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print("docs/YOLO_VLM_RESULTS_TABLE.docx")


if __name__ == "__main__":
    main()
