from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_SPLITS = ("train", "val", "test")
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "trn": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
    "eval": "test",
}
CLASS_TO_ID = {
    "fire": 0,
    "smoke": 1,
}


@dataclass
class DatasetItem:
    split: str
    image_path: Path
    label_lines: list[str]
    source_name: str
    source_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a combined YOLO dataset from Roboflow and DFS-FIRE-SMOKE sources."
    )
    parser.add_argument(
        "--roboflow-dir",
        type=str,
        required=True,
        help="Path to the Roboflow export root (YOLO format).",
    )
    parser.add_argument(
        "--dfs-dir",
        type=str,
        required=True,
        help="Path to the DFS dataset root (Pascal VOC XML annotations).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/fire_smoke_combined",
        help="Directory where the merged YOLO dataset will be written.",
    )
    parser.add_argument(
        "--keep-other-as-empty-negative",
        action="store_true",
        help="Keep DFS images whose annotations only contain the 'other' class as empty-label negatives.",
    )
    return parser.parse_args()


def resolve_split(name: str | None) -> str | None:
    if not name:
        return None
    key = name.strip().lower()
    return SPLIT_ALIASES.get(key)


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    for split in VALID_SPLITS:
        (path / "images" / split).mkdir(parents=True, exist_ok=True)
        (path / "labels" / split).mkdir(parents=True, exist_ok=True)


def deterministic_split(source_id: str) -> str:
    bucket = int(hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def safe_copy_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_label_file(destination: Path, lines: list[str]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if text:
        text += "\n"
    destination.write_text(text, encoding="utf-8")


def make_output_stem(source_name: str, source_id: str) -> str:
    digest = hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:10]
    stem = Path(source_id).stem.replace(" ", "_")
    return f"{source_name}_{stem}_{digest}"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def find_roboflow_data_yaml(root: Path) -> Path:
    candidates = [root / "data.yaml", root / "data.yml"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find Roboflow data.yaml under {root}. Export the dataset in YOLO format first."
    )


def iter_images(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def label_path_for_yolo_image(image_path: Path) -> Path:
    if "images" not in image_path.parts:
        raise ValueError(f"Cannot derive label path from image path: {image_path}")
    parts = list(image_path.parts)
    idx = parts.index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_roboflow_items(root: Path) -> list[DatasetItem]:
    data_yaml = find_roboflow_data_yaml(root)
    config = load_yaml(data_yaml)
    base_path = Path(config.get("path", root))
    if not base_path.is_absolute():
        base_path = (data_yaml.parent / base_path).resolve()

    items: list[DatasetItem] = []
    for key in ("train", "val", "valid", "test"):
        split = resolve_split(key)
        if split is None or key not in config:
            continue

        image_dir = Path(config[key])
        if not image_dir.is_absolute():
            image_dir = (base_path / image_dir).resolve()
        if image_dir.name != "images" and (image_dir / "images").exists():
            image_dir = image_dir / "images"

        for image_path in iter_images(image_dir):
            label_path = label_path_for_yolo_image(image_path)
            label_lines = label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []
            source_id = str(image_path.relative_to(root))
            items.append(
                DatasetItem(
                    split=split,
                    image_path=image_path,
                    label_lines=label_lines,
                    source_name="roboflow",
                    source_id=source_id,
                )
            )
    if not items:
        raise RuntimeError(
            f"No YOLO images were found under {root}. Expected a Roboflow YOLO export with train/valid/test folders."
        )
    return items


def infer_image_for_xml(xml_path: Path, filename: str | None) -> Path | None:
    candidates: list[Path] = []
    if filename:
        candidates.append(xml_path.parent / filename)
    for ext in IMAGE_EXTENSIONS:
        candidates.append(xml_path.with_suffix(ext))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def convert_voc_xml_to_yolo_lines(xml_path: Path) -> tuple[Path, list[str], bool]:
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    image_path = infer_image_for_xml(xml_path, filename)
    if image_path is None:
        raise FileNotFoundError(f"Could not find image file for annotation: {xml_path}")

    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in annotation: {xml_path}")
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in annotation: {xml_path}")

    lines: list[str] = []
    saw_other_only = True
    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip().lower()
        if class_name not in CLASS_TO_ID:
            continue
        saw_other_only = False
        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        xmin = float(bbox.findtext("xmin", "0"))
        ymin = float(bbox.findtext("ymin", "0"))
        xmax = float(bbox.findtext("xmax", "0"))
        ymax = float(bbox.findtext("ymax", "0"))
        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        lines.append(
            f"{CLASS_TO_ID[class_name]} "
            f"{x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )

    return image_path, lines, saw_other_only and not lines


def detect_split_from_path(path: Path) -> str | None:
    for part in path.parts:
        split = resolve_split(part)
        if split:
            return split
    return None


def load_dfs_items(root: Path, keep_other_as_empty_negative: bool) -> list[DatasetItem]:
    xml_files = sorted(root.rglob("*.xml"))
    if not xml_files:
        raise RuntimeError(
            f"No Pascal VOC XML annotations were found under {root}. Download and extract the DFS dataset first."
        )

    items: list[DatasetItem] = []
    for xml_path in xml_files:
        image_path, label_lines, is_other_only = convert_voc_xml_to_yolo_lines(xml_path)
        if is_other_only and not keep_other_as_empty_negative:
            continue
        relative_id = str(xml_path.relative_to(root))
        split = detect_split_from_path(xml_path) or deterministic_split(relative_id)
        items.append(
            DatasetItem(
                split=split,
                image_path=image_path,
                label_lines=label_lines,
                source_name="dfs",
                source_id=relative_id,
            )
        )
    if not items:
        raise RuntimeError(
            "DFS annotations were found, but none produced usable fire/smoke labels. "
            "Re-run with --keep-other-as-empty-negative if you want to keep 'other'-only images."
        )
    return items


def write_combined_dataset(items: list[DatasetItem], output_dir: Path) -> dict:
    ensure_clean_dir(output_dir)

    summary = {
        "total_images": 0,
        "by_split": {split: 0 for split in VALID_SPLITS},
        "by_source": {},
        "labels_written": 0,
    }

    for item in items:
        output_stem = make_output_stem(item.source_name, item.source_id)
        image_destination = output_dir / "images" / item.split / f"{output_stem}{item.image_path.suffix.lower()}"
        label_destination = output_dir / "labels" / item.split / f"{output_stem}.txt"

        safe_copy_image(item.image_path, image_destination)
        write_label_file(label_destination, item.label_lines)

        summary["total_images"] += 1
        summary["by_split"][item.split] += 1
        summary["labels_written"] += len(item.label_lines)
        summary["by_source"].setdefault(item.source_name, 0)
        summary["by_source"][item.source_name] += 1

    data_yaml = {
        "path": output_dir.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "fire",
            1: "smoke",
        },
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()

    roboflow_dir = Path(args.roboflow_dir).resolve()
    dfs_dir = Path(args.dfs_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not roboflow_dir.exists():
        raise FileNotFoundError(
            f"Roboflow dataset directory not found: {roboflow_dir}. "
            "Export the Roboflow dataset in YOLO format and point --roboflow-dir to it."
        )
    if not dfs_dir.exists():
        raise FileNotFoundError(
            f"DFS dataset directory not found: {dfs_dir}. "
            "Download the DFS archive from the upstream link and point --dfs-dir to the extracted folder."
        )

    items = []
    items.extend(load_roboflow_items(roboflow_dir))
    items.extend(load_dfs_items(dfs_dir, keep_other_as_empty_negative=args.keep_other_as_empty_negative))
    summary = write_combined_dataset(items, output_dir)
    print(json.dumps({"output_dir": str(output_dir), **summary}, indent=2))


if __name__ == "__main__":
    main()
