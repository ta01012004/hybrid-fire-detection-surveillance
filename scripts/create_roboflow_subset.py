from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a reduced Roboflow YOLO subset.")
    parser.add_argument("--source", type=str, required=True, help="Source Roboflow YOLO dataset root.")
    parser.add_argument("--output", type=str, required=True, help="Output subset dataset root.")
    parser.add_argument("--fraction", type=float, default=1 / 3, help="Fraction to keep per split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_data_yaml(dataset_root: Path) -> dict:
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml at {data_yaml}")
    return yaml.safe_load(data_yaml.read_text(encoding="utf-8"))


def collect_split_items(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    items: list[tuple[Path, Path]] = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        items.append((image_path, label_path))
    return items


def categorize_label(label_path: Path) -> str:
    if not label_path.exists():
        return "background"
    classes = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        classes.add(parts[0])
    if not classes:
        return "background"
    if classes == {"0"}:
        return "fire_only"
    if classes == {"1"}:
        return "smoke_only"
    return "fire_smoke"


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_subset(items: list[tuple[Path, Path]], out_images: Path, out_labels: Path) -> None:
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in items:
        shutil.copy2(image_path, out_images / image_path.name)
        if label_path.exists():
            shutil.copy2(label_path, out_labels / label_path.name)
        else:
            (out_labels / f"{image_path.stem}.txt").write_text("", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    source_root = Path(args.source).resolve()
    output_root = Path(args.output).resolve()
    data = load_data_yaml(source_root)

    ensure_clean_dir(output_root)

    split_aliases = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }

    summary: dict[str, dict[str, int]] = {}

    for yaml_split, folder_split in split_aliases.items():
        images_dir = source_root / folder_split / "images"
        labels_dir = source_root / folder_split / "labels"
        items = collect_split_items(images_dir, labels_dir)

        buckets: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
        for image_path, label_path in items:
            buckets[categorize_label(label_path)].append((image_path, label_path))

        chosen: list[tuple[Path, Path]] = []
        split_summary: dict[str, int] = {}
        for category, bucket_items in sorted(buckets.items()):
            random.shuffle(bucket_items)
            keep = max(1, round(len(bucket_items) * args.fraction)) if bucket_items else 0
            selected = bucket_items[:keep]
            chosen.extend(selected)
            split_summary[category] = len(selected)

        chosen.sort(key=lambda pair: pair[0].name)
        copy_subset(
            chosen,
            output_root / folder_split / "images",
            output_root / folder_split / "labels",
        )
        split_summary["total"] = len(chosen)
        summary[folder_split] = split_summary

    subset_yaml = {
        "names": data["names"],
        "nc": data["nc"],
        "roboflow": data.get("roboflow", {}),
        "train": "../train/images",
        "val": "../valid/images",
        "test": "../test/images",
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(subset_yaml, sort_keys=False), encoding="utf-8")
    (output_root / "subset_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
