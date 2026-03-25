from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


CLASS_COLORS = {
    "fire": (0, 0, 255),
    "smoke": (128, 128, 128),
    "other": (0, 255, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview DFS dataset samples and export annotated images."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="DFS-FIRE-SMOKE-Dataset",
        help="Path to DFS dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/dfs_preview",
        help="Directory to save preview outputs.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=12,
        help="Number of samples for preview if full dataset is available.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(img, (x, y - 18), (x + 140, y + 2), color, -1)
    cv2.putText(
        img,
        text,
        (x + 4, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def draw_voc_boxes(image_bgr: np.ndarray, xml_path: Path) -> np.ndarray:
    out = image_bgr.copy()
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox = obj.find("bndbox")
        if name_el is None or bbox is None:
            continue
        cls = name_el.text.strip().lower()
        xmin = int(float(bbox.findtext("xmin", "0")))
        ymin = int(float(bbox.findtext("ymin", "0")))
        xmax = int(float(bbox.findtext("xmax", "0")))
        ymax = int(float(bbox.findtext("ymax", "0")))
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(out, (xmin, ymin), (xmax, ymax), color, 2)
        draw_label(out, cls, xmin, max(20, ymin), color)
    return out


def make_grid(images: list[np.ndarray], cols: int = 3, cell_w: int = 500) -> np.ndarray:
    if not images:
        raise ValueError("No images to build grid.")

    resized = []
    for img in images:
        h, w = img.shape[:2]
        scale = cell_w / float(w)
        nh = max(1, int(round(h * scale)))
        resized.append(cv2.resize(img, (cell_w, nh), interpolation=cv2.INTER_AREA))

    rows = []
    for i in range(0, len(resized), cols):
        chunk = resized[i : i + cols]
        max_h = max(x.shape[0] for x in chunk)
        padded = []
        for x in chunk:
            pad_bottom = max_h - x.shape[0]
            if pad_bottom > 0:
                x = cv2.copyMakeBorder(
                    x, 0, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
                )
            padded.append(x)
        while len(padded) < cols:
            padded.append(np.zeros((max_h, cell_w, 3), dtype=np.uint8))
        rows.append(cv2.hconcat(padded))
    return cv2.vconcat(rows)


def list_images(root: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in exts])


def preview_full_voc_dataset(
    dataset_root: Path, output_dir: Path, num_samples: int, seed: int
) -> bool:
    ann_files = sorted(dataset_root.rglob("*.xml"))
    if not ann_files:
        return False

    random.seed(seed)
    chosen = random.sample(ann_files, min(num_samples, len(ann_files)))
    rendered: list[np.ndarray] = []
    for idx, xml_path in enumerate(chosen, start=1):
        # Heuristic: locate image with same stem.
        candidates = list(xml_path.parent.glob(f"{xml_path.stem}.*"))
        image_path = None
        for c in candidates:
            if c.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                image_path = c
                break
        if image_path is None:
            candidates = list(dataset_root.rglob(f"{xml_path.stem}.*"))
            for c in candidates:
                if c.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    image_path = c
                    break
        if image_path is None:
            continue

        img = cv2.imread(str(image_path))
        if img is None:
            continue
        vis = draw_voc_boxes(img, xml_path)
        out_path = output_dir / f"voc_sample_{idx:03d}_{xml_path.stem}.jpg"
        cv2.imwrite(str(out_path), vis)
        rendered.append(vis)

    if not rendered:
        return False
    grid = make_grid(rendered, cols=3, cell_w=420)
    cv2.imwrite(str(output_dir / "voc_preview_grid.jpg"), grid)
    return True


def preview_figure_examples(dataset_root: Path, output_dir: Path) -> bool:
    fig_dir = dataset_root / "Figure"
    if not fig_dir.exists():
        return False
    image_paths = list_images(fig_dir)
    if not image_paths:
        return False

    rendered: list[np.ndarray] = []
    for image_path in image_paths:
        img = cv2.imread(str(image_path))
        if img is None:
            continue
        cls = image_path.stem.lower()
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        vis = img.copy()
        draw_label(vis, cls, 10, 26, color)
        out_path = output_dir / f"figure_{image_path.name}"
        cv2.imwrite(str(out_path), vis)
        rendered.append(vis)

    if not rendered:
        return False
    grid = make_grid(rendered, cols=2, cell_w=560)
    cv2.imwrite(str(output_dir / "figure_preview_grid.jpg"), grid)
    return True


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    used_full = preview_full_voc_dataset(
        dataset_root=dataset_root,
        output_dir=output_dir,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    if used_full:
        print(f"[OK] Full VOC preview generated at: {output_dir}")
        return

    used_figure = preview_figure_examples(dataset_root, output_dir)
    if used_figure:
        print("[WARN] Full dataset not found. Generated preview from Figure examples only.")
        print(f"[OK] Figure preview generated at: {output_dir}")
        return

    raise SystemExit(
        "No DFS images found. Download full dataset and place it under dataset root, then re-run."
    )


if __name__ == "__main__":
    main()
