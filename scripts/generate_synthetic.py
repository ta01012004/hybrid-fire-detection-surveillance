from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm

from fire_e2e.data import SynthConfig, SyntheticFireSmokeGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic fire/smoke images.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory with clean parking images.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for synthesized outputs.")
    parser.add_argument("--prompt", type=str, default="car on fire with thick smoke, realistic CCTV scene")
    parser.add_argument("--inpaint-model-id", type=str, required=True)
    parser.add_argument("--controlnet-model-id", type=str, required=True)
    parser.add_argument("--detector-weights", type=str, default="yolov8s.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    cfg = SynthConfig(
        inpaint_model_id=args.inpaint_model_id,
        controlnet_model_id=args.controlnet_model_id,
        detector_weights=args.detector_weights,
        device=args.device,
        dtype=args.dtype,
    )
    generator = SyntheticFireSmokeGenerator(cfg)

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        image_paths.extend(Path(args.input_dir).glob(ext))
    image_paths = sorted(image_paths)
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    manifest: list[dict] = []
    for idx, image_path in enumerate(tqdm(image_paths, desc="Synthesizing")):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue

        try:
            synth, mask = generator.synthesize(
                image_bgr=frame,
                prompt=args.prompt,
                seed=args.seed + idx,
            )
        except Exception as exc:
            manifest.append({"image": image_path.name, "status": "failed", "error": str(exc)})
            continue

        out_img = out_dir / image_path.name
        out_mask = mask_dir / f"{image_path.stem}_mask.png"
        cv2.imwrite(str(out_img), synth)
        cv2.imwrite(str(out_mask), mask)
        manifest.append(
            {
                "image": image_path.name,
                "status": "ok",
                "synth_path": str(out_img),
                "mask_path": str(out_mask),
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Generated {sum(1 for x in manifest if x['status'] == 'ok')} / {len(manifest)} images")


if __name__ == "__main__":
    main()
