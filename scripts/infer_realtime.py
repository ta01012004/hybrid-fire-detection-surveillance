from __future__ import annotations

import argparse
import json

from fire_e2e.config import load_config
from fire_e2e.pipeline import run_realtime_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run realtime E2E fire/smoke detection.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to yaml config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    stats = run_realtime_pipeline(cfg)
    print(json.dumps(stats.__dict__, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
