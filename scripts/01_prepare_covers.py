"""Prepare standardized covers and cover-level train/validation/test splits."""
from __future__ import annotations

import argparse
from pathlib import Path

from steg.config import load_config
from steg.data_prep import prepare_covers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config); root = cfg["project_root"]
    n = cfg["data"]["smoke_n_covers"] if args.smoke else cfg["data"]["n_covers"]
    raw = root / cfg["paths"]["raw_covers"]
    frame = prepare_covers(raw, root / cfg["paths"]["covers"], root / "data/splits.csv",
                           cfg["data"]["image_size"], cfg["seed"], n,
                           cfg["data"]["split"])
    print(f"Phase 1 complete: {len(frame)} covers; splits={frame.split.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
