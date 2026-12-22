#!/usr/bin/env python3
"""Convert authorized ImageNet-1K validation Parquet shards to an ImageFolder."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=REPO_ROOT / "data" / "imagenet-1k-hf" / "data")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "imagenet-1k" / "val")
    args = parser.parse_args()
    paths = sorted(args.shards.glob("validation-*.parquet"))
    if len(paths) != 14:
        raise RuntimeError(f"Expected 14 validation shards in {args.shards}, found {len(paths)}")
    args.output.mkdir(parents=True, exist_ok=True)
    seen = 0
    for path in paths:
        table = pq.read_table(path, columns=["image", "label"])
        labels = table["label"].to_pylist()
        images = table["image"].to_pylist()
        for image_record, label in zip(images, labels, strict=True):
            class_dir = args.output / f"{int(label):04d}"
            class_dir.mkdir(exist_ok=True)
            target = class_dir / f"val_{seen:08d}.jpg"
            if not target.exists():
                payload = image_record.get("bytes") if isinstance(image_record, dict) else image_record
                with Image.open(io.BytesIO(payload)) as image:
                    image.verify()
                target.write_bytes(payload)
            seen += 1
        print(f"{path.name}: cumulative images={seen}", flush=True)
    class_dirs = [p for p in args.output.iterdir() if p.is_dir()]
    if seen != 50000 or len(class_dirs) != 1000:
        raise RuntimeError(f"Conversion produced {seen} images across {len(class_dirs)} classes")
    print(f"Verified {seen} images across {len(class_dirs)} classes at {args.output}")


if __name__ == "__main__":
    main()
