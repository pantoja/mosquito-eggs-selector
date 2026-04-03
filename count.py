"""
count.py — merge tile-level detections into full-image counts with NMS.

Reads the .txt label files produced by label.py in a sliced folder,
converts tile-relative coordinates to full-image pixel coordinates,
applies Non-Maximum Suppression to remove duplicates caused by overlapping
tiles, and reports a final egg count per source image.

Usage:
    python count.py
    python count.py --tiles "counted dataset/sliced" --source "counted dataset"
    python count.py --iou 0.3  # NMS IoU threshold (lower = more aggressive merging)
"""

import argparse
import math
from pathlib import Path

import numpy as np
import supervision as sv
from PIL import Image

TILE_W, TILE_H = 490, 430
STEP_X, STEP_Y = 392, 344


def num_cols(img_w: int) -> int:
    if img_w <= TILE_W:
        return 1
    return math.ceil((img_w - TILE_W) / STEP_X) + 1


def tile_offset(grid_n: int, img_w: int, img_h: int):
    """Return (x, y) pixel offset of tile N in the full image."""
    cols = num_cols(img_w)
    col = grid_n % cols
    row = grid_n // cols
    x = min(col * STEP_X, img_w - TILE_W)
    y = min(row * STEP_Y, img_h - TILE_H)
    return x, y


def read_tile_boxes(txt_path: Path, img_w: int, img_h: int) -> list:
    """Read YOLO boxes from a tile .txt and return as xyxy in full-image pixels."""
    text = txt_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    grid_n = int(txt_path.stem.rsplit("_grid_", 1)[-1])
    x_off, y_off = tile_offset(grid_n, img_w, img_h)
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = x_off + (cx - bw / 2) * TILE_W
        y1 = y_off + (cy - bh / 2) * TILE_H
        x2 = x_off + (cx + bw / 2) * TILE_W
        y2 = y_off + (cy + bh / 2) * TILE_H
        boxes.append([x1, y1, x2, y2])
    return boxes


def count_image(stem: str, tile_dir: Path, source_dir: Path, iou: float):
    src = source_dir / f"{stem}.jpg"
    img_w, img_h = Image.open(src).size

    all_boxes = []
    for txt in sorted(tile_dir.glob(f"{stem}_grid_*.txt")):
        all_boxes.extend(read_tile_boxes(txt, img_w, img_h))

    if not all_boxes:
        return 0

    xyxy = np.array(all_boxes, dtype=float)
    detections = sv.Detections(
        xyxy=xyxy,
        confidence=np.ones(len(xyxy)),
        class_id=np.zeros(len(xyxy), dtype=int),
    )
    detections = detections.with_nms(threshold=iou)
    return len(detections)


def main():
    parser = argparse.ArgumentParser(description="Count eggs across tiles with NMS deduplication")
    parser.add_argument("--tiles", default="counted dataset/sliced", help="Folder with tile .txt files")
    parser.add_argument("--source", default="counted dataset", help="Folder with original full images")
    parser.add_argument("--iou", type=float, default=0.3, help="NMS IoU threshold (default: 0.3)")
    args = parser.parse_args()

    tile_dir = Path(args.tiles)
    source_dir = Path(args.source)

    stems = sorted({
        txt.stem.rsplit("_grid_", 1)[0]
        for txt in tile_dir.glob("*_grid_*.txt")
    })

    if not stems:
        print("No tile label files found.")
        return

    total = 0
    for stem in stems:
        count = count_image(stem, tile_dir, source_dir, args.iou)
        print(f"  {stem}: {count} egg(s)")
        total += count

    print(f"\nTotal across all images: {total} egg(s)")
    print(f"(NMS IoU threshold: {args.iou})")


if __name__ == "__main__":
    main()
