import argparse
import math
from pathlib import Path
from PIL import Image

TILE_W, TILE_H = 490, 430
STEP_X, STEP_Y = 392, 344  # 80% of tile size → 20% overlap


def compute_tiles(img_w, img_h, tile_w, tile_h, step_x, step_y):
    """Return list of (x, y, w, h) crop boxes covering the full image."""
    if img_w <= tile_w:
        cols = 1
    else:
        cols = math.ceil((img_w - tile_w) / step_x) + 1

    if img_h <= tile_h:
        rows = 1
    else:
        rows = math.ceil((img_h - tile_h) / step_y) + 1

    tiles = []
    for row in range(rows):
        for col in range(cols):
            x = min(col * step_x, img_w - tile_w)
            y = min(row * step_y, img_h - tile_h)
            tiles.append((x, y, tile_w, tile_h))
    return tiles


def slice_image(src_path, out_dir, tile_w, tile_h, step_x, step_y):
    """Slice a single image into tiles and save to out_dir."""
    img = Image.open(src_path)
    stem = Path(src_path).stem
    tiles = compute_tiles(img.width, img.height, tile_w, tile_h, step_x, step_y)
    for i, (x, y, w, h) in enumerate(tiles):
        tile = img.crop((x, y, x + w, y + h))
        tile.save(Path(out_dir) / f"{stem}_grid_{i}.jpg", "JPEG", quality=95)


def main():
    parser = argparse.ArgumentParser(description="Slice images into overlapping tiles")
    parser.add_argument("--src", default="counted dataset", help="Source image folder")
    parser.add_argument("--out", default="counted dataset/sliced", help="Output folder")
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = sorted(
        list(src.glob("*.jpg")) + list(src.glob("*.jpeg")) + list(src.glob("*.png"))
    )
    print(f"Slicing {len(images)} image(s) from '{src}' → '{out}'")
    for img_path in images:
        slice_image(str(img_path), str(out), TILE_W, TILE_H, STEP_X, STEP_Y)
        print(f"  Sliced: {img_path.name}")
    print("Done.")


if __name__ == "__main__":
    main()
