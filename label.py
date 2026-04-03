# label.py
"""
Egg detection using SAM (micro_sam) automatic mask generation.

Workflow:
    1. python slice.py          — slice full images into 490×430 tiles
    2. python label.py          — detect eggs in each tile (this script)
    3. python count.py          — merge tiles and count eggs per full image
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── Tunable constants ──────────────────────────────────────────────────────────
# Tile dimensions — must match slice.py exactly.
TILE_W = 490
TILE_H = 430

# How densely SAM samples the image looking for objects.
# Higher = finds more small things, but slower. SAM default is 32.
# We use 64 so we don't miss eggs that fall between sample points.
POINTS_PER_SIDE = 64

# How confident SAM must be to keep a mask (0–1 scale).
# Lower = keeps more detections, including uncertain ones.
# SAM default is 0.88; we lower it so marginal-but-real eggs are kept.
PRED_IOU_THRESH = 0.60

# Smallest mask area in pixels to keep at all.
# Anything under this is almost certainly noise or a dust speck.
MIN_AREA = 30

# If a bounding box is wider or taller than this fraction of the tile,
# it is too large to be an egg. 0.15 = 15% of tile width/height.
MAX_BOX_FRACTION = 0.15

# Hard cap on egg bounding box size in pixels.
# Eggs are ≤ 25×12 px at native resolution; since orientation varies,
# both dimensions are capped at 25 px (the longer-axis upper bound).
MAX_EGG_DIM = 25

# Minimum bounding box size in pixels.
# A box smaller than this in any dimension is noise, not an egg.
MIN_EGG_DIM = 4

# Maximum aspect ratio: max(width, height) / min(width, height).
# Eggs are 2:1 – 3:1. Substrate fibres are 6:1 or more, so we cut at 5.
MAX_ASPECT_RATIO = 5.0


# ── Pure functions (no model required) ────────────────────────────────────────

def filter_masks(masks, tile_w=TILE_W, tile_h=TILE_H,
                 min_area=MIN_AREA, max_box_fraction=MAX_BOX_FRACTION):
    """
    Return only the SAM masks that look like eggs.

    Each mask dict has a 'bbox' field: [x, y, width, height] in pixels
    (top-left origin), and an 'area' field (number of mask pixels).
    Filters are applied in cheapest-first order.
    """
    kept = []
    for m in masks:
        x, y, w, h = m["bbox"]

        # Reject masks too small to be an egg (noise, dust).
        if m["area"] < min_area:
            continue

        # Reject if either dimension is below the minimum egg size.
        if w < MIN_EGG_DIM or h < MIN_EGG_DIM:
            continue

        # Reject if either dimension exceeds the egg size hard cap.
        if w > MAX_EGG_DIM or h > MAX_EGG_DIM:
            continue

        # This check is redundant at standard tile sizes (0.15 × 490 = 73.5 px >> MAX_EGG_DIM),
        # but provides a useful safety net if tiles are ever resized below ~167 px.
        if w > max_box_fraction * tile_w or h > max_box_fraction * tile_h:
            continue

        # Reject elongated objects (fibres, shadows) by aspect ratio.
        aspect = max(w, h) / min(w, h)
        if aspect > MAX_ASPECT_RATIO:
            continue

        kept.append(m)
    return kept


def masks_to_yolo(masks, tile_w=TILE_W, tile_h=TILE_H):
    """
    Convert SAM mask bboxes to YOLO normalized [cx, cy, w, h] format.

    SAM bbox: [x, y, w, h] in pixels, top-left origin.
    YOLO:     [cx, cy, w, h] normalized to [0, 1] relative to tile size.
    """
    boxes = []
    for m in masks:
        x, y, w, h = m["bbox"]
        cx = (x + w / 2) / tile_w
        cy = (y + h / 2) / tile_h
        boxes.append([cx, cy, w / tile_w, h / tile_h])
    return boxes


def write_yolo_labels(image_path, boxes):
    """Write YOLO-format .txt alongside image_path. boxes: [[cx, cy, w, h], ...]"""
    label_path = Path(image_path).with_suffix(".txt")
    lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def draw_and_save(image_path, boxes):
    """Draw bounding boxes on image and save to a 'drawn eggs/' subfolder."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cv2.imread could not read: {image_path}")
    if not boxes:
        return
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    drawn_dir = Path(image_path).parent / "drawn eggs"
    drawn_dir.mkdir(exist_ok=True)
    out_path = drawn_dir / f"{Path(image_path).stem}_labeled.jpg"
    success = cv2.imwrite(str(out_path), img)
    if not success:
        print(f"  Warning: could not write visualization to {out_path}")


def save_masks_png(image_path, masks):
    """
    Save a combined binary PNG of all egg masks to a 'masks/' subfolder.

    All kept masks are merged into one image: egg pixels = 255, background = 0.
    Only called when --save-masks is set.
    """
    if not masks:
        return
    combined = np.zeros(masks[0]["segmentation"].shape, dtype=np.uint8)
    for m in masks:
        combined[m["segmentation"]] = 255
    masks_dir = Path(image_path).parent / "masks"
    masks_dir.mkdir(exist_ok=True)
    out_path = masks_dir / f"{Path(image_path).stem}_masks.png"
    Image.fromarray(combined).save(str(out_path))


# ── Model loading (imports micro_sam lazily so tests don't need it) ────────────

def load_model(model_type, checkpoint_path=None):
    """
    Load a SAM model via micro_sam.

    model_type: which SAM backbone to use.
        Light (good for local machine): 'vit_tiny' (~40 MB), 'vit_b' (~375 MB)
        Heavy (better accuracy, needs more RAM/GPU): 'vit_l' (~1.2 GB), 'vit_h' (~2.5 GB)

    checkpoint_path: path to a local .pth file.
        Leave as None and micro_sam downloads the model automatically to
        ~/.cache/micro_sam/models/ on first use.

    Returns the SAM model object (not the predictor wrapper).
    """
    from micro_sam.util import get_sam_model
    # get_sam_model returns (sam_model, sam_predictor); we only need the model here.
    sam, _ = get_sam_model(model_type=model_type, checkpoint_path=checkpoint_path)
    return sam


def build_generator(sam, points_per_side=POINTS_PER_SIDE,
                    pred_iou_thresh=PRED_IOU_THRESH, min_area=MIN_AREA):
    """
    Build SAM's automatic mask generator with settings tuned for small eggs.

    points_per_side: sampling grid density. Higher = more small objects found, slower.
        Default SAM is 32; we use 64 for better tiny-egg detection.

    pred_iou_thresh: minimum predicted mask quality SAM must have to keep a result.
        Lower = more permissive. SAM default is 0.88; we use 0.60.

    min_area: minimum mask area in pixels, applied internally by SAM before
        our own filter_masks step runs.
    """
    # segment_anything is a required dependency alongside micro_sam.
    # Install with: pip install segment-anything
    from segment_anything import SamAutomaticMaskGenerator
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        min_mask_region_area=min_area,
    )


# ── Orchestration ─────────────────────────────────────────────────────────────

def label_folder(folder, model_type="vit_b", checkpoint_path=None,
                 points_per_side=POINTS_PER_SIDE, pred_iou_thresh=PRED_IOU_THRESH,
                 min_area=MIN_AREA, max_box_fraction=MAX_BOX_FRACTION,
                 save_masks=False):
    folder = Path(folder)
    print(f"Loading SAM model '{model_type}'...")
    sam = load_model(model_type, checkpoint_path)
    generator = build_generator(sam, points_per_side, pred_iou_thresh, min_area)

    images = sorted(
        img for img in folder.glob("*.jpg")
        # Skip visualization outputs (_labeled.jpg) that may exist in the same folder.
        if not img.stem.endswith("_labeled")
    )
    print(f"Processing {len(images)} tile(s) in '{folder}'...")

    for img_path in images:
        # SAM requires RGB input; PIL opens in RGB by default.
        image_rgb = np.array(Image.open(img_path).convert("RGB"))
        tile_h, tile_w = image_rgb.shape[:2]

        # Run automatic mask generation — returns a list of mask dicts.
        raw_masks = generator.generate(image_rgb)

        # Keep only masks that match egg size and shape.
        egg_masks = filter_masks(raw_masks, tile_w, tile_h, min_area, max_box_fraction)

        # Convert to YOLO normalized format.
        boxes = masks_to_yolo(egg_masks, tile_w, tile_h)

        write_yolo_labels(str(img_path), boxes)
        draw_and_save(str(img_path), boxes)

        if save_masks:
            save_masks_png(str(img_path), egg_masks)

        print(f"  {img_path.name}: {len(boxes)} detection(s)")

    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Auto-label tile images with SAM for Aedes aegypti egg detection"
    )
    parser.add_argument(
        "--folder", default="counted dataset/sliced",
        # The folder of tile images produced by slice.py.
        help="Folder with tile images to label (default: 'counted dataset/sliced')"
    )
    parser.add_argument(
        "--model", default="vit_b",
        # Which SAM backbone to use.
        # Light (run locally): vit_tiny (~40 MB), vit_b (~375 MB, default).
        # Heavy (run on VM for better results): vit_l (~1.2 GB), vit_h (~2.5 GB).
        help="SAM model type: vit_tiny | vit_b | vit_l | vit_h (default: vit_b)"
    )
    parser.add_argument(
        "--checkpoint", default=None,
        # Path to a local SAM .pth model file.
        # If not given, micro_sam downloads it automatically the first time
        # and caches it in ~/.cache/micro_sam/models/.
        help="Path to local SAM checkpoint .pth file (auto-downloaded if omitted)"
    )
    parser.add_argument(
        "--points-per-side", type=int, default=POINTS_PER_SIDE,
        # How densely SAM scans the image. Higher = finds more small objects, but slower.
        # SAM default is 32; 64 is better for eggs as small as 25×12 px.
        help=f"AMG sampling density per image side (default: {POINTS_PER_SIDE})"
    )
    parser.add_argument(
        "--pred-iou-thresh", type=float, default=PRED_IOU_THRESH,
        # Minimum quality score SAM must assign to keep a mask (range 0–1).
        # Lower = more permissive. SAM default 0.88; we use 0.60 for small objects.
        help=f"SAM mask quality threshold — lower keeps more (default: {PRED_IOU_THRESH})"
    )
    parser.add_argument(
        "--min-area", type=int, default=MIN_AREA,
        # Masks smaller than this many pixels are treated as noise and discarded.
        help=f"Minimum mask area in pixels (default: {MIN_AREA})"
    )
    parser.add_argument(
        "--max-box-fraction", type=float, default=MAX_BOX_FRACTION,
        # Discard any detection whose bounding box is wider or taller than
        # this fraction of the tile. Guards against large false positives.
        help=f"Max bbox size as fraction of tile width/height (default: {MAX_BOX_FRACTION})"
    )
    parser.add_argument(
        "--save-masks", action="store_true",
        # When set, saves a binary PNG showing all kept egg masks per tile
        # in a 'masks/' subfolder alongside the YOLO .txt files.
        # Useful for measuring egg shapes or areas later.
        help="Save segmentation masks as PNG in a 'masks/' subfolder"
    )
    args = parser.parse_args()
    label_folder(
        folder=args.folder,
        model_type=args.model,
        checkpoint_path=args.checkpoint,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        min_area=args.min_area,
        max_box_fraction=args.max_box_fraction,
        save_masks=args.save_masks,
    )


if __name__ == "__main__":
    main()
