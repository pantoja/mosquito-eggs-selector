# micro_sam label.py Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the root-level `label.py` with a micro_sam + `SamAutomaticMaskGenerator` implementation that segments tile images automatically and filters candidates by size/shape to detect *Aedes aegypti* eggs, producing identical YOLO-format output.

**Architecture:** Load any SAM backbone via `micro_sam.util.get_sam_model()` (model type passed as CLI arg), run `SamAutomaticMaskGenerator` on each tile, filter masks by bounding box size and aspect ratio, write YOLO `.txt` labels and OpenCV visualizations. `slice.py` and `count.py` are untouched. `autodistill/` folder already serves as the backup.

**Tech Stack:** Python 3, `micro_sam`, `segment_anything` (SAM), `numpy`, `opencv-python`, `Pillow`

---

## File map

| File | Action | Responsibility |
|---|---|---|
| `label.py` | **Replace** | All micro_sam logic: filter, convert, load model, run AMG, write outputs |
| `tests/test_label.py` | **Replace** | Unit tests for `filter_masks`, `masks_to_yolo`, `write_yolo_labels` |
| `slice.py` | No change | Tile slicing (unchanged) |
| `count.py` | No change | NMS aggregation (unchanged) |
| `autodistill/` | No change | Backup of original scripts (already in place) |

---

## Task 1: Replace tests/test_label.py with tests for the new API

The old test file imports `parse_positive_prompt` which no longer exists. Replace it entirely with tests for the three testable pure functions in the new `label.py`: `write_yolo_labels`, `filter_masks`, `masks_to_yolo`.

**Files:**
- Replace: `tests/test_label.py`

- [ ] **Step 1: Write the new test file**

```python
# tests/test_label.py
import sys, os, tempfile
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from label import write_yolo_labels, filter_masks, masks_to_yolo

TILE_W, TILE_H = 490, 430


# ── helpers ───────────────────────────────────────────────────────────────────

def _mask(x, y, w, h, area=None):
    """Build a minimal SAM-style mask dict for testing."""
    seg = np.zeros((TILE_H, TILE_W), dtype=bool)
    seg[y:y + h, x:x + w] = True
    return {
        "bbox": [x, y, w, h],
        "area": area if area is not None else w * h,
        "segmentation": seg,
    }


# ── write_yolo_labels ─────────────────────────────────────────────────────────

def test_write_yolo_labels_creates_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "img.jpg")
        write_yolo_labels(img_path, [[0.5, 0.5, 0.1, 0.05]])
        assert Path(tmpdir, "img.txt").exists()


def test_write_yolo_labels_format():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "img.jpg")
        write_yolo_labels(img_path, [[0.5, 0.25, 0.1, 0.05], [0.3, 0.7, 0.08, 0.04]])
        lines = Path(tmpdir, "img.txt").read_text().strip().splitlines()
        assert len(lines) == 2
        parts = lines[0].split()
        assert parts[0] == "0"
        assert len(parts) == 5


def test_write_yolo_labels_empty():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "img.jpg")
        write_yolo_labels(img_path, [])
        assert Path(tmpdir, "img.txt").read_text() == ""


# ── filter_masks ──────────────────────────────────────────────────────────────

def test_filter_masks_keeps_egg_sized():
    # 20×10 px is well within egg limits
    result = filter_masks([_mask(100, 100, 20, 10)], TILE_W, TILE_H)
    assert len(result) == 1


def test_filter_masks_rejects_too_wide():
    # Width 30 > MAX_EGG_DIM (25)
    result = filter_masks([_mask(0, 0, 30, 10)], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_too_tall():
    # Height 30 > MAX_EGG_DIM (25)
    result = filter_masks([_mask(0, 0, 10, 30)], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_min_dim_width():
    # Width 3 < MIN_EGG_DIM (4)
    result = filter_masks([_mask(0, 0, 3, 10)], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_min_dim_height():
    # Height 3 < MIN_EGG_DIM (4)
    result = filter_masks([_mask(0, 0, 10, 3)], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_fibre_aspect_ratio():
    # 25×4 → aspect ratio 6.25 > MAX_ASPECT_RATIO (5.0)
    result = filter_masks([_mask(0, 0, 25, 4)], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_low_area():
    # Explicit area 10 < MIN_AREA (30), even if bbox looks fine
    m = _mask(0, 0, 20, 10, area=10)
    result = filter_masks([m], TILE_W, TILE_H)
    assert len(result) == 0


def test_filter_masks_rejects_large_tile_fraction():
    # max_box_fraction=0.03 → 0.03 * 490 = 14.7 px; width 20 is over the limit
    result = filter_masks([_mask(0, 0, 20, 10)], TILE_W, TILE_H, max_box_fraction=0.03)
    assert len(result) == 0


def test_filter_masks_keeps_multiple():
    masks = [_mask(10, 10, 20, 10), _mask(200, 200, 15, 8)]
    result = filter_masks(masks, TILE_W, TILE_H)
    assert len(result) == 2


# ── masks_to_yolo ─────────────────────────────────────────────────────────────

def test_masks_to_yolo_single():
    # bbox [x=100, y=50, w=20, h=10] in a 490×430 tile
    m = _mask(100, 50, 20, 10)
    result = masks_to_yolo([m], TILE_W, TILE_H)
    assert len(result) == 1
    cx, cy, w, h = result[0]
    assert abs(cx - (100 + 10) / TILE_W) < 1e-6
    assert abs(cy - (50 + 5) / TILE_H) < 1e-6
    assert abs(w - 20 / TILE_W) < 1e-6
    assert abs(h - 10 / TILE_H) < 1e-6


def test_masks_to_yolo_empty():
    result = masks_to_yolo([], TILE_W, TILE_H)
    assert result == []


def test_masks_to_yolo_coords_in_range():
    # All normalized values must be in [0, 1]
    m = _mask(0, 0, 25, 12)
    cx, cy, w, h = masks_to_yolo([m], TILE_W, TILE_H)[0]
    assert 0 <= cx <= 1
    assert 0 <= cy <= 1
    assert 0 < w <= 1
    assert 0 < h <= 1
```

- [ ] **Step 2: Run tests to confirm they fail (label.py still has old API)**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
python -m pytest tests/test_label.py -v 2>&1 | head -40
```

Expected: `ImportError` or `AttributeError` — `filter_masks` and `masks_to_yolo` don't exist yet.

---

## Task 2: Replace label.py with the new micro_sam implementation

Write the complete new `label.py`. This file has no external imports at module level for micro_sam — those are imported inside `load_model` and `build_generator` so the file can be imported for tests without micro_sam installed.

**Files:**
- Replace: `label.py`

- [ ] **Step 3: Write the new label.py**

```python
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

        # Reject if the box occupies too large a fraction of the tile.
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
    cv2.imwrite(str(out_path), img)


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
```

- [ ] **Step 4: Run the tests — all should pass**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
python -m pytest tests/test_label.py -v
```

Expected output:
```
tests/test_label.py::test_write_yolo_labels_creates_file PASSED
tests/test_label.py::test_write_yolo_labels_format PASSED
tests/test_label.py::test_write_yolo_labels_empty PASSED
tests/test_label.py::test_filter_masks_keeps_egg_sized PASSED
tests/test_label.py::test_filter_masks_rejects_too_wide PASSED
tests/test_label.py::test_filter_masks_rejects_too_tall PASSED
tests/test_label.py::test_filter_masks_rejects_min_dim_width PASSED
tests/test_label.py::test_filter_masks_rejects_min_dim_height PASSED
tests/test_label.py::test_filter_masks_rejects_fibre_aspect_ratio PASSED
tests/test_label.py::test_filter_masks_rejects_low_area PASSED
tests/test_label.py::test_filter_masks_rejects_large_tile_fraction PASSED
tests/test_label.py::test_filter_masks_keeps_multiple PASSED
tests/test_label.py::test_masks_to_yolo_single PASSED
tests/test_label.py::test_masks_to_yolo_empty PASSED
tests/test_label.py::test_masks_to_yolo_coords_in_range PASSED

15 passed
```

If any test fails, read the error message — it will point to a specific assertion. Fix the corresponding function in `label.py` and re-run.

- [ ] **Step 5: Also confirm slice tests still pass**

```bash
python -m pytest tests/test_slice.py -v
```

Expected: all 8 tests pass (these should not have changed).

- [ ] **Step 6: Commit**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
git add label.py tests/test_label.py
git commit -m "feat: replace label.py with micro_sam SamAutomaticMaskGenerator implementation"
```

---

## Task 3: Smoke test with vit_tiny on actual tiles

Unit tests cover the filtering logic. This task verifies the model loading and full pipeline on real data.

**Prerequisites:** `micro_sam` must be installed (`pip install micro_sam` or via conda). If not installed, install it first:

```bash
pip install micro_sam
```

**Files:**
- Read outputs: `counted dataset/sliced/*.txt`, `counted dataset/sliced/drawn eggs/`

- [ ] **Step 7: Confirm sliced tiles exist (run slice.py first if needed)**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
ls "counted dataset/sliced/" | head -5
```

If the folder is empty or doesn't exist, run:

```bash
python slice.py --src "counted dataset" --out "counted dataset/sliced"
```

- [ ] **Step 8: Run label.py with vit_tiny on a single tile as a quick check**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
python label.py \
    --folder "counted dataset/sliced" \
    --model vit_tiny \
    --points-per-side 64 \
    --pred-iou-thresh 0.60 \
    --min-area 30
```

Expected: the script prints `Loading SAM model 'vit_tiny'...` (downloading on first run), then per-tile detection counts, then `Done.`

Check outputs:
```bash
ls "counted dataset/sliced/"*.txt | head -5
head -5 "counted dataset/sliced/ASF_CP4_base_grid_0.txt"
ls "counted dataset/sliced/drawn eggs/" | head -5
```

Each `.txt` should contain lines like `0 0.412000 0.330000 0.038000 0.025000`. The `drawn eggs/` folder should contain JPEG files with green boxes drawn on them. Visually inspect one to check detections look reasonable.

- [ ] **Step 9: Run count.py to verify end-to-end pipeline still works**

```bash
cd "/Users/victoria/Projetos/Pesquisa/detect objects"
python count.py --tiles "counted dataset/sliced" --source "counted dataset"
```

Expected: prints egg counts per full image and a total. No errors.

- [ ] **Step 10: Optional — run with --save-masks to verify mask output**

```bash
python label.py \
    --folder "counted dataset/sliced" \
    --model vit_tiny \
    --save-masks
```

```bash
ls "counted dataset/sliced/masks/" | head -5
```

Expected: PNG files named `<stem>_masks.png` containing white blobs on black background, one per tile.

---

## Notes for VM run (heavier model)

When running on the VM, the only change is the `--model` flag:

```bash
python label.py \
    --folder "counted dataset/sliced" \
    --model vit_l \
    --points-per-side 64
```

Or for maximum accuracy:

```bash
python label.py \
    --folder "counted dataset/sliced" \
    --model vit_h
```

`slice.py`, `count.py`, and the output format are identical — results can be compared directly between runs with different models.
