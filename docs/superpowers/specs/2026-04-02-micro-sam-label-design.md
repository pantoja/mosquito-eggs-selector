# Design: micro_sam-based egg labeling

**Date:** 2026-04-02  
**Status:** Approved

## Goal

Replace the root-level `label.py` (currently GroundingDINO/autodistill) with a new implementation using `micro_sam` + SAM's `SamAutomaticMaskGenerator`. The new script segments all objects in each tile automatically, then filters candidates by size and shape to identify *Aedes aegypti* eggs. Output is identical YOLO-format bounding box labels — compatible with the existing `slice.py` → `label.py` → `count.py` pipeline and with Ultralytics-based models (YOLO, RT-DETR).

---

## Project structure

```
detect objects/
├── autodistill/          ← backup of original scripts (already in place, no changes)
│   ├── label.py
│   ├── generate_prompt.py
│   └── count.py
├── micro-sam/            ← micro-sam repo reference (untouched)
├── labeled dataset/      ← existing YOLO dataset (untouched)
├── counted dataset/      ← 3 full images to label (untouched)
├── slice.py              ← unchanged
├── count.py              ← unchanged
├── label.py              ← REPLACED with micro_sam implementation
├── generate_prompt.py    ← left as-is (not used by new approach)
└── autodistill prompt.txt ← left as-is (reference only)
```

The autodistill backup is already complete. Only `label.py` at the project root changes.

---

## Pipeline (unchanged end-to-end)

```
slice.py              →   label.py (new)             →   count.py
────────────────────      ─────────────────────────      ──────────────────
counted dataset/*.jpg     counted dataset/sliced/         sliced/*.txt
slice into 490×430 tiles  per tile:                       stitch tile coords
with 20% overlap          1. load SAM model               NMS deduplication
→ sliced/*.jpg            2. run AMG                      → final egg count
                          3. filter by size + shape
                          4. write YOLO .txt
                          5. draw boxes → drawn eggs/
                          6. (optional) save masks
```

`slice.py` and `count.py` are bit-for-bit unchanged. The YOLO `.txt` format (`0 cx cy w h`, normalized) is identical to the old output.

---

## Architecture: new `label.py`

### Approach

Use `micro_sam.util.get_sam_model()` to load any SAM backbone by name, then drive SAM's `SamAutomaticMaskGenerator` directly. This gives fine-grained control over AMG parameters, which matters because eggs (≤ 25×12 px) are at the small end of what SAM's default settings detect reliably.

### CLI interface

```
python label.py [--folder PATH] [--model MODEL_TYPE] [--checkpoint PATH]
                [--points-per-side N] [--pred-iou-thresh F]
                [--min-area PX] [--max-box-fraction F]
                [--save-masks]
```

| Argument | Default | Plain-language meaning |
|---|---|---|
| `--folder` | `counted dataset/sliced` | Where the tile images are |
| `--model` | `vit_b` | Which SAM model to use. Lighter options: `vit_tiny` (fastest, ~40 MB). Heavier: `vit_l`, `vit_h` (more accurate, ~1–2.5 GB). `vit_b` is a good middle ground. |
| `--checkpoint` | `None` | Path to a local model file. If left empty, micro_sam downloads it automatically to `~/.cache/micro_sam/`. |
| `--points-per-side` | `64` | How densely SAM samples the image looking for objects. Higher = finds more small objects, but slower. Default SAM is 32; 64 is better for tiny eggs. |
| `--pred-iou-thresh` | `0.60` | How confident SAM must be before keeping a mask. Lower = keeps more detections (including uncertain ones). SAM default is 0.88; 0.60 is more permissive for small objects. |
| `--min-area` | `30` | Smallest mask area (in pixels) to keep. Filters out single-pixel noise and dust specks. |
| `--max-box-fraction` | `0.15` | If a bounding box is wider or taller than this fraction of the tile, it's too big to be an egg and gets discarded. |
| `--save-masks` | off | When set, saves a binary PNG mask for each tile to a `masks/` subfolder, alongside the YOLO labels. Useful for later shape analysis. |

### Internal flow (per tile)

1. Load model: `micro_sam.util.get_sam_model(model_type, checkpoint_path)` → `sam`
2. Build generator: `SamAutomaticMaskGenerator(sam, points_per_side, pred_iou_thresh, min_mask_region_area)`
3. Read tile image as RGB numpy array
4. Run `generator.generate(image_rgb)` → list of mask dicts
5. Filter each mask by heuristics (see below)
6. Convert surviving bboxes to normalized YOLO `cx cy w h`
7. Write `.txt` label file (empty file if no detections)
8. Draw boxes on image with OpenCV → save to `drawn eggs/`
9. If `--save-masks`: save stacked binary PNG to `masks/`

---

## Filtering heuristics

All thresholds are tunable constants at the top of the file, each with a plain-language comment.

| Rule | Threshold | Why |
|---|---|---|
| `bbox_w ≤ 25 px` AND `bbox_h ≤ 25 px` | hard cap | Eggs are ≤ 25×12 px at native res; since orientation varies, both dims are capped at 25 px (the longer axis upper bound) |
| `bbox_w ≥ 4 px` AND `bbox_h ≥ 4 px` | min size | Rejects single-pixel noise and dust specks |
| `max(w,h) / min(w,h) ≤ 5.0` | aspect ratio | Eggs are 2:1–3:1; fibres are 6:1 or more |
| `bbox_w ≤ max_box_fraction × TILE_W` | tile fraction | Same guard used in the old autodistill label.py |
| `bbox_h ≤ max_box_fraction × TILE_H` | tile fraction | Same guard used in the old autodistill label.py |

---

## Model selection guide

| Model | Size | Where to run | Notes |
|---|---|---|---|
| `vit_tiny` | ~40 MB | Local machine | Fastest; based on MobileSAM. Good for initial testing. |
| `vit_b` | ~375 MB | Local machine | Balanced. Recommended default. |
| `vit_l` | ~1.2 GB | VM | Better accuracy on ambiguous objects. |
| `vit_h` | ~2.5 GB | VM | Highest accuracy; slow without a good GPU. |

Pass `--model vit_tiny` locally; `--model vit_l` or `--model vit_h` on the VM. No other code changes needed.

---

## Out of scope

- COCO JSON conversion for non-Ultralytics RT-DETR (can be added later as `convert_to_coco.py`)
- Classifier on top of SAM masks (heuristics first; revisit if false positive rate is too high)
- Changes to `slice.py`, `count.py`, or the labeled dataset
