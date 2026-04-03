# Autodistill Labeling Pipeline — Design Spec

**Date:** 2026-04-01

## Goal

Auto-label microscopy images of *Aedes aegypti* mosquito eggs in the `counted dataset/` folder using GroundingDINO via `autodistill`. Optionally slice large images into tiles matching the labeled dataset crop dimensions before running detection.

---

## Scripts

### `slice.py`

Splits one or more large images into sliding-window tiles that match the labeled dataset crop dimensions (~490×430 px) with 20% overlap.

**Inputs:**
- Source folder (default: `counted dataset/`)
- Output folder (default: `counted dataset/sliced/`)

**Behavior:**
- Tile size: 490×430 px
- Overlap: 20% → step size ~392 px horizontal, ~344 px vertical
- Output filenames: `<original_stem>_grid_N.jpg` (zero-indexed, left-to-right, top-to-bottom)
- Saves tiles as JPEG

### `label.py`

Runs GroundingDINO detection on a folder of images, writes YOLO `.txt` label files, and saves bounding-box visualizations.

**Inputs:**
- Image folder (default: `counted dataset/`)

**Behavior:**
1. Reads positive prompt from `autodistill prompt.txt` (first non-empty line after `POSITIVE PROMPT:`)
2. Initializes `GroundingDINO` with hardcoded thresholds (`box_threshold=0.35`, `text_threshold=0.25`)
3. Calls `base_model.label(<folder>, output_folder="<folder>/_autodistill_output/")` → autodistill writes a dataset structure (`_autodistill_output/images/` + `_autodistill_output/labels/`)
4. Moves each `_autodistill_output/labels/<stem>.txt` to sit alongside the original image, then removes `_autodistill_output/`
5. For each image, reads back the `.txt`, draws boxes with `supervision`, saves `<image_stem>_labeled.jpg`

**YOLO label format:** `0 cx cy w h` (normalized, single class)

---

## Environment

- `venv/` at repo root
- `requirements.txt`: `autodistill`, `autodistill-grounding-dino`, `supervision`, `Pillow`
- Setup: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`

---

## Recommended Workflow

```
# Option 1: Label originals directly
python label.py

# Option 2: Slice first, then label tiles
python slice.py
python label.py --folder "counted dataset/sliced/"
```

---

## File Layout After Running

```
counted dataset/
  ASF_CP4_base.jpg
  ASF_CP4_base.txt          ← YOLO labels (or produced in sliced/)
  ASF_CP4_base_labeled.jpg  ← visualization
  ...
  sliced/                   ← only if slice.py was run
    ASF_CP4_base_grid_0.jpg
    ASF_CP4_base_grid_0.txt
    ASF_CP4_base_grid_0_labeled.jpg
    ...
```

---

## Out of Scope

- Training a student model on the output labels
- Configurable thresholds via CLI
- Merging tile-level detections back into full-image coordinates
