# Autodistill Labeling Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `slice.py` (sliding-window image tiling) and `label.py` (GroundingDINO auto-labeling with visualization) plus a virtual environment, so the 3 images in `counted dataset/` can be labeled as YOLO `.txt` files with bounding-box visualizations.

**Architecture:** `slice.py` uses Pillow to cut images into 490×430 tiles with 20% overlap (step 392×344). `label.py` reads the positive prompt from `autodistill prompt.txt`, runs `GroundingDINO.label()` into a temp folder, moves label files alongside the originals, then draws boxes with OpenCV. The counted dataset images are ~2890×2930 px → ~56 tiles each when sliced.

**Tech Stack:** Python 3, autodistill, autodistill-grounding-dino, supervision, Pillow, opencv-python

---

### Task 1: Set up virtual environment and requirements.txt

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: Create requirements.txt**

```
autodistill
autodistill-grounding-dino
supervision
Pillow
opencv-python
```

- [ ] **Step 2: Create and activate the virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Expected: packages install without errors. `autodistill-grounding-dino` will download GroundingDINO model weights (~700 MB) on first inference run — not during install.

- [ ] **Step 3: Verify key packages are importable**

```bash
python -c "from autodistill_grounding_dino import GroundingDINO; from PIL import Image; import supervision; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "chore: add requirements.txt for autodistill labeling pipeline"
```

---

### Task 2: Implement slice.py

**Files:**
- Create: `slice.py`
- Create: `tests/test_slice.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/__init__.py` (empty) and `tests/test_slice.py`:

```python
import sys, os, tempfile
from pathlib import Path
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from slice import compute_tiles, slice_image

TILE_W, TILE_H = 490, 430
STEP_X, STEP_Y = 392, 344


def test_compute_tiles_count():
    # 2890x2930: cols=ceil((2890-490)/392)+1=7, rows=ceil((2930-430)/344)+1=8 → 56
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    assert len(tiles) == 56


def test_compute_tiles_first_tile_origin():
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    x, y, w, h = tiles[0]
    assert (x, y) == (0, 0)
    assert (w, h) == (TILE_W, TILE_H)


def test_compute_tiles_all_within_bounds():
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    for x, y, w, h in tiles:
        assert x + w <= 2890
        assert y + h <= 2930


def test_compute_tiles_small_image():
    # Image smaller than one tile: should return exactly 1 tile
    tiles = compute_tiles(400, 300, TILE_W, TILE_H, STEP_X, STEP_Y)
    assert len(tiles) == 1


def test_slice_image_output_count():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (2890, 2930), color=(128, 128, 128))
        src = os.path.join(tmpdir, "test.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        files = list(Path(out).glob("*.jpg"))
        assert len(files) == 56


def test_slice_image_filename_pattern():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (490, 430), color=(0, 0, 0))
        src = os.path.join(tmpdir, "myimage.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        files = sorted(Path(out).glob("*.jpg"))
        assert files[0].name == "myimage_grid_0.jpg"


def test_slice_image_tile_dimensions():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (1000, 900), color=(0, 0, 0))
        src = os.path.join(tmpdir, "test.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        tile = Image.open(os.path.join(out, "test_grid_0.jpg"))
        assert tile.size == (TILE_W, TILE_H)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
source venv/bin/activate
python -m pytest tests/test_slice.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'slice'`

- [ ] **Step 3: Implement slice.py**

Create `slice.py`:

```python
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
        tile.save(Path(out_dir) / f"{stem}_grid_{i}.jpg", "JPEG")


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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_slice.py -v
```

Expected: 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add slice.py tests/__init__.py tests/test_slice.py
git commit -m "feat: add slice.py for sliding-window image tiling"
```

---

### Task 3: Implement label.py

**Files:**
- Create: `label.py`
- Create: `tests/test_label.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_label.py`:

```python
import sys, os, tempfile
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from label import parse_positive_prompt, write_yolo_labels

PROMPT_FILE = Path(__file__).parent.parent / "autodistill prompt.txt"


def test_parse_positive_prompt_returns_string():
    prompt = parse_positive_prompt(str(PROMPT_FILE))
    assert isinstance(prompt, str)
    assert len(prompt) > 20


def test_parse_positive_prompt_content():
    prompt = parse_positive_prompt(str(PROMPT_FILE))
    # The prompt starts with "Single Aedes aegypti..."
    assert "aegypti" in prompt.lower() or "single" in prompt.lower()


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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_label.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'label'`

- [ ] **Step 3: Implement label.py**

Create `label.py`:

```python
import argparse
import shutil
from pathlib import Path

import cv2
from autodistill.detection import CaptionOntology
from autodistill_grounding_dino import GroundingDINO

BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
PROMPT_FILE = Path(__file__).parent / "autodistill prompt.txt"


def parse_positive_prompt(prompt_file: str) -> str:
    """Extract the positive prompt text (first content line after 'POSITIVE PROMPT:')."""
    lines = Path(prompt_file).read_text().splitlines()
    capture = False
    for line in lines:
        if "POSITIVE PROMPT" in line.upper():
            capture = True
            continue
        if capture:
            # Strip Unicode zero-width chars and leading '>' or whitespace
            stripped = line.strip().lstrip("\u2060").lstrip(">").strip()
            if stripped:
                return stripped
    raise ValueError(f"Could not find positive prompt in {prompt_file}")


def write_yolo_labels(image_path: str, boxes: list) -> None:
    """Write YOLO-format .txt alongside image_path. boxes: [[cx, cy, w, h], ...]"""
    label_path = Path(image_path).with_suffix(".txt")
    lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines))


def draw_and_save(image_path: str, boxes: list) -> None:
    """Draw bounding boxes on image and save as <stem>_labeled.jpg."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    out_path = Path(image_path).with_name(Path(image_path).stem + "_labeled.jpg")
    cv2.imwrite(str(out_path), img)


def label_folder(folder: str) -> None:
    folder = Path(folder)
    prompt = parse_positive_prompt(str(PROMPT_FILE))
    print(f"Using prompt: {prompt[:80]}...")

    model = GroundingDINO(
        ontology=CaptionOntology({prompt: "egg"}),
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
    )

    tmp_out = folder / "_autodistill_output"
    model.label(str(folder), extension=".jpg", output_folder=str(tmp_out))

    # autodistill writes to train/labels/ or labels/ depending on version
    label_dir = tmp_out / "train" / "labels"
    if not label_dir.exists():
        label_dir = tmp_out / "labels"

    images = sorted(
        img for img in folder.glob("*.jpg")
        if not img.stem.endswith("_labeled")
    )

    for img_path in images:
        label_src = label_dir / f"{img_path.stem}.txt"
        boxes = []
        if label_src.exists():
            shutil.copy(label_src, img_path.with_suffix(".txt"))
            for line in img_path.with_suffix(".txt").read_text().strip().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    boxes.append([float(p) for p in parts[1:]])
        else:
            write_yolo_labels(str(img_path), [])

        draw_and_save(str(img_path), boxes)
        print(f"  {img_path.name}: {len(boxes)} detection(s)")

    shutil.rmtree(tmp_out, ignore_errors=True)
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Auto-label images with GroundingDINO")
    parser.add_argument(
        "--folder", default="counted dataset", help="Folder containing images to label"
    )
    args = parser.parse_args()
    label_folder(args.folder)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run unit tests to verify they pass**

```bash
python -m pytest tests/test_label.py -v
```

Expected: 5 tests PASS (prompt parsing + YOLO writing; inference tests require the model weights and GPU)

- [ ] **Step 5: Commit**

```bash
git add label.py tests/test_label.py
git commit -m "feat: add label.py for GroundingDINO auto-labeling with visualization"
```

---

### Task 4: Integration — run the full pipeline

- [ ] **Step 1: Slice the counted dataset**

```bash
source venv/bin/activate
python slice.py --src "counted dataset" --out "counted dataset/sliced"
```

Expected:
```
Slicing 3 image(s) from 'counted dataset' → 'counted dataset/sliced'
  Sliced: ASF_CP4_base.jpg
  Sliced: ASF_CP4_centro.jpg
  Sliced: ASF_CP4_topo.jpg
Done.
```

Verify: `ls "counted dataset/sliced/" | wc -l` → should be ~168 files (56 tiles × 3 images)

- [ ] **Step 2: Label the sliced tiles**

```bash
python label.py --folder "counted dataset/sliced"
```

Expected: detection counts printed per tile, `_labeled.jpg` and `.txt` files created alongside each tile.

Note: first run downloads GroundingDINO weights (~700 MB).

- [ ] **Step 3: Verify outputs**

```bash
ls "counted dataset/sliced/" | grep "_labeled.jpg" | wc -l   # should be ~168
ls "counted dataset/sliced/" | grep ".txt" | wc -l           # should be ~168
```

- [ ] **Step 4: Optionally label the originals directly**

```bash
python label.py --folder "counted dataset"
```

Expected: 3 `.txt` and 3 `_labeled.jpg` files in `counted dataset/`.
