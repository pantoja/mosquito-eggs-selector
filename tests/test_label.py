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
